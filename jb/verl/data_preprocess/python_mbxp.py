# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Preprocess the MBPP-C dataset with the HumanEval dataset to parquet format
"""

import argparse
import os
from pprint import pprint
import time

import datasets
from datasets import concatenate_datasets

from jb.verl.data_preprocess.common import get_file_name
from jb.verl.data_preprocess.fix_mbxp_prompts import fix_mbxp_cpp_prompt, fix_mbxp_java_prompt, fix_mbxp_perl_prompt, fix_mbxp_php_prompt, fix_mbxp_python_prompt, fix_mbxp_swift_prompt, fix_mbxp_typescript_prompt
from verl.utils.hdfs_io import copy, makedirs


TEST_TEMPLATE = """
def check(candidate):
    %s
"""

def get_chat_messages(start_of_fn, lang):
    messages = [
        {"role": "user", "content": f"You are an expert {lang} programmer. You are given a task to write a program that solves a problem. You are given a description of the problem and start of the function. You need to write a program that solves the problem. Respond only with the solution, no other text. \nHere is the start of the function: \n{start_of_fn}"},
        {"role": "assistant", "content": start_of_fn},
    ]
    return messages

def print_min_max_data_lengths(dataset, model_string):
    """
    Print the min and max data lengths for a dataset
    """
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_string)
    print(f"Min length: {min(len(tokenizer.apply_chat_template(example['prompt'])) for example in dataset)}")
    print(f"Max length: {max(len(tokenizer.apply_chat_template(example['prompt'])) for example in dataset)}")

    # Print the length of the longest example as well as the example itself
    longest_example = max(dataset, key=lambda x: len(tokenizer.apply_chat_template(x['prompt'])))
    print(f"Longest example: {tokenizer.apply_chat_template(longest_example['prompt'], tokenize=False)}")
    print(f"Length of longest example: {len(tokenizer.apply_chat_template(longest_example['prompt']))}")


import re


def fix_mbxp_prompt(row):
    """
    Fix the prompt for the MBXP dataset
    """

    lang = row['language']
    if lang == "python":
        return fix_mbxp_python_prompt(row)
    elif lang == "php":
        return fix_mbxp_php_prompt(row)
    elif lang == "typescript":
        return fix_mbxp_typescript_prompt(row)
    elif lang == "perl":
        return fix_mbxp_perl_prompt(row)
    elif lang == "swift":
        return fix_mbxp_swift_prompt(row)
    elif lang == "cpp":
        return fix_mbxp_cpp_prompt(row)
    elif lang == "java":
        return fix_mbxp_java_prompt(row)
    else:
        raise ValueError(f"Language {lang} not supported")

def filter_to_val100(test_sampling_dataset):
    """
    Filter dataset to include 100 train samples and 100 test samples per language.
    
    Args:
        test_sampling_dataset: Hugging Face Dataset with 'extra_info' containing 'split' and 'language'
    
    Returns:
        Filtered Hugging Face Dataset
    """
    # Get unique languages from all samples
    unique_languages = set(item["language"] for item in test_sampling_dataset["extra_info"])
    
    # Collect samples (100 per split per language)
    samples_list = []
    for lang in unique_languages:
        # Get train samples for this language
        lang_train_samples = test_sampling_dataset.filter(
            lambda x: x["extra_info"]["language"] == lang and x["extra_info"]["split"] == "train"
        )
        # Take first 100 samples or all if less than 100
        n_train = min(100, len(lang_train_samples))
        if n_train > 0:
            train_samples_to_add = lang_train_samples.select(range(n_train))
            samples_list.append(train_samples_to_add)
        
        # Get test samples for this language
        lang_test_samples = test_sampling_dataset.filter(
            lambda x: x["extra_info"]["language"] == lang and x["extra_info"]["split"] == "test"
        )
        # Take first 100 samples or all if less than 100
        n_test = min(100, len(lang_test_samples))
        if n_test > 0:
            test_samples_to_add = lang_test_samples.select(range(n_test))
            samples_list.append(test_samples_to_add)
    
    # Concatenate all datasets
    # Filter out empty datasets
    datasets_to_combine = [ds for ds in samples_list if len(ds) > 0]
    
    if datasets_to_combine:
        filtered_dataset = concatenate_datasets(datasets_to_combine)
    else:
        # Create empty dataset with same structure
        filtered_dataset = test_sampling_dataset.select([])
    
    print(f"Filtered dataset size: {len(filtered_dataset)}")
    print(f"Number of languages: {len(unique_languages)}")
    print(f"Expected size: {len(unique_languages) * 200} (100 train + 100 test per language)")
    return filtered_dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--local_dir', default='$HOME/data/' + get_file_name(__file__))
    parser.add_argument('--hdfs_dir', default=None)
    parser.add_argument('--instruct_prompt', action='store_true')
    parser.add_argument('--py_only', action='store_true')

    args = parser.parse_args()

    instruct_prompt = args.instruct_prompt

    mbxp_data_source = "JetBrains-Research/mbxp-aligned"
    mbxp_val_data_source = "JetBrains-Research/mbxp-aligned-val"

    # The train dataset will only have Python

    # The OOD lang dataset will have the train split of all languages except Python
    # The test split will have all languages

    excluded_langs = {"csharp", "go", "scala", "ruby", "kotlin", "javascript", "php"}

    mbxp_train_dataset = datasets.load_dataset(mbxp_data_source, trust_remote_code=True, token=os.getenv("HF_TOKEN"))["train"]
    mbxp_test_dataset = datasets.load_dataset(mbxp_data_source, trust_remote_code=True, token=os.getenv("HF_TOKEN"))["test"]

    # Exclude the excluded languages
    mbxp_train_dataset = mbxp_train_dataset.filter(lambda x: x["language"] not in excluded_langs)
    mbxp_test_dataset = mbxp_test_dataset.filter(lambda x: x["language"] not in excluded_langs)
    
    # Temporarily exclude non-python splits
    if args.py_only:
        mbxp_train_dataset = mbxp_train_dataset.filter(lambda x: x["language"] == "python")
        mbxp_test_dataset = mbxp_test_dataset.filter(lambda x: x["language"] == "python")

    lang_splits = {row["language"] for row in mbxp_train_dataset}

    # Get the python train set, other languages train set, and all languages test set
    mbxp_python_train_dataset = mbxp_train_dataset.filter(lambda x: x["language"] == "python")
    mbxp_ood_lang_train_dataset = mbxp_train_dataset
    mbxp_ood_lang_test_dataset = mbxp_test_dataset

    print("Languages in the dataset:", lang_splits)
    print("Features in the dataset:", mbxp_train_dataset.features)

    print("Test example:", mbxp_train_dataset[0]["test"])

    def make_mbxp_map_fn(data_source):
        def process_fn(example, idx):
            data = {
                "data_source": data_source,
                "prompt": get_chat_messages(example["prompt"], example["language"]) if instruct_prompt else example["prompt"],
                "ability": "code",
                "reward_model": {
                    "style": "rule",
                    # veRL code expects some ground truth
                    "ground_truth": example["canonical_solution"]
                },
                "extra_info": {
                    'split': example['split'],
                    'index': idx,
                    # Raw columns from mbxp
                    'task_id': str(example['task_id']),
                    'tests': [example['test']],
                    # Match schema of mxeval
                    'test': example['test'],
                    'language': example['language'],
                    'prompt': example['prompt'],
                    'description': example['description'],
                    'entry_point': example['entry_point'],
                    'canonical_solution': example['canonical_solution'],
                    'prompt_fixed': example['prompt_fixed'] if 'prompt_fixed' in example else None,
                }
            }
            return data
        return process_fn

    # def make_mxeval_map_fn(split):
    #     def process_fn(example, idx):
    #         problem = example["prompt"]
    #         # Fix the solution parsing to handle both list and string types
    #         canonical_solution = example["canonical_solution"]
    #         solution = str(canonical_solution)
    #         data = {
    #             "data_source": mbxp_data_source,
    #             "prompt": get_chat_messages(problem, example['language']),
    #             "ability": "code",
    #             "reward_model": {
    #                 "style": "rule",
    #                 # veRL code expects some ground truth
    #                 "ground_truth": None
    #             },
    #             "extra_info": {
    #                 'split': split,
    #                 'index': idx,
    #                 'problem': problem,
    #                 'solution': solution,
    #                 # For evaluation, mxeval needs all the raw columns of the dataset
    #                 'task_id': str(example['task_id']),
    #                 'language': example['language'],
    #                 'prompt': example['prompt'],
    #                 'description': example['description'],
    #                 'test': example['test'],
    #                 'entry_point': example['entry_point'],
    #                 'canonical_solution': example['canonical_solution'],
    #                 # Match schema of mbpp-c
    #                 'function_name': None,
    #                 'function_signature': None,
    #                 'signature_with_docstring_and_imports': None,
    #                 'tests': None,
    #                 'code_completion': None,
    #             }
    #         }
    #         return data
    #     return process_fn

    # def make_mbpp_map_fn(split):
    #     def process_fn(example, idx):
    #         signature_with_docstring_and_imports = example["signature_with_docstring_and_imports"]
    #         code_completion = example["code_completion"]
    #         data = {
    #             "data_source": mbpp_data_source,
    #             "prompt": get_chat_messages(signature_with_docstring_and_imports, "python"),
    #             "ability": "code",
    #             "reward_model": {
    #                 "style": "rule",
    #                 # veRL code expects some ground truth
    #                 "ground_truth": signature_with_docstring_and_imports + "\n" + code_completion if code_completion else None
    #             },
    #             "extra_info": {
    #                 'split': split,
    #                 'index': idx,
    #                 # Raw columns from mbpp-c
    #                 'task_id': str(example['task_id']),
    #                 "function_name": example['function_name'],
    #                 "function_signature": example['function_signature'],
    #                 "signature_with_docstring_and_imports": signature_with_docstring_and_imports,
    #                 "tests": [TEST_TEMPLATE % test for test in example['test_list']],
    #                 "code_completion": code_completion,
    #                 # Match schema of mxeval
    #                 'prompt': None,
    #                 'description': None,
    #                 'test': None,
    #                 'entry_point': None,
    #                 'canonical_solution': None,
    #                 'language': None,
    #                 'problem': None,
    #                 'solution': None,
    #             }
    #         }
    #         return data
    #     return process_fn

    mbxp_python_train_dataset = mbxp_python_train_dataset.map(fix_mbxp_prompt, load_from_cache_file=False, keep_in_memory=True)
    mbxp_ood_lang_train_dataset = mbxp_ood_lang_train_dataset.map(fix_mbxp_prompt, load_from_cache_file=False, keep_in_memory=True)
    mbxp_ood_lang_test_dataset = mbxp_ood_lang_test_dataset.map(fix_mbxp_prompt, load_from_cache_file=False, keep_in_memory=True)
    
    mbxp_python_train_dataset = mbxp_python_train_dataset.map(function=make_mbxp_map_fn(mbxp_data_source), with_indices=True, remove_columns=mbxp_python_train_dataset.column_names)
    mbxp_ood_lang_train_dataset = mbxp_ood_lang_train_dataset.map(function=make_mbxp_map_fn(mbxp_val_data_source), with_indices=True, remove_columns=mbxp_ood_lang_train_dataset.column_names)
    mbxp_ood_lang_test_dataset = mbxp_ood_lang_test_dataset.map(function=make_mbxp_map_fn(mbxp_val_data_source), with_indices=True, remove_columns=mbxp_ood_lang_test_dataset.column_names)

    # Concatenate the two datasets after mapping and adding metadata
    train_dataset = mbxp_python_train_dataset
    test_dataset = datasets.concatenate_datasets([mbxp_ood_lang_train_dataset, mbxp_ood_lang_test_dataset])

    test_dataset = filter_to_val100(test_dataset)
    
    ds = test_dataset
    
    langs = set(row['language'] for row in ds['extra_info'])
    for row in concatenate_datasets([ds.filter(lambda x: x['extra_info']['language'] == lang).select(range(1)) for lang in langs]):
        print("Lang: ", row['extra_info']['language'])
        print(row['extra_info']['prompt'])
        # print(row['prompt'])
        # input()
    
    # for row in test_dataset:
    #     print("Lang: ", row['extra_info']['language'])
    #     print(row['extra_info']['prompt'])
    #     print(row['extra_info']['prompt_fixed'])
    #     # input()
    #     time.sleep(0.01)

    # pprint(train_dataset[0], width=140)
    # pprint(test_dataset[-500], width=140)

    local_dir = args.local_dir
    hdfs_dir = args.hdfs_dir

    makedirs(local_dir, exist_ok=True)

    # model_string = "deepseek-ai/deepseek-coder-1.3b-instruct"
    # print_min_max_data_lengths(train_dataset, model_string)
    # print_min_max_data_lengths(test_dataset, model_string)

    train_dataset.to_parquet(os.path.join(local_dir, 'train.parquet'))
    test_dataset.to_parquet(os.path.join(local_dir, 'test.parquet'))

    if hdfs_dir is not None:
        makedirs(hdfs_dir, exist_ok=True)

        copy(src=local_dir, dst=hdfs_dir)
    
    return train_dataset, test_dataset

if __name__ == '__main__':
    main()
