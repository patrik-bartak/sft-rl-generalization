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

import datasets
from datasets import concatenate_datasets

from jb.verl.data_preprocess.common import get_file_name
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--local_dir', default='$HOME/data/' + get_file_name(__file__))
    parser.add_argument('--hdfs_dir', default=None)

    args = parser.parse_args()

    mxeval_data_source = "AmazonScience/mxeval"
    mbpp_data_source = "JetBrains-Research/mbpp-c"

    mxeval_dataset = datasets.load_dataset(mxeval_data_source, "multi-humaneval", trust_remote_code=True)

    # First, create a list of all the languages in the dataset
    lang_splits = [split for split in mxeval_dataset.keys()]

    print("Language splits:")
    pprint(lang_splits)

    # Concatenate the languages
    mxeval_dataset = concatenate_datasets([mxeval_dataset[split] for split in lang_splits])

    # Replicating Farid's setup
    train_mbpp_dataset = datasets.load_dataset(mbpp_data_source)["test"]
    test_mbpp_dataset = datasets.load_dataset(mbpp_data_source)["validation"]

    def make_mxeval_map_fn(split):
        def process_fn(example, idx):
            problem = example["prompt"]
            # Fix the solution parsing to handle both list and string types
            canonical_solution = example["canonical_solution"]
            solution = str(canonical_solution)
            data = {
                "data_source": mxeval_data_source,
                "prompt": get_chat_messages(problem, example['language']),
                "ability": "code",
                "reward_model": {
                    "style": "rule",
                    # veRL code expects some ground truth
                    "ground_truth": None
                },
                "extra_info": {
                    'split': split,
                    'index': idx,
                    'problem': problem,
                    'solution': solution,
                    # For evaluation, mxeval needs all the raw columns of the dataset
                    'task_id': str(example['task_id']),
                    'language': example['language'],
                    'prompt': example['prompt'],
                    'description': example['description'],
                    'test': example['test'],
                    'entry_point': example['entry_point'],
                    'canonical_solution': example['canonical_solution'],
                    # Match schema of mbpp-c
                    'function_name': None,
                    'function_signature': None,
                    'signature_with_docstring_and_imports': None,
                    'tests': None,
                    'code_completion': None,
                }
            }
            return data
        return process_fn

    def make_mbpp_map_fn(split):
        def process_fn(example, idx):
            signature_with_docstring_and_imports = example["signature_with_docstring_and_imports"]
            code_completion = example["code_completion"]
            data = {
                "data_source": mbpp_data_source,
                "prompt": get_chat_messages(signature_with_docstring_and_imports, "python"),
                "ability": "code",
                "reward_model": {
                    "style": "rule",
                    # veRL code expects some ground truth
                    "ground_truth": signature_with_docstring_and_imports + "\n" + code_completion if code_completion else None
                },
                "extra_info": {
                    'split': split,
                    'index': idx,
                    # Raw columns from mbpp-c
                    'task_id': str(example['task_id']),
                    "function_name": example['function_name'],
                    "function_signature": example['function_signature'],
                    "signature_with_docstring_and_imports": signature_with_docstring_and_imports,
                    "tests": [TEST_TEMPLATE % test for test in example['test_list']],
                    "code_completion": code_completion,
                    # Match schema of mxeval
                    'prompt': None,
                    'description': None,
                    'test': None,
                    'entry_point': None,
                    'canonical_solution': None,
                    'language': None,
                    'problem': None,
                    'solution': None,
                }
            }
            return data
        return process_fn

    train_mbpp_dataset = train_mbpp_dataset.filter(lambda x: x["is_completion"] or x["is_import_completion"]).map(function=make_mbpp_map_fn('train'), with_indices=True, remove_columns=train_mbpp_dataset.column_names)
    test_mbpp_dataset = test_mbpp_dataset.filter(lambda x: x["is_completion"] or x["is_import_completion"]).map(function=make_mbpp_map_fn('test'), with_indices=True, remove_columns=test_mbpp_dataset.column_names)
    mxeval_dataset = mxeval_dataset.map(function=make_mxeval_map_fn('test'), with_indices=True, remove_columns=mxeval_dataset.column_names)

    # Print 5 example prompts
    for i in range(5):
        pprint(train_mbpp_dataset[i]["prompt"], width=140)
        pprint(mxeval_dataset[i]["prompt"], width=140)
        print("-" * 100)

    # Concatenate the two datasets after mapping and adding metadata
    test_dataset = datasets.concatenate_datasets([test_mbpp_dataset, mxeval_dataset])

    local_dir = args.local_dir
    hdfs_dir = args.hdfs_dir

    makedirs(local_dir, exist_ok=True)

    train_mbpp_dataset.to_parquet(os.path.join(local_dir, 'train.parquet'))
    test_dataset.to_parquet(os.path.join(local_dir, 'test.parquet'))

    if hdfs_dir is not None:
        makedirs(hdfs_dir, exist_ok=True)

        copy(src=local_dir, dst=hdfs_dir)

if __name__ == '__main__':
    main()
