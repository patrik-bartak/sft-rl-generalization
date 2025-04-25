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

from jb.verl.data_preprocess.common import get_file_name
from verl.utils.hdfs_io import copy, makedirs


TEST_TEMPLATE = """
def check(candidate):
    %s
"""

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--local_dir', default='$HOME/data/' + get_file_name(__file__))
    parser.add_argument('--hdfs_dir', default=None)

    args = parser.parse_args()

    heval_data_source = "openai/openai_humaneval"
    mbpp_data_source = "JetBrains-Research/mbpp-c"

    humaneval_dataset = datasets.load_dataset(heval_data_source)["test"]

    # Replicating Farid's setup
    train_mbpp_dataset = datasets.load_dataset(mbpp_data_source)["test"]
    test_mbpp_dataset = datasets.load_dataset(mbpp_data_source)["validation"]

    instruction = "# A completed Python function. Only the code. No other text. No main function. No tests."

    # def make_humaneval_map_fn(split):
    #     def process_fn(example, idx):
    #         problem = example["prompt"]
    #         solution = "\n".join(example["canonical_solution"])
    #         data = {
    #             "data_source": heval_data_source,
    #             "prompt": [{
    #                 "role": "user",
    #                 "content": problem,
    #             }],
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
    #                 'task_id': example.pop('task_id'),
    #                 'prompt': example.pop('prompt'),
    #                 'entry_point': example.pop('entry_point'),
    #                 'test': example.pop('test'),
    #                 'description': example.pop('description'),
    #                 'language': example.pop('language'),
    #                 'canonical_solution': example.pop('canonical_solution'),
    #             }
    #         }
    #         return data
    #     return process_fn

    def make_mbpp_map_fn(split):
        def process_fn(example, idx):
            signature_with_docstring_and_imports = example["signature_with_docstring_and_imports"]
            code_completion = example["code_completion"]
            data = {
                "data_source": mbpp_data_source,
                "prompt": instruction + "\n\n" + signature_with_docstring_and_imports,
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
                    'task_id': example['task_id'],
                    "function_name": example['function_name'],
                    "function_signature": example['function_signature'],
                    "signature_with_docstring_and_imports": signature_with_docstring_and_imports,
                    "tests": [TEST_TEMPLATE % test for test in example['test_list']],
                    "code_completion": code_completion,
                }
            }
            return data
        return process_fn

    train_mbpp_dataset = train_mbpp_dataset.filter(lambda x: x["is_completion"] or x["is_import_completion"]).map(function=make_mbpp_map_fn('train'), with_indices=True)
    test_mbpp_dataset = test_mbpp_dataset.filter(lambda x: x["is_completion"] or x["is_import_completion"]).map(function=make_mbpp_map_fn('test'), with_indices=True)
    # test_humaneval_dataset = test_humaneval_dataset.map(function=make_humaneval_map_fn('test'), with_indices=True)
    
    # Concatenate the two datasets after mapping and adding metadata
    # test_dataset = datasets.concatenate_datasets([test_kexer_dataset, test_humaneval_dataset])

    pprint(train_mbpp_dataset[0], width=140)

    local_dir = args.local_dir
    hdfs_dir = args.hdfs_dir

    makedirs(local_dir, exist_ok=True)

    train_mbpp_dataset.to_parquet(os.path.join(local_dir, 'train.parquet'))
    test_mbpp_dataset.to_parquet(os.path.join(local_dir, 'test.parquet'))

    if hdfs_dir is not None:
        makedirs(hdfs_dir, exist_ok=True)

        copy(src=local_dir, dst=hdfs_dir)

if __name__ == '__main__':
    main()
