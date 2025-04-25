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
Preprocess the TACO dataset with the HumanEval dataset to parquet format
"""

import argparse
import os

import datasets

from jb.verl.data_preprocess.common import get_file_name
from verl.utils.hdfs_io import copy, makedirs

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local_dir', default='/home/user/data/' + get_file_name(__file__))
    parser.add_argument('--hdfs_dir', default=None)

    args = parser.parse_args()

    heval_data_source = "openai/openai_humaneval"
    taco_data_source = "likaixin/TACO-verified"

    humaneval_dataset = datasets.load_dataset(heval_data_source, 'default')
    taco_dataset = datasets.load_dataset(taco_data_source, 'default')

    # Let's assume we want to split the 'train' split into a new train and test set.
    # Using a seed ensures reproducibility of the split.
    train_test = taco_dataset["train"].train_test_split(test_size=0.2, seed=42)

    # Extract the train and test splits.
    train_dataset = train_test["train"]
    test_dataset = train_test["test"]

    train_dataset = humaneval_dataset['train']
    test_humaneval_dataset = humaneval_dataset['test']

    instruction = "Output the solution as a self-contained set of Python functions that start with ```python and end with ```"

    def make_humaneval_map_fn(split):
        def process_fn(example, idx):
            problem = example["prompt"]
            solution = "\n".join(example["canonical_solution"])
            data = {
                "data_source": heval_data_source,
                "prompt": [{
                    "role": "user",
                    "content": instruction + '\n\n' + problem,
                }],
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
                    'task_id': example.pop('task_id'),
                    'prompt': example.pop('prompt'),
                    'entry_point': example.pop('entry_point'),
                    'test': example.pop('test'),
                    'description': example.pop('description'),
                    'language': example.pop('language'),
                    'canonical_solution': example.pop('canonical_solution'),
                }
            }
            return data
        return process_fn

    train_dataset = train_dataset.map(function=make_kexer_map_fn('train'), with_indices=True)
    test_kexer_dataset = test_kexer_dataset.map(function=make_kexer_map_fn('test'), with_indices=True)
    test_humaneval_dataset = test_humaneval_dataset.map(function=make_humaneval_map_fn('test'), with_indices=True)
    
    # Concatenate the two datasets after mapping and adding metadata
    test_dataset = datasets.concatenate_datasets([test_kexer_dataset, test_humaneval_dataset])

    local_dir = args.local_dir
    hdfs_dir = args.hdfs_dir

    makedirs(local_dir, exist_ok=True)

    train_dataset.to_parquet(os.path.join(local_dir, 'train.parquet'))
    test_dataset.to_parquet(os.path.join(local_dir, 'test.parquet'))

    if hdfs_dir is not None:
        makedirs(hdfs_dir, exist_ok=True)

        copy(src=local_dir, dst=hdfs_dir)
