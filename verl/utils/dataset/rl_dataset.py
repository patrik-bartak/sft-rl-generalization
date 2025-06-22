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

import os
from typing import List, Union, Optional
import copy
import datasets
from collections import defaultdict
import importlib.util
import sys

import torch
import numpy as np
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer, ProcessorMixin
from omegaconf import ListConfig, DictConfig

from verl.utils.model import compute_position_id_with_mask
import verl.utils.torch_functional as verl_F


def collate_fn(data_list: list[dict]) -> dict:
    tensors = defaultdict(list)
    non_tensors = defaultdict(list)

    for data in data_list:
        for key, val in data.items():
            if isinstance(val, torch.Tensor):
                tensors[key].append(val)
            else:
                non_tensors[key].append(val)

    for key, val in tensors.items():
        tensors[key] = torch.stack(val, dim=0)

    for key, val in non_tensors.items():
        non_tensors[key] = np.array(val, dtype=object)

    return {**tensors, **non_tensors}


def process_image(image: dict, max_pixels: int = 2048 * 2048, min_pixels: int = 512 * 512):
    import math
    from io import BytesIO
    from PIL import Image

    if isinstance(image, dict):
        image = Image.open(BytesIO(image['bytes']))

    if (image.width * image.height) > max_pixels:
        resize_factor = math.sqrt(max_pixels / (image.width * image.height))
        width, height = int(image.width * resize_factor), int(image.height * resize_factor)
        image = image.resize((width, height))

    if (image.width * image.height) < min_pixels:
        resize_factor = math.sqrt(min_pixels / (image.width * image.height))
        width, height = int(image.width * resize_factor), int(image.height * resize_factor)
        image = image.resize((width, height))

    if image.mode != 'RGB':
        image = image.convert('RGB')

    return image


def load_preprocessing_script(script_path: str):
    """
    Load a preprocessing script and return the module.
    
    Args:
        script_path: Path to the preprocessing script
        
    Returns:
        The loaded module
    """
    # Convert relative path to absolute if needed
    if not os.path.isabs(script_path):
        script_path = os.path.abspath(script_path)
    
    # Load the script as a module
    spec = importlib.util.spec_from_file_location("preprocessing_script", script_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["preprocessing_script"] = module
    spec.loader.exec_module(module)
    
    return module


def run_preprocessing_script(script_path: str, script_args: dict = None):
    """
    Run a preprocessing script and return the datasets.
    
    Args:
        script_path: Path to the preprocessing script
        script_args: Arguments to pass to the preprocessing function
        
    Returns:
        tuple: (train_dataset, test_dataset) or single dataset
    """
    module = load_preprocessing_script(script_path)
    
    # Look for common preprocessing function names
    preprocessing_functions = [
        'process_mbxp_data',  # For MBXP data
        'process_data',       # Generic name
        'main',              # If main returns datasets
    ]
    
    for func_name in preprocessing_functions:
        if hasattr(module, func_name):
            func = getattr(module, func_name)
            
            # Call the function with provided arguments
            if script_args:
                result = func(**script_args)
            else:
                result = func()
            
            # Handle different return types
            if isinstance(result, tuple) and len(result) == 2:
                return result  # (train_dataset, test_dataset)
            elif isinstance(result, datasets.Dataset):
                return result, None  # Single dataset
            else:
                continue
    
    raise ValueError(f"No suitable preprocessing function found in {script_path}")


class RLHFDataset(Dataset):
    """
    We assume the dataset contains a column that contains prompts and other information
    """

    def __init__(
        self,
        data_files: Union[str, List[str], datasets.Dataset] = None,
        tokenizer: PreTrainedTokenizer = None,
        config: DictConfig = None,
        processor: Optional[ProcessorMixin] = None,
        preprocessing_script: str = None,
        preprocessing_args: dict = None,
        is_train: bool = True,
    ):
        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config

        self.cache_dir = os.path.expanduser(config.get("cache_dir", "~/.cache/verl/rlhf")) if config else "~/.cache/verl/rlhf"
        self.prompt_key = config.get("prompt_key", "prompt") if config else "prompt"
        self.image_key = config.get("image_key", "images") if config else "images"
        self.max_prompt_length = config.get("max_prompt_length", 1024) if config else 1024

        self.return_raw_chat = config.get('return_raw_chat', False) if config else False
        self.truncation = config.get('truncation', 'error') if config else 'error'
        self.filter_overlong_prompts = config.get("filter_overlong_prompts", True) if config else True

        self.num_workers = config.get("filter_overlong_prompts_workers", max(1, os.cpu_count() // 4)) if config else max(1, os.cpu_count() // 4)
        self.num_workers = min(self.num_workers, os.cpu_count())

        # whether to store the dataset in state_dict()
        # default not store
        self.serialize_dataset = False
        
        # Handle different input types
        if preprocessing_script:
            # Run preprocessing script to get datasets
            print(f"Running preprocessing script: {preprocessing_script}")
            train_dataset, test_dataset = run_preprocessing_script(preprocessing_script, preprocessing_args)
            
            if is_train:
                self.dataframe = train_dataset
            else:
                self.dataframe = test_dataset if test_dataset is not None else train_dataset
                
            print(f'Dataset loaded from preprocessing script: {len(self.dataframe)} samples')
            
        elif isinstance(data_files, datasets.Dataset):
            # Direct dataset input
            self.dataframe = data_files
            print(f'Dataset loaded directly: {len(self.dataframe)} samples')
            
        elif data_files:
            # Traditional file-based loading
            if not isinstance(data_files, (List, ListConfig)):
                data_files = [data_files]

            self.data_files = copy.deepcopy(data_files)
            self.original_data_files = copy.deepcopy(data_files)  # use for resume
            self._download()
            self._read_files_and_tokenize()
        else:
            raise ValueError("Must provide either data_files, preprocessing_script, or a direct dataset")

        # filter out too long prompts
        if self.filter_overlong_prompts and self.tokenizer:
            tokenizer = self.tokenizer
            prompt_key = self.prompt_key
            self.dataframe = self.dataframe.filter(
                lambda doc: len(tokenizer.apply_chat_template(doc[prompt_key], add_generation_prompt=True)
                               ) <= self.max_prompt_length,
                num_proc=self.num_workers,
                desc=f"Filtering prompts longer than {self.max_prompt_length} tokens")

            print(f'filter dataset len: {len(self.dataframe)}')

    def _download(self, use_origin_parquet=False):
        from verl.utils.fs import copy_to_local
        data_files = self.data_files if not use_origin_parquet else self.original_data_files
        for i, parquet_file in enumerate(data_files):
            self.data_files[i] = copy_to_local(src=parquet_file, cache_dir=self.cache_dir)

    def _read_files_and_tokenize(self):
        dataframes = []
        for parquet_file in self.data_files:
            # read parquet files and cache
            dataframe = datasets.load_dataset("parquet", data_files=parquet_file)["train"]
            dataframes.append(dataframe)
        self.dataframe: datasets.Dataset = datasets.concatenate_datasets(dataframes)

        print(f'dataset len: {len(self.dataframe)}')

    def resume_dataset_state(self):
        self.serialize_dataset = False if hasattr(self, 'original_data_files') else True
        # resume dataframe if not it's serialized in data.pt
        if not self.serialize_dataset:
            self._download(use_origin_parquet=True)  # download and resume from original parquet files
            self._read_files_and_tokenize()
        else:
            print(r'old dataloader ckpt file is used, please train from scratch for better ckpt performance')

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, item):
        """
        Note that we also return the raw_input_ids so that it can be combined with other chat template
        """
        row_dict: dict = self.dataframe[item]

        chat = row_dict.pop(self.prompt_key)

        complete_final_message = self.config.get("complete_final_message", True) if self.config else True
        prompt_with_chat_template = self.tokenizer.apply_chat_template(
            chat, 
            tokenize=False,
            add_generation_prompt=not complete_final_message, 
            continue_final_message=complete_final_message, 
        )

        is_multi_modal = self.image_key in row_dict
        if is_multi_modal:  # expand image token
            raw_prompt = prompt_with_chat_template.replace('<image>', '<|vision_start|><|image_pad|><|vision_end|>')
            row_dict['multi_modal_data'] = {'image': [process_image(image) for image in row_dict.pop(self.image_key)]}
            image_inputs = self.processor.image_processor(row_dict['multi_modal_data']['image'], return_tensors='pt')
            image_grid_thw = image_inputs['image_grid_thw']
            row_dict['multi_modal_inputs'] = {key: val for key, val in image_inputs.items()}

            if image_grid_thw is not None:
                merge_length = self.processor.image_processor.merge_size**2
                index = 0
                while '<image>' in prompt_with_chat_template:
                    prompt_with_chat_template = prompt_with_chat_template.replace(
                        '<image>',
                        '<|vision_start|>' + '<|placeholder|>' * (image_grid_thw[index].prod() // merge_length) +
                        '<|vision_end|>',
                        1,
                    )
                    index += 1

                prompt_with_chat_template = prompt_with_chat_template.replace('<|placeholder|>',
                                                                              self.processor.image_token)
        else:
            raw_prompt = prompt_with_chat_template

        input_ids, attention_mask = verl_F.tokenize_and_postprocess_data(prompt=prompt_with_chat_template,
                                                                         tokenizer=self.tokenizer,
                                                                         max_length=self.max_prompt_length,
                                                                         pad_token_id=self.tokenizer.pad_token_id,
                                                                         left_pad=True,
                                                                         truncation=self.truncation)

        if is_multi_modal:
            from verl.models.transformers.qwen2_vl import get_rope_index

            position_ids = get_rope_index(
                self.processor,
                input_ids=input_ids[0],
                image_grid_thw=image_grid_thw,
                attention_mask=attention_mask[0],
            )  # (3, seq_len)
        else:
            position_ids = compute_position_id_with_mask(attention_mask)

        row_dict['input_ids'] = input_ids[0]
        row_dict['attention_mask'] = attention_mask[0]
        row_dict['position_ids'] = position_ids[0]
        row_dict['raw_prompt_ids'] = self.tokenizer.encode(raw_prompt, add_special_tokens=False)

        # encode prompts without chat template
        if self.return_raw_chat:
            row_dict['raw_prompt'] = chat

        # add index for each prompt
        index = row_dict.get("extra_info", {}).get("index", 0)
        row_dict["index"] = index

        return row_dict

    def __getstate__(self):
        if not self.serialize_dataset:
            state = self.__dict__.copy()

            if 'dataframe' in state:
                del state['dataframe']
            return state
        return self.__dict__.copy()
