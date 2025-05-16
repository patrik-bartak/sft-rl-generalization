# Copyright 2024 PRIME team and/or its affiliates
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

import asyncio
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from typing import Callable, Optional
import torch
from transformers import PreTrainedTokenizer
import wandb

from jb.verl.utils.reward_score.humaneval.humaneval_score import humaneval_score
from jb.verl.utils.reward_score.humaneval.mbxp_score import mbxp_score
from jb.verl.utils.reward_score.reward_helper_fns import create_reward_inputs
from verl import DataProto
from verl.utils.reward_score import _default_compute_score


async def single_compute_score(evaluation_func, completion, reference, task, task_extra_info, executor, timeout=300.):
    loop = asyncio.get_running_loop()
    try:
        # Ensure process_completion is called properly
        tasks = [
            asyncio.wait_for(
                loop.run_in_executor(
                    executor,
                    partial(evaluation_func, task, completion, reference, task_extra_info)  # Ensure synchronous
                ),
                timeout=timeout)
        ]
        return await asyncio.gather(*tasks)
    except asyncio.TimeoutError:
        print(f"Timeout occurred for completion: {completion}")
        return None  # Default value for timed-out rows
    except Exception as e:
        print(f"Error processing completion: {completion[:10]}, Error: {e}")
        return None  # Default value for failed rows


async def parallel_compute_score_async(evaluation_func,
                                       completions,
                                       references,
                                       tasks,
                                       extra_info=None,
                                       num_processes=64):
    scores = []
    with ProcessPoolExecutor(max_workers=num_processes) as executor:
        if extra_info is None:
            extra_info = [None] * len(tasks)
        # Create tasks for all rows
        tasks_async = [
            single_compute_score(evaluation_func, completion, reference, task, task_extra_info, executor, timeout=300.)
            for completion, reference, task, task_extra_info in zip(completions, references, tasks, extra_info)
        ]
        # to prevent very occasional starvation caused by some anomalous programs ( like infinite loop ), the exceptions in async programs will instantly halt the evaluation, and all summoned processes will be killed.
        try:
            results = await asyncio.gather(*tasks_async, return_exceptions=False)
        except:
            for pid, proc in executor._processes.items():
                try:
                    proc.kill()
                except Exception as kill_err:
                    print('shut down failed: ' + str(kill_err))
            raise

    # Process results
    for result, completion, reference, task in zip(results, completions, references, tasks):
        if isinstance(result, Exception) or result is None:
            # Handle failed or timed-out tasks
            scores.append(0.0)
        elif isinstance(result[0], (int, float, bool)):
            scores.append(float(result[0]))
        elif isinstance(result[0], dict):
            scores.append(result[0])
        else:
            scores.append(float(result[0][0]))
    return scores


class PrimeWithMultiEvalRewardManager:
    """
    The Reward Manager used in https://github.com/PRIME-RL/PRIME
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        num_examine: int,
        compute_score: Optional[Callable] = None,
        reward_fn_key: str = 'data_source',
    ) -> None:
        self.tokenizer = tokenizer
        self.num_examine = num_examine  # the number of batches of decoded responses to print to the console
        self.compute_score = compute_score or _default_compute_score
        self.reward_fn_key = reward_fn_key

    def verify(self, data):
        """
        verify the batch and save as ``acc`` tensor
        """
        # batched scoring
        prompt_ids = data.batch['prompts']

        response_ids = data.batch['responses']
        sequences_str = self.tokenizer.batch_decode(response_ids, skip_special_tokens=True)
        ground_truth = [data_item.non_tensor_batch['reward_model']['ground_truth'] for data_item in data]
        data_sources = data.non_tensor_batch[self.reward_fn_key]
        extra_info = data.non_tensor_batch.get('extra_info', None)

        assert len(sequences_str) == len(ground_truth) == len(data_sources)
        try:
            scores = asyncio.run(
                parallel_compute_score_async(self.compute_score,
                                             sequences_str,
                                             ground_truth,
                                             data_sources,
                                             extra_info=extra_info,
                                             num_processes=256))
        except asyncio.TimeoutError as e:
            print('Global timeout in reward computing! Setting all as 0.')
            scores = [0. for _ in range(len(sequences_str))]
        except Exception as e:
            print(f"Unexpected error in batched reward computing. Setting all as 0.: {e}")
            scores = [0. for _ in range(len(sequences_str))]
        # data.batch['acc'] = torch.tensor(scores, dtype=torch.float32, device=prompt_ids.device)
        return scores
    
    def verify_batch(self, data):
        """
        Verify a batch of data
        """
        
        # Extract the data sources, solution strings, ground truths, and extra infos from the data
        # This implementation is the same as the function in the batch reward manager
        prompt_ids = data.batch['prompts']
        response_ids = data.batch['responses']
        attention_mask = data.batch['attention_mask']

        prompt_len = prompt_ids.shape[-1]
        valid_response_lengths = attention_mask[:, prompt_len:].sum(dim=-1)

        responses_str = []
        for i in range(len(data)):
            valid_len = valid_response_lengths[i]
            valid_response_ids = response_ids[i][:valid_len]
            response_str = self.tokenizer.decode(valid_response_ids, skip_special_tokens=True)
            responses_str.append(response_str)

        ground_truths = [item.non_tensor_batch['reward_model'].get('ground_truth', None) for item in data]
        data_sources = data.non_tensor_batch[self.reward_fn_key]
        extras = data.non_tensor_batch.get('extra_info', [None] * len(data))

        # Create reward inputs
        reward_inputs = create_reward_inputs(data_sources=data_sources,
                                            solution_strs=responses_str,
                                            ground_truths=ground_truths,
                                            extra_infos=extras)  # noqa: F821

        if len(reward_inputs) > 0:
            # Execute the batched mxeval scoring function
            # scores = humaneval_score(reward_inputs)
            scores = mbxp_score(reward_inputs)
        else:
            scores = []
        return scores

    def __call__(self, data: DataProto, return_dict: bool = False):
        """We will expand this function gradually based on the available datasets"""

        # If there is rm score, we directly return rm score. Otherwise, we compute via rm_score_fn
        if 'rm_scores' in data.batch.keys():
            return data.batch['rm_scores']

        reward_tensor = torch.zeros_like(data.batch['responses'], dtype=torch.float32)

        already_print_data_sources = {}
        reward_extra_info = defaultdict(list)

        # batched scoring
        prompt_ids = data.batch['prompts']
        prompt_length = prompt_ids.shape[-1]

        # response_ids = data.batch['responses']
        valid_response_length = data.batch['attention_mask'][:, prompt_length:].sum(dim=-1)
        # sequences_str = self.tokenizer.batch_decode(response_ids, skip_special_tokens=True)
        data_sources = data.non_tensor_batch['data_source']

        # Split data into data that comes from mxeval, and data that comes from other data sources
        # The data from other data sources will be scored using the verify function, and the data from mxeval will be scored using the verify_batch function
        # We can do this using list indexing, so first we have to find the indices of the data that comes from mxeval
        batch_eval_data_source = "JetBrains-Research/mbxp-aligned-val"
        
        batch_eval_indices = [i for i, ds in enumerate(data_sources) if ds == batch_eval_data_source]
        other_indices = [i for i, ds in enumerate(data_sources) if ds != batch_eval_data_source]

        batch_eval_data = data[batch_eval_indices]
        other_data = data[other_indices]
        
        # Verify batch data
        batch_eval_scores = self.verify_batch(batch_eval_data)

        # Verify other data
        other_scores = self.verify(other_data)

        # Combine scores from mxeval and other data sources
        scores = [None] * len(data)
        for i, score in zip(batch_eval_indices, batch_eval_scores):
            scores[i] = score
        for i, score in zip(other_indices, other_scores):
            scores[i] = score

        assert not any(score is None for score in scores), "Some scores are None"

        keys_to_log = set()

        for i in range(len(data)):
            score = scores[i]

            if isinstance(score, dict):
                for key in score.keys():
                    keys_to_log.add(key)
        
        assert "reward" not in keys_to_log, "Score contains a reward key but should not"
        
        # keys_to_log.remove("full_code")
        # for score in scores:
        #     if isinstance(score, dict):
        #         if "full_code" in score:
        #             # print(f"!!! Full code (score={score['score']}): {score['full_code']}")
        #             del score["full_code"]

        for i in range(len(data)):
            score = scores[i]

            if isinstance(score, dict):
                assert "score" in score, f"Score dict {score} does not contain a score key"
                reward = score["score"]

                # Store the information including original reward
                # if it is missing, we will store None, and later on it will be filtered out
                for key in keys_to_log:
                    metric_val = score.get(key, None)

                    # For now, can only compute metrics that are numeric
                    if isinstance(metric_val, (int, float)):
                        reward_extra_info[key].append(metric_val)
                    # elif isinstance(metric_val, pd.DataFrame):
                        # wandb.log({f"{key}-step_": wandb.Table(dataframe=metric_val)})
                    else:
                        reward_extra_info[key].append(None)
            else:
                reward = score

            data_source = data_sources[i]
            reward_tensor[i, valid_response_length[i].item() - 1] = reward

            if data_source not in already_print_data_sources:
                already_print_data_sources[data_source] = 0

            # if already_print_data_sources[data_source] < self.num_examine:
                # already_print_data_sources[data_source] += 1
                # print(sequences_str)

        if return_dict:
            return {
                "reward_tensor": reward_tensor,
                "reward_extra_info": reward_extra_info,
            }
        else:
            return reward_tensor
