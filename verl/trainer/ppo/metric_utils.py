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
Metrics related to the PPO trainer.
"""

import torch
from typing import Any, Dict, List, Callable
import numpy as np
from verl import DataProto
from collections import Counter, defaultdict
from functools import partial


def reduce_metrics(metrics: Dict[str, List[Any]]) -> Dict[str, Any]:
    for key, val in metrics.items():
        metrics[key] = np.mean(val)
    return metrics


def _compute_response_info(batch: DataProto) -> Dict[str, Any]:
    response_length = batch.batch['responses'].shape[-1]

    prompt_mask = batch.batch['attention_mask'][:, :-response_length]
    response_mask = batch.batch['attention_mask'][:, -response_length:]

    prompt_length = prompt_mask.sum(-1).float()
    response_length = response_mask.sum(-1).float()  # (batch_size,)

    return dict(
        response_mask=response_mask,
        prompt_length=prompt_length,
        response_length=response_length,
    )


# def get_advantage_metrics(valid_adv: torch.Tensor, index: torch.Tensor) -> Dict[str, Any]:
#     scores = token_level_rewards.sum(dim=-1)

#     id2score = defaultdict(list)
#     id2mean = {}
#     id2std = {}

#     # Here, id is the group id, which is the same for all the responses in the same group
#     # So we can use the group id to compute the mean and std of the groups, which is the advantage
#     # TODO: !!! here I should compute stats like the proportion of groups that have a nonzero advantage

#     with torch.no_grad():
#         bsz = scores.shape[0]
#         for i in range(bsz):
#             id2score[index[i]].append(scores[i])
#         for idx in id2score:
#             if len(id2score[idx]) == 1:
#                 id2mean[idx] = torch.tensor(0.0)
#                 id2std[idx] = torch.tensor(1.0)
#             elif len(id2score[idx]) > 1:
#                 id2mean[idx] = torch.mean(torch.tensor(id2score[idx]))
#                 id2std[idx] = torch.std(torch.tensor([id2score[idx]]))
#             else:
#                 raise ValueError(f"no score in prompt index: {idx}")
#         for i in range(bsz):
#             scores[i] = (scores[i] - id2mean[index[i]]) / (id2std[index[i]] + epsilon)
#         scores = scores.unsqueeze(-1) * response_mask



def compute_data_metrics(batch: DataProto, use_critic: bool = True) -> Dict[str, Any]:
    # TODO: add response length
    sequence_score = batch.batch['token_level_scores'].sum(-1)
    sequence_reward = batch.batch['token_level_rewards'].sum(-1)

    advantages = batch.batch['advantages']
    returns = batch.batch['returns']

    max_response_length = batch.batch['responses'].shape[-1]

    prompt_mask = batch.batch['attention_mask'][:, :-max_response_length].bool()
    response_mask = batch.batch['attention_mask'][:, -max_response_length:].bool()

    max_prompt_length = prompt_mask.size(-1)

    response_info = _compute_response_info(batch)
    prompt_length = response_info['prompt_length']
    response_length = response_info['response_length']

    valid_adv = torch.masked_select(advantages, response_mask)
    valid_returns = torch.masked_select(returns, response_mask)

    if use_critic:
        values = batch.batch['values']
        valid_values = torch.masked_select(values, response_mask)
        return_diff_var = torch.var(valid_returns - valid_values)
        return_var = torch.var(valid_returns)
    
    # Advantage tensor shape: torch.Size([27717])
    # So this means that these tensors are the same size as the global_seqlen
    print("Advantage tensor shape:", valid_adv.shape)
    print("Tensor batch keys:", batch.batch.keys())
    print("Non-tensor batch keys:", batch.non_tensor_batch.keys())

    # index = batch.non_tensor_batch['uid']
    # advantage_metrics = get_advantage_metrics(valid_adv, index)

    metrics = {
        # score
        'critic/score/mean':
            torch.mean(sequence_score).detach().item(),
        'critic/score/max':
            torch.max(sequence_score).detach().item(),
        'critic/score/min':
            torch.min(sequence_score).detach().item(),
        # reward
        'critic/rewards/mean':
            torch.mean(sequence_reward).detach().item(),
        'critic/rewards/max':
            torch.max(sequence_reward).detach().item(),
        'critic/rewards/min':
            torch.min(sequence_reward).detach().item(),
        # adv
        'critic/advantages/mean':
            torch.mean(valid_adv).detach().item(),
        'critic/advantages/max':
            torch.max(valid_adv).detach().item(),
        'critic/advantages/min':
            torch.min(valid_adv).detach().item(),
        # returns
        'critic/returns/mean':
            torch.mean(valid_returns).detach().item(),
        'critic/returns/max':
            torch.max(valid_returns).detach().item(),
        'critic/returns/min':
            torch.min(valid_returns).detach().item(),
        **({
            # values
            'critic/values/mean': torch.mean(valid_values).detach().item(),
            'critic/values/max': torch.max(valid_values).detach().item(),
            'critic/values/min': torch.min(valid_values).detach().item(),
            # vf explained var
            'critic/vf_explained_var': (1.0 - return_diff_var / (return_var + 1e-5)).detach().item(),
        } if use_critic else {}),

        # response length
        'response_length/mean':
            torch.mean(response_length).detach().item(),
        'response_length/max':
            torch.max(response_length).detach().item(),
        'response_length/min':
            torch.min(response_length).detach().item(),
        'response_length/clip_ratio':
            torch.mean(torch.eq(response_length, max_response_length).float()).detach().item(),
        # prompt length
        'prompt_length/mean':
            torch.mean(prompt_length).detach().item(),
        'prompt_length/max':
            torch.max(prompt_length).detach().item(),
        'prompt_length/min':
            torch.min(prompt_length).detach().item(),
        'prompt_length/clip_ratio':
            torch.mean(torch.eq(prompt_length, max_prompt_length).float()).detach().item(),
    }
    return metrics


def compute_timing_metrics(batch: DataProto, timing_raw: Dict[str, float]) -> Dict[str, Any]:
    response_info = _compute_response_info(batch)
    num_prompt_tokens = torch.sum(response_info['prompt_length']).item()
    num_response_tokens = torch.sum(response_info['response_length']).item()
    num_overall_tokens = num_prompt_tokens + num_response_tokens

    num_tokens_of_section = {
        'gen': num_response_tokens,
        **{
            name: num_overall_tokens for name in ['ref', 'values', 'adv', 'update_critic', 'update_actor']
        },
    }

    return {
        **{
            f'timing_s/{name}': value for name, value in timing_raw.items()
        },
        **{
            f'timing_per_token_ms/{name}': timing_raw[name] * 1000 / num_tokens_of_section[name] for name in set(num_tokens_of_section.keys(
            )) & set(timing_raw.keys())
        },
    }


def compute_throughout_metrics(batch: DataProto, timing_raw: Dict[str, float], n_gpus: int, tokens_so_far: int = 0, response_tokens_so_far: int = 0) -> Dict[str, Any]:
    total_num_tokens = sum(batch.meta_info['global_token_num'])
    response_num_tokens = sum(batch.meta_info['response_token_num'])
    time = timing_raw['step']
    # estimated_flops, promised_flops = flops_function.estimate_flops(num_tokens, time)
    # f'Actual TFLOPs/s/GPU​': estimated_flops/(n_gpus),
    # f'Theoretical TFLOPs/s/GPU​': promised_flops,
    return {
        'perf/total_num_tokens': total_num_tokens,
        'perf/cumulative_total_num_tokens': tokens_so_far + total_num_tokens,
        'perf/response_num_tokens': response_num_tokens,
        'perf/cumulative_response_num_tokens': response_tokens_so_far + response_num_tokens,
        'perf/time_per_step': time,
        'perf/throughput': total_num_tokens / (time * n_gpus),
    }


def bootstrap_metric(data: list[Any],
                     subset_size: int,
                     reduce_fns: list[Callable[[np.ndarray], float]],
                     n_bootstrap: int = 1000,
                     seed: int = 42) -> list[tuple[float, float]]:
    np.random.seed(seed)

    bootstrap_metric_lsts = [[] for _ in range(len(reduce_fns))]
    for _ in range(n_bootstrap):
        bootstrap_idxs = np.random.choice(len(data), size=subset_size, replace=True)
        bootstrap_data = [data[i] for i in bootstrap_idxs]
        for i, reduce_fn in enumerate(reduce_fns):
            bootstrap_metric_lsts[i].append(reduce_fn(bootstrap_data))
    return [(np.mean(lst), np.std(lst)) for lst in bootstrap_metric_lsts]


def calc_maj_val(data: list[dict[str, Any]], vote_key: str, val_key: str) -> float:
    """
    Calculate the majority voting metric
    """
    vote2vals = defaultdict(list)
    for d in data:
        vote2vals[d[vote_key]].append(d[val_key])

    vote2cnt = {k: len(v) for k, v in vote2vals.items()}
    maj_vote = max(vote2cnt, key=vote2cnt.get)

    maj_val = vote2vals[maj_vote][0]

    return maj_val


def process_validation_metrics(data_sources: list[str],
                               sample_inputs: list[str],
                               infos_dict: dict[str, list[Any]],
                               seed: int = 42) -> dict[str, dict[str, dict[str, float]]]:
    """Process validation metrics into a structured format.
    
    Args:
        data_sources: Array of data source identifiers for each sample
        sample_inputs: List of input prompts
        infos_dict: variable name -> list of values for each sample
        
    Returns:
        dict[str, dict[str, dict[str, float]]]: data source -> variable name -> metric value
    """
    # Group metrics by data source, prompt and variable
    data_src2prompt2var2vals = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for sample_idx, data_source in enumerate(data_sources):
        prompt = sample_inputs[sample_idx]
        var2vals = data_src2prompt2var2vals[data_source][prompt]
        for var_name, var_vals in infos_dict.items():
            var2vals[var_name].append(var_vals[sample_idx])
    
    # Calculate metrics for each group
    data_src2prompt2var2metric = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for data_source, prompt2var2vals in data_src2prompt2var2vals.items():
        for prompt, var2vals in prompt2var2vals.items():
            for var_name, var_vals in var2vals.items():
                if isinstance(var_vals[0], str):
                    continue
                # If all values are none for a given metric, skip it
                if all(val is None for val in var_vals):
                    continue
                metric = {}
                n_resps = len(var_vals)
                metric[f"mean@{n_resps}"] = np.mean(var_vals)
                metric[f"std@{n_resps}"] = np.std(var_vals)

                ns = []
                n = 2
                while n < n_resps:
                    ns.append(n)
                    n *= 2
                ns.append(n_resps)

                # If there are multiple responses, we can compute the best/worst-of-N metrics
                if n_resps > 1:
                    for n in ns:
                        # Best/Worst-of-N
                        [(bon_mean, bon_std), (won_mean, won_std)] = bootstrap_metric(data=var_vals,
                                                                                    subset_size=n,
                                                                                    reduce_fns=[np.max, np.min],
                                                                                    seed=seed)
                        metric[f"best@{n}/mean"], metric[f"best@{n}/std"] = bon_mean, bon_std
                        metric[f"worst@{n}/mean"], metric[f"worst@{n}/std"] = won_mean, won_std
                        # Majority voting
                        if var2vals.get("pred", None) is not None:
                            vote_data = [{"val": val, "pred": pred} for val, pred in zip(var_vals, var2vals["pred"])]
                            [(maj_n_mean, maj_n_std)
                            ] = bootstrap_metric(data=vote_data,
                                                subset_size=n,
                                                reduce_fns=[partial(calc_maj_val, vote_key="pred", val_key="val")],
                                                seed=seed)
                            metric[f"maj@{n}/mean"], metric[f"maj@{n}/std"] = maj_n_mean, maj_n_std

                data_src2prompt2var2metric[data_source][prompt][var_name] = metric

    # Aggregate metrics across prompts
    data_src2var2metric2prompt_vals = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for data_source, prompt2var2metric in data_src2prompt2var2metric.items():
        for prompt, var2metric in prompt2var2metric.items():
            for var_name, metric in var2metric.items():
                for metric_name, metric_val in metric.items():
                    data_src2var2metric2prompt_vals[data_source][var_name][metric_name].append(metric_val)

    data_src2var2metric2val = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
    for data_source, var2metric2prompt_vals in data_src2var2metric2prompt_vals.items():
        for var_name, metric2prompt_vals in var2metric2prompt_vals.items():
            for metric_name, prompt_vals in metric2prompt_vals.items():
                data_src2var2metric2val[data_source][var_name][metric_name] = np.mean(prompt_vals)

    return data_src2var2metric2val


if __name__ == "__main__":
    from pprint import pprint

    data_sources = ["humaneval", "humaneval", "python", "python"]
    sample_inputs = ["def add1(a, b):", "def add2(a, b):", "def add3(a, b):", "def add4(a, b):"]
    infos_dict = {"reward": [None, None, 0.5, 0.2], "test_acc": [0.5, 0.6, 0.7, 0.8], "heval_pass@1": [1.0, 1.0, 0.5, None]}

    for key_info, lst in infos_dict.items():
        assert len(lst) == 0 or len(lst) == len(sample_inputs), f"{key_info}: {len(lst)=}, {len(sample_inputs)=}"

    data_src2var2metric2val = process_validation_metrics(data_sources, sample_inputs, infos_dict)
    
    metric_dict = {}
    for data_source, var2metric2val in data_src2var2metric2val.items():
        core_var = "acc" if "acc" in var2metric2val else "reward"
        for var_name, metric2val in var2metric2val.items():
            n_max = max([int(name.split("@")[-1].split("/")[0]) for name in metric2val.keys()])
            for metric_name, metric_val in metric2val.items():
                if (var_name == core_var) and any(
                        metric_name.startswith(pfx) for pfx in ["mean", "maj", "best"]) and (f"@{n_max}"
                                                                                                in metric_name):
                    metric_sec = "val-core"
                else:
                    metric_sec = "val-aux"
                pfx = f"{metric_sec}/{data_source}/{var_name}/{metric_name}"
                metric_dict[pfx] = metric_val

    pprint(metric_dict)



# 0it [00:00, ?it/s]
# 161it [00:00, 6227.54it/s]
# (TaskRunner pid=200642) 
#   0%|          | 0/161 [00:00<?, ?it/s]
# (TaskRunner pid=200642) Processing HumanEval for perl
# (TaskRunner pid=200642) Skip reading problems -- using problem_file (dict) as problems
# (TaskRunner pid=200642) Reading samples...
# (TaskRunner pid=200642) Running test suites...
# (TaskRunner pid=200642) 
#  99%|█████████▉| 160/161 [00:00<00:00, 1534.38it/s]
# 100%|██████████| 161/161 [00:00<00:00, 1481.32it/s]
# (TaskRunner pid=200642) 
#   0%|          | 0/161 [00:00<?, ?it/s]
# 100%|██████████| 161/161 [00:00<00:00, 22254.25it/s]
# (TaskRunner pid=200642) Writing results to answers_perl.jsonl_results.jsonl...
# (TaskRunner pid=200642) WILL THROW ERROR: rew: len(lst)=84, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: test_acc: len(lst)=84, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: runtime_acc: len(lst)=84, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: test_one_acc: len(lst)=84, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: test_prop_acc: len(lst)=84, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_swift_pass@1: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_swift_pass_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_swift_test_fail_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_swift_compilation_error_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_swift_runtime_error_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_swift_out_of_time_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_swift_generations: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_typescript_pass@1: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_typescript_pass_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_typescript_test_fail_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_typescript_compilation_error_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_typescript_runtime_error_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_typescript_out_of_time_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_typescript_generations: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_python_pass@1: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_python_pass_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_python_test_fail_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_python_compilation_error_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_python_runtime_error_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_python_out_of_time_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_python_generations: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_go_pass@1: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_go_pass_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_go_test_fail_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_go_compilation_error_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_go_runtime_error_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_go_out_of_time_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_go_generations: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_javascript_pass@1: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_javascript_pass_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_javascript_test_fail_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_javascript_compilation_error_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_javascript_runtime_error_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_javascript_out_of_time_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_javascript_generations: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_php_pass@1: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_php_pass_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_php_test_fail_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_php_compilation_error_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_php_runtime_error_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_php_out_of_time_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_php_generations: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_java_pass@1: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_java_pass_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_java_test_fail_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_java_compilation_error_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_java_runtime_error_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_java_out_of_time_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_java_generations: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_ruby_pass@1: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_ruby_pass_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_ruby_test_fail_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_ruby_compilation_error_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_ruby_runtime_error_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_ruby_out_of_time_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_ruby_generations: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_scala_pass@1: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_scala_pass_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_scala_test_fail_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_scala_compilation_error_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_scala_runtime_error_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_scala_out_of_time_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_scala_generations: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_kotlin_pass@1: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_kotlin_pass_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_kotlin_test_fail_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_kotlin_compilation_error_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_kotlin_runtime_error_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_kotlin_out_of_time_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_kotlin_generations: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_perl_pass@1: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_perl_pass_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_perl_test_fail_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_perl_compilation_error_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_perl_runtime_error_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_perl_out_of_time_rate: len(lst)=1934, len(sample_scores)=2018
# (TaskRunner pid=200642) WILL THROW ERROR: humaneval_perl_generations: len(lst)=1934, len(sample_scores)=2018
# Error executing job with overrides: ['trainer.n_gpus_per_node=4', 'trainer.nnodes=1', 'data.train_files=/home/user/data/python_mbpp-c_with_humaneval/train.parquet', 'data.val_files=/home/user/data/python_mbpp-c_with_humaneval/test.parquet', 'data.train_batch_size=64', 'data.max_prompt_length=1024', 'data.max_response_length=1024', "data.custom_chat_template='{{ bos_token }}{{ messages }}'", 'algorithm.adv_estimator=grpo', 'reward_model.reward_manager=prime_with_multi_eval', 'custom_reward_function.path=jb/verl/utils/reward_score/python/python_test_reward.py', 'custom_reward_function.name=compute_score_from_python_tests', 'actor_rollout_ref.model.path=deepseek-ai/deepseek-coder-1.3b-base', 'actor_rollout_ref.actor.optim.lr=1e-6', 'actor_rollout_ref.actor.ppo_mini_batch_size=64', 'actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4', 'actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8', 'actor_rollout_ref.rollout.tensor_model_parallel_size=1', 'actor_rollout_ref.rollout.gpu_memory_utilization=0.8', 'actor_rollout_ref.rollout.n=4', 'actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4', 'algorithm.kl_ctrl.kl_coef=0.001', 'trainer.logger=[wandb]', 'trainer.project_name=rl_verl', 'trainer.experiment_name=python_mbpp-c_with_multieval', 'trainer.val_before_train=True', 'trainer.use_custom_eval=True', 'trainer.default_hdfs_dir=null', 'trainer.save_freq=0', 'trainer.test_freq=10', 'trainer.total_epochs=10']
# Traceback (most recent call last):
#   File "/tmp/ray/session_2025-05-07_02-08-21_825456_7/runtime_resources/working_dir_files/_ray_pkg_7805b5aaed1ee340/verl/trainer/main_ppo.py", line 60, in main
#     run_ppo(config)
#   File "/tmp/ray/session_2025-05-07_02-08-21_825456_7/runtime_resources/working_dir_files/_ray_pkg_7805b5aaed1ee340/verl/trainer/main_ppo.py", line 78, in run_ppo
#     ray.get(runner.run.remote(config))
#   File "/usr/local/lib/python3.12/site-packages/ray/_private/auto_init_hook.py", line 21, in auto_init_wrapper
#     return fn(*args, **kwargs)
#            ^^^^^^^^^^^^^^^^^^^
#   File "/usr/local/lib/python3.12/site-packages/ray/_private/client_mode_hook.py", line 103, in wrapper
#     return func(*args, **kwargs)
#            ^^^^^^^^^^^^^^^^^^^^^
#   File "/usr/local/lib/python3.12/site-packages/ray/_private/worker.py", line 2771, in get
#     values, debugger_breakpoint = worker.get_objects(object_refs, timeout=timeout)
#                                   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
#   File "/usr/local/lib/python3.12/site-packages/ray/_private/worker.py", line 919, in get_objects
#     raise value.as_instanceof_cause()
# ray.exceptions.RayTaskError(AssertionError): ray::TaskRunner.run() (pid=200642, ip=10.89.13.113, actor_id=f4128f08e51b469e8a8744fc0f000000, repr=<main_ppo.TaskRunner object at 0x7f8c91260d40>)
#            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
#            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
#   File "/tmp/ray/session_2025-05-07_02-08-21_825456_7/runtime_resources/working_dir_files/_ray_pkg_7805b5aaed1ee340/verl/trainer/main_ppo.py", line 217, in run
#     trainer.fit()
#   File "/tmp/ray/session_2025-05-07_02-08-21_825456_7/runtime_resources/working_dir_files/_ray_pkg_7805b5aaed1ee340/verl/trainer/ppo/ray_trainer.py", line 815, in fit
#     val_metrics = self._validate()
#                   ^^^^^^^^^^^^^^^^
#   File "/tmp/ray/session_2025-05-07_02-08-21_825456_7/runtime_resources/working_dir_files/_ray_pkg_7805b5aaed1ee340/jb/verl/trainer/ppo/custom_eval_ray_trainer.py", line 97, in _validate
#     assert len(lst) == 0 or len(lst) == len(sample_scores), f"{key_info}: {len(lst)=}, {len(sample_scores)=}"
#            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# AssertionError: rew: len(lst)=84, len(sample_scores)=2018

# Set the environment variable HYDRA_FULL_ERROR=1 for a complete stack trace.
# (TaskRunner pid=200642) wandb:                                                                                