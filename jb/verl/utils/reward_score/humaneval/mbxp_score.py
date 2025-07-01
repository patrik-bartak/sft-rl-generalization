from jb.verl.utils.reward_score.mxeval_execution_parser import ExecutionParser
from jb.verl.utils.reward_score.reward_helper_fns import RewardInput, RewardOutput, add_prefix_to_dict


import jsonlines
import mxeval.evaluation
import pandas as pd


from pprint import pprint
from typing import List


def mbxp_score(reward_inputs: List[RewardInput]) -> List[RewardOutput]:
    """
    Score function for MBXP data source.
    """
    
    unique_languages = set([input_data.extra_info['language'] for input_data in reward_inputs])
    unique_splits = set([input_data.extra_info['split'] for input_data in reward_inputs])

    assert unique_splits == {"train", "test"} or unique_splits == {"train", "test", "val"}

    log_stats = {"score": 0.0}  # Initialize with a score key to avoid assertion errors

    print(f"WARNING: Only scoring for languages unique_languages={unique_languages}")
    
    for split in unique_splits:
        for language in unique_languages:

            print(f"Processing MBXP for {language=} {split=}")
            
            # Get the reward inputs for the current language and split
            split_lang_reward_inputs = [
                input_data for input_data in reward_inputs
                if input_data.extra_info['language'] == language and input_data.extra_info['split'] == split
            ]

            # assert len(split_lang_reward_inputs) in [414, 415], f"Expected 414 or 415 reward inputs for {language=} {split=}, got {len(split_lang_reward_inputs)}"

            completion_outputs_for_mxeval_library = []
            for input_data in split_lang_reward_inputs:
                completion_outputs_for_mxeval_library.append(
                    {
                        "task_id": input_data.extra_info['task_id'],
                        "prompt": input_data.extra_info['prompt'],
                        "completion": input_data.solution_str,
                        "prompt+completion": input_data.extra_info['prompt'] + input_data.solution_str,
                        "language": input_data.extra_info['language'],
                    }
                )

            # print(f"HumanEval processed first 1 completion outputs for {language}:")
            # pprint(completion_outputs_for_mxeval_library[:1])

            # Save the completions to a file for evaluation
            output_file = f"answers_{language}_{split}.jsonl"
            with jsonlines.open(output_file, mode="w") as writer:
                for line in completion_outputs_for_mxeval_library:
                    writer.write(line)

            # Create the problem dict based on which problems we have passed to this function
            problem_dict = {
                input_data.extra_info['task_id']: input_data.extra_info 
                for input_data in split_lang_reward_inputs
            }

            # Compute the mxeval evaluation on the code blocks
            pass_at_k = mxeval.evaluation.evaluate_functional_correctness(
                output_file,
                # Powers of 2 from 1 to 256
                k=[2**i for i in range(8)],
                n_workers=16,
                timeout=60,
                problem_file=problem_dict,
            )

            # Parse the result strings in the file to get aggregate and individual pass rates
            ep = ExecutionParser()
            aggregate_pass_rates_dict, _ = ep.parse_execution_results(output_file)
            # Add the individual pass rates from the task_to_individual_pass_rates_dict dict to the wandb rows
            # for comp_out_row in completion_outputs_for_mxeval_library:
                # comp_out_row.update(task_to_individual_pass_rates_dict[comp_out_row["task_id"]])

            # rows_to_log is a list of dicts here, with fields "task_id", "prompt", "generated", "pass",
            # "test_fail", "compilation_error", "runtime_error", "out_of_time", and maybe more
            new_stats = {
                **add_prefix_to_dict(pass_at_k, f"mbxp_{split}_{language}_"),
                **add_prefix_to_dict(aggregate_pass_rates_dict, f"mbxp_{split}_{language}_"),
                # **kl_strings_log,
                # f"mbxp_{split}_{language}_generations": pd.DataFrame(data=completion_outputs_for_mxeval_library),
            }
            log_stats.update(new_stats)
        
    mbxp_scores = [log_stats.copy() for _ in reward_inputs]
    # Repeat the log stats because later the stats are meaned over the batch by default
    return mbxp_scores
