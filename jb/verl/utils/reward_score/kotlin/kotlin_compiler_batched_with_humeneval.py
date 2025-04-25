import logging
from pprint import pprint
from typing import Callable, List

import jsonlines
import mxeval.evaluation
import pandas as pd

from jb.verl.utils.reward_score.kotlin.kotlin_compiler import (
    get_remote_compiler_response,
)
from jb.verl.utils.reward_score.mxeval_execution_parser import ExecutionParser
from jb.verl.utils.reward_score.reward_helper_fns import (
    RewardInput,
    RewardOutput,
    add_prefix_to_dict,
    batch_process_with_mapper,
    create_reward_inputs,
    extract_code_block,
    strip_first_line_from_code_block,
)

logger = logging.getLogger(__file__)

KEXER_DATA_SOURCE = 'JetBrains-Research/KExercises_compilable'
HUMAN_EVAL_DATA_SOURCE = 'jetbrains/Kotlin_HumanEval'


def compute_score_from_kotlin_compiler_humaneval(
    data_sources: List[str], 
    solution_strs: List[str], 
    ground_truths: List[str], 
    extra_infos: List[dict],
    **reward_kwargs,
) -> List[RewardOutput]:
    """
    Compute scores from the Kotlin compiler for HumanEval data source.
    """
    reward_inputs = create_reward_inputs(data_sources, solution_strs, ground_truths, extra_infos)  # noqa: F821
    
    return compute_score_from_kotlin_compiler_humaneval_reward_inputs(reward_inputs)


def process_response_with_zero_reward(inputs: List[RewardInput]) -> List[RewardOutput]:
    """Process inputs without valid Kotlin code blocks."""
    # We don't have any scores to compute for invalid code blocks
    return [0.0] * len(inputs)


def compute_score_from_kotlin_compiler_humaneval_reward_inputs(
    reward_inputs: List[RewardInput]
) -> List[RewardOutput]:
    """
    Process inputs from different data sources with appropriate scoring functions.
    Returns scores in the original input order.
    """
    
    # Define the processor mapper function
    def get_processor(input_data: RewardInput) -> Callable:
        # Extract the Kotlin code for this input
        code_block = extract_code_block(input_data.solution_str, "kotlin")
        
        # Choose processor based on whether code extraction was successful
        if code_block is None:
            return process_response_with_zero_reward

        input_data.extra_info['code_block'] = code_block
        
        if input_data.data_source != HUMAN_EVAL_DATA_SOURCE and input_data.data_source != KEXER_DATA_SOURCE:
            raise ValueError(f'Unknown data source: {input_data.data_source}')

        if input_data.data_source == KEXER_DATA_SOURCE:
            return kexer_score
        
        # If we're here, we know the data source is HumanEval
        assert input_data.data_source == HUMAN_EVAL_DATA_SOURCE

        # problem_prefix = input_data.extra_info['problem']
        input_data.extra_info['completion'] = strip_first_line_from_code_block(code_block)

        # If we're here, we know we have a humaneval problem and the problem prefix is in the solution string
        # If we were using the multilingual evaluation, we would extract the language here and pass it to the humaneval score function to evaluate the appropriate language
        return humaneval_score
    
    # Process with the mapper
    return batch_process_with_mapper(reward_inputs, get_processor)


def kexer_score(reward_inputs: List[RewardInput]) -> List[RewardOutput]:
    """
    Score function for KExercises data source.
    """
    # Extract code blocks (we know they're all valid at this point)
    code_blocks = [input_data.extra_info['code_block'] for input_data in reward_inputs]
    # Compute whether the code blocks compile
    _, responses = get_remote_compiler_response(code_blocks)
    return [1 if response == 0 else 0 for response in responses]


def humaneval_score(reward_inputs: List[RewardInput]) -> List[RewardOutput]:
    """
    Score function for HumanEval data source.
    """
    if len(reward_inputs) != 161:
        logger.warning(f"HumanEval score function received {len(reward_inputs)} inputs, expected 161 for Kotlin HumanEval (assuming k=1)")

    completion_outputs_for_mxeval_library = []
    for input_data in reward_inputs:
        completion_outputs_for_mxeval_library.append(
            {
                "task_id": input_data.extra_info['task_id'],
                "prompt": input_data.extra_info['prompt'],
                "completion": input_data.extra_info['completion'],
                "prompt+completion": input_data.extra_info['prompt'] + input_data.extra_info['completion'],
                "language": input_data.extra_info['language'],
            }
        )
    
    print("HumanEval processed first 5 completion outputs:")
    pprint(completion_outputs_for_mxeval_library[:5])
    
    # Save the completions to a file for evaluation
    output_file = "answers.jsonl"
    with jsonlines.open(output_file, mode="w") as writer:
        for line in completion_outputs_for_mxeval_library:
            writer.write(line)
    
    # Create the problem dict based on which problems we have passed to this function
    problem_dict = {input_data.extra_info['task_id']: input_data.extra_info for input_data in reward_inputs}

    # Compute the mxeval evaluation on the code blocks
    pass_at_k = mxeval.evaluation.evaluate_functional_correctness(
        output_file,
        k=[1, 5],
        n_workers=16,
        timeout=60,
        problem_file=problem_dict,
    )

    # Parse the result strings in the file to get aggregate and individual pass rates
    ep = ExecutionParser()
    aggregate_pass_rates_dict, task_to_individual_pass_rates_dict = ep.parse_execution_results(output_file)
    # Add the individual pass rates from the task_to_individual_pass_rates_dict dict to the wandb rows
    for comp_out_row in completion_outputs_for_mxeval_library:
        comp_out_row.update(task_to_individual_pass_rates_dict[comp_out_row["task_id"]])

    # TODO ONCE THE EVALUATION IS MULTILINGUAL, WE HAVE TO SPLIT BY LANGUAGE HERE TO LOG IT INTO THE DICT

    # rows_to_log is a list of dicts here, with fields "task_id", "prompt", "generated", "pass",
    # "test_fail", "compilation_error", "runtime_error", "out_of_time", and maybe more
    log_stats = {
        # Test to make sure the mxeval score does not affect the kexercises score
        "score": 0.0,
        **add_prefix_to_dict(pass_at_k, "humaneval_kotlin_"),
        **add_prefix_to_dict(aggregate_pass_rates_dict, "humaneval_kotlin_"),
        # **kl_strings_log,
        "humaneval_kotlin_generations": pd.DataFrame(data=completion_outputs_for_mxeval_library),
    }
    humaneval_scores = [log_stats for _ in reward_inputs]
    # Repeat the log stats because later the stats are meaned over the batch by default
    return humaneval_scores
