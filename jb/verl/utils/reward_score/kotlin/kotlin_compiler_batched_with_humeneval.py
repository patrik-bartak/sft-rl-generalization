import logging
from typing import Callable, List


from jb.verl.utils.reward_score.humaneval.humaneval_score import humaneval_score
from jb.verl.utils.reward_score.kotlin.kotlin_compiler import (
    get_remote_compiler_response,
)
from jb.verl.utils.reward_score.reward_helper_fns import (
    RewardInput,
    RewardOutput,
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


