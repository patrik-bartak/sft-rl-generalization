import re
from dataclasses import dataclass
from typing import Callable, List, Optional


@dataclass
class RewardInput:
    batch_idx: int
    data_source: str
    solution_str: str
    ground_truth: str
    extra_info: dict


# Each output is either a float score or a dict containing a score key and some extra data
RewardOutput = float | dict

# A function that maps a RewardInput to a function that processes a list of RewardInputs and returns a list of RewardOutputs
ProcessorMapper = Callable[[RewardInput], Callable[[List[RewardInput]], List[RewardOutput]]]


def create_reward_inputs(data_sources, solution_strs, ground_truths, extra_infos):
    return [    
        RewardInput(idx, data_source, solution_str, ground_truth, extra_info) 
        for idx, (data_source, solution_str, ground_truth, extra_info) 
        in enumerate(zip(data_sources, solution_strs, ground_truths, extra_infos))
    ]


def batch_process_with_mapper(
    items: List[RewardInput],
    processor_mapper: ProcessorMapper
) -> List[RewardOutput]:
    """
    A generic function to process a batch of items using a mapper function.

    Args:
        items: List of items to process
        processor_mapper: A function that maps each item to its appropriate processing function

    Returns:
        Results in the original order of the input items
    """
    # Group items by their processor function
    grouped_items = {}
    for idx, item in enumerate(items):
        processor = processor_mapper(item)
        # Use the function object's id as a key for grouping
        processor_id = id(processor)

        if processor_id not in grouped_items:
            grouped_items[processor_id] = {
                'processor': processor,
                'items': [],
                'indices': []
            }

        grouped_items[processor_id]['items'].append(item)
        grouped_items[processor_id]['indices'].append(idx)

    # Process each group with its corresponding function
    results = [None] * len(items)  # Placeholder values

    for group_info in grouped_items.values():
        processor = group_info['processor']
        batch_items = group_info['items']
        indices = group_info['indices']

        # Process this batch
        batch_results = processor(batch_items)

        # Place results in the correct positions
        for idx, result in zip(indices, batch_results):
            results[idx] = result

    return results


def add_prefix_to_dict(d: dict, prefix: str) -> dict:
    """
    Add a prefix to every key in a dictionary.

    Args:
        d: The input dictionary
        prefix: The prefix to add to each key

    Returns:
        A new dictionary with prefixed keys and original values
    """
    return {prefix + k: v for k, v in d.items()}


def strip_prompt_overlap_from_completion(prompt: str, completion: str) -> str:
    """
    Removes any overlapping suffix of the prompt that appears at the beginning of the completion.

    :param prompt: The original prompt string.
    :param completion: The raw model completion string.
    :return: Completion with the prompt suffix overlap stripped from the beginning.
    """
    max_overlap = 0
    for i in range(len(prompt)):
        suffix = prompt[i:]
        if completion.startswith(suffix):
            max_overlap = max(max_overlap, len(suffix))
    if max_overlap == 0:
        return "\"No overlap\""
    else:
        return completion[max_overlap:]


def strip_first_line_from_code_block(code_block: str) -> str:
    """
    Strips the first line from the code block.
    """
    if "\n" not in code_block:
        return code_block
    return code_block.split("\n", 1)[1]


def extract_code_block(text: str, language: str = "kotlin") -> Optional[str]:
    """
    Extracts the Kotlin code block from a string, if present.

    The function looks for a code block delimited by triple backticks with
    the language identifier 'kotlin' and returns the enclosed code.

    :param text: The input string that may contain a Kotlin code block.
    :type text: str
    :return: The Kotlin code block content, or None if not found.
    :rtype: Optional[str]
    """
    match = re.search(rf"```{language}\s+(.*?)```", text, re.DOTALL)
    return match.group(1).strip() if match else None


import signal


class TimeoutError(Exception):
    pass


class timeout:

    def __init__(self, seconds=1, error_message='Timeout'):
        self.seconds = seconds
        self.error_message = error_message

    def handle_timeout(self, signum, frame):
        raise TimeoutError(self.error_message)

    def __enter__(self):
        signal.signal(signal.SIGALRM, self.handle_timeout)
        signal.alarm(self.seconds)

    def __exit__(self, type, value, traceback):
        signal.alarm(0)


