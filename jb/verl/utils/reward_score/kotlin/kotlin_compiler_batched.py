from jb.verl.utils.reward_score.kotlin.kotlin_compiler import get_remote_compiler_response
from jb.verl.utils.reward_score.reward_helper_fns import extract_code_block


def compute_score_from_kotlin_compiler(data_sources, solution_strs, ground_truths, extra_infos) -> list[float] | list[dict]:
    """
    Return can either be a list of float scores, or a list of dicts that contain a score key and any other extra information. 
    """

    kotlin_codes = [extract_code_block(solution_str, "kotlin") for solution_str in solution_strs]

    # get the kotlin codes that are not None, as well as the respective indices
    kotlin_codes_to_process = [kotlin_code for kotlin_code in kotlin_codes if kotlin_code is not None]
    indices = [i for i, kotlin_code in enumerate(kotlin_codes) if kotlin_code is not None]

    data_sources_to_process = [data_sources[i] for i in indices]
    ground_truths_to_process = [ground_truths[i] for i in indices]
    extra_infos_to_process = [extra_infos[i] for i in indices]

    returns_from_compiler = compute_whether_kotlin_code_compiles_batched(
        data_sources_to_process, 
        kotlin_codes_to_process, 
        ground_truths_to_process, 
        extra_infos_to_process,
    )

    returns = [0] * len(solution_strs)
    for i, kotlin_code in enumerate(kotlin_codes):
        if kotlin_code is None:
            returns[i] = 0
        else:
            returns[i] = returns_from_compiler[indices.index(i)]

    return returns

def compute_whether_kotlin_code_compiles_batched(data_sources, kotlin_codes, ground_truths, extra_infos):
    data, responses = get_remote_compiler_response(kotlin_codes)
    return [1 if response == 0 else 0 for response in responses]
