import json

import requests

from jb.verl.utils.reward_score.reward_helper_fns import extract_code_block


def compute_score_from_kotlin_compiler(data_source, solution_str, ground_truth, extra_info=None):
    kotlin_code = extract_code_block(solution_str, "kotlin")
    if kotlin_code is None:
        return 0.0
    else:
        return compute_whether_kotlin_code_compiles(data_source, kotlin_code, ground_truth, extra_info)

def compute_whether_kotlin_code_compiles(data_source, kotlin_code, ground_truth, extra_info=None):
    data, responses = get_remote_compiler_response([kotlin_code])
    return 1 if responses[0] == 0 else 0

def get_remote_compiler_response(generations) -> tuple[dict, list[int]]:
    DISTRIBUTED_COMPILATION_SERVICE_URL = "http://compiler-server-patrik.ml4se.svc.cluster.local:8080/api/compiler/test"
    
    generations_list = []
    for i, generation in enumerate(generations):
        generations_list.append(
            {"name": f"File{i}.kt", "text": f"package test{i}\n" + generation + "\nfun main() {}", "publicId": ""}
        )

    headers = {"Accept": "*/*", "Content-Type": "application/json"}

    # Define the payload for the POST request
    payload = {"args": "string", "confType": "java", "files": generations_list}

    data = {"errors": {f"File{i}.kt": ["fail"] for i in range(len(generations))}}

    # Make the POST request
    response = requests.post(
        DISTRIBUTED_COMPILATION_SERVICE_URL, 
        headers=headers, 
        data=json.dumps(payload)
    )

    # Check if the request was successful
    if response.status_code == 200:
        # Parse the JSON response if the content type is JSON
        data = response.json()
        # print("Response Data:", data)
    else:
        print(f"Failed to retrieve data, status code: {response.status_code}")

    # 0 is success and 1 is failure
    responses = [0 if len(error_response) == 0 else 1 for file, error_response in data["errors"].items()]

    return data, responses
