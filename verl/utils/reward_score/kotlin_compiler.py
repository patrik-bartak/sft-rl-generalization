import json
import re
from typing import Optional

import requests


def compute_score_from_kotlin_compiler(data_source, solution_str, ground_truth, extra_info=None):
    kotlin_code = extract_kotlin_code_block(solution_str)
    if kotlin_code is None:
        return 0.0
    else:
        return compute_whether_kotlin_code_compiles(data_source, kotlin_code, ground_truth, extra_info)

def extract_kotlin_code_block(text: str) -> Optional[str]:
    """
    Extracts the Kotlin code block from a string, if present.

    The function looks for a code block delimited by triple backticks with
    the language identifier 'kotlin' and returns the enclosed code.

    :param text: The input string that may contain a Kotlin code block.
    :type text: str
    :return: The Kotlin code block content, or None if not found.
    :rtype: Optional[str]
    """
    match = re.search(r"```kotlin\s+(.*?)```", text, re.DOTALL)
    return match.group(1).strip() if match else None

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
