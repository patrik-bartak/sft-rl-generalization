from pprint import pprint
from typing import Dict, List

import requests

from jb.verl.utils.reward_score.reward_helper_fns import extract_code_block


K8S_DEFAULT_SERVER_URL = "http://sandbox-fusion.ml4se.svc.cluster.local:8080"

def compute_score_from_python_tests(data_source, solution_str, ground_truth, extra_info=None, server_url=K8S_DEFAULT_SERVER_URL, verbose=False):
    extract_code = False

    if extract_code:
        python_code = extract_code_block(solution_str, "python")
        if python_code is None:
            return -1.0
    else:
        if "signature_with_docstring_and_imports" in extra_info:
            python_code = extra_info["signature_with_docstring_and_imports"] + solution_str
        else:
            python_code = extra_info["prompt"] + solution_str
    
    # Then check if tests pass
    test_score = compute_test_score(python_code, extra_info, server_url, verbose)
    return test_score

def compute_test_score(python_code, extra_info, server_url=K8S_DEFAULT_SERVER_URL, verbose=False):
    """
    Check if the provided Python code passes the given test cases.
    Returns:
        0.0: If no tests are provided or all tests fail
        0.0-1.0: Proportion of tests that pass (linear scale)
    """
    # If no extra_info or tests are provided, just return that it compiles
    if extra_info is None or 'tests' not in extra_info or not extra_info['tests']:
        raise ValueError("No tests provided")

    entry_point = extra_info.get('entry_point', "None")
    tests = extra_info.get('tests', [])
    if not tests:
        raise ValueError("No tests provided")

    test_results = []

    for test_code in tests:
        full_code = (
            f"{python_code}\n\n"
            f"{test_code}\n\n"
            f"check({entry_point})\n"
        )

        try:
            response = requests.post(server_url + '/run_code', json={
                'code': full_code,
                'language': 'python',
                'run_timeout': 30,
                'compile_timeout': 30,
            })
            
            response_json = response.json()
            status = response_json['status']
            if status.lower() == 'success':
                test_results.append(1.0)
            else:
                stderr = response_json['run_result']['stderr']
                if 'AssertionError' in stderr:
                    if verbose:
                        print(f"!!! Test failed: {stderr}")
                    test_results.append(0.0)
                elif 'SyntaxError' in stderr or 'IndentationError' in stderr:
                    if verbose:
                        print(f"!!! Test failed: {stderr}")
                    test_results.append(-1.0)
                else:
                    if verbose:
                        print(f"!!! Test failed: {stderr}")
                    test_results.append(-1.0)
        except (requests.exceptions.RequestException, ConnectionError, TimeoutError) as e:
            if verbose:
                print(f"!!! Network error occurred: {e}")
            test_results.append(-1.0)  # Mark as error for this test
        except Exception as e:
            if verbose:
                print(f"!!! Unexpected error processing test result: {e}")
            test_results.append(-1.0)  # Mark as error for this test
        
    assert len(test_results) > 0, "No test results"

    reward = sum(test_results) / len(test_results) if test_results else 0.0

    # test_acc checks if all the tests pass
    test_acc = 1.0 if reward == 1.0 else 0.0
    # runtime_acc checks if the code runs without any errors, regardles of whether the tests pass or not
    runtime_acc = 1.0 if all(result != -1.0 for result in test_results) else 0.0
    # test_one_acc checks if the code passes at least one test
    test_one_acc = 1.0 if any(result == 1.0 for result in test_results) else 0.0
    # test_prop_acc checks the proportion of tests that pass
    test_results_no_errors = [result for result in test_results if result >= 0.0]
    test_prop_acc = sum(test_results_no_errors) / len(test_results) if test_results_no_errors else 0.0

    return {
        "score": reward,
        "rew": reward,
        "test_acc": test_acc,
        "runtime_acc": runtime_acc,
        "test_one_acc": test_one_acc,
        "test_prop_acc": test_prop_acc,
        # "full_code": full_code,
    }


def test_python_compiler():
    """Test the Python compiler reward scoring function with different cases."""
    # Test case 1: Code with syntax error (should return -1.0)
    syntax_error_code = """
```python
def broken_function():
    print("This has a syntax error
```
"""
    assert compute_score_from_python_tests(None, syntax_error_code, None) == -1.0
    
    # Test case 2: Valid code but no tests (should return 0.0)
    valid_code_no_tests = """
```python
def return1():
    return 1
```
"""
    assert compute_score_from_python_tests(None, valid_code_no_tests, None) == 0.0
    
    # Test case 3: Valid code with failing test (should return 0.0)
    valid_code_failing_test = """
```python
def return1():
    return 2  # Wrong implementation
```
"""
    extra_info_failing = {
        'entry_point': 'return1',
        'tests': ['def check(candidate):\n    assert candidate() == 1']
    }
    assert compute_score_from_python_tests(None, valid_code_failing_test, None, extra_info_failing) == 0.0
    
    # Test case 4: Valid code with half passing tests (should return 0.5)
    valid_code_half_passing = """
```python
def return1():
    return 1
```
"""
    extra_info_half_passing = {
        'entry_point': 'return1',
        'tests': [
            'def check(candidate):\n    assert candidate() == 1',  # Pass
            'def check(candidate):\n    assert candidate() == 2'   # Fail
        ]
    }
    assert compute_score_from_python_tests(None, valid_code_half_passing, None, extra_info_half_passing) == 0.5
    
    # Test case 5: Valid code with all passing tests (should return 1.0)
    valid_code_all_passing = """
```python
def return1():
    return 1
```
"""
    extra_info_all_passing = {
        'entry_point': 'return1',
        'tests': [
            'def check(candidate):\n    assert candidate() == 1',
            'def check(candidate):\n    assert candidate() != 2',
            'def check(candidate):\n    assert isinstance(candidate(), int)'
        ]
    }
    assert compute_score_from_python_tests(None, valid_code_all_passing, None, extra_info_all_passing) == 1.0
    
    # Test case 6: Timeout
    valid_code_timeout = """
```python
def return1():
    while True:
        pass
```
"""
    extra_info_timeout = {
        'entry_point': 'return1',
        'tests': ['def check(candidate):\n    assert candidate() == 1']
    }
    assert compute_score_from_python_tests(None, valid_code_timeout, None, extra_info_timeout) == 0.0

    # Test the individual functions
    python_code_valid = "def return1():\n    return 1"
    python_code_invalid = "def broken():\n    print('missing quote)"
    
    assert compute_compilation_score(python_code_valid) == 0.0
    assert compute_compilation_score(python_code_invalid) == -1.0
    
    assert compute_test_score(python_code_valid, extra_info_all_passing) == 1.0
    assert compute_test_score(python_code_valid, extra_info_half_passing) == 0.5
    
    print("All tests passed!")

# Run tests if file is executed directly
if __name__ == "__main__":
    test_python_compiler()
