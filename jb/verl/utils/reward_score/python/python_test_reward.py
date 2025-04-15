from jb.verl.utils.reward_score.reward_helper_fns import extract_code_block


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




def compute_score_from_python_tests(data_source, solution_str, ground_truth, extra_info=None):
    python_code = extract_code_block(solution_str, "python")
    if python_code is None:
        return -1.0
    
    # First check if code compiles
    compilation_score = compute_compilation_score(python_code)
    if compilation_score < 0:
        return compilation_score  # Return early if compilation fails
    
    # Then check if tests pass
    test_score = compute_test_score(python_code, extra_info)
    return test_score

def compute_compilation_score(python_code):
    """
    Check if the provided Python code compiles without syntax errors.
    Returns:
        -1.0: If code has syntax errors
        0.0: If code compiles successfully
    """
    try:
        compile(python_code, '<string>', 'exec')
        return 0.0  # Code compiles without syntax errors
    except SyntaxError:
        return -1.0  # Code has syntax errors

def compute_test_score(python_code, extra_info):
    """
    Check if the provided Python code passes the given test cases.
    Returns:
        0.0: If no tests are provided or all tests fail
        0.0-1.0: Proportion of tests that pass (linear scale)
    """
    # If no extra_info or tests are provided, just return that it compiles
    if extra_info is None or 'tests' not in extra_info or not extra_info['tests']:
        return 0.0
        
    # Check if it passes the test cases
    entry_point = extra_info.get('entry_point', None)
    tests = extra_info.get('tests', [])
    
    if not entry_point or not tests:
        return 0.0  # Compiles but no tests to run
        
    # Try to run each test
    test_results = []
    for test_code in tests:
        # Combine the provided code with the test
        full_code = f"{python_code}\n\n{test_code}\n\ntry:\n    check({entry_point})\n    test_passed = True\nexcept Exception as e:\n    test_passed = False\n"
        
        # Create a local namespace to execute the code
        namespace = {}
        try:
            with timeout(seconds=1):
                exec(full_code, namespace)
            test_results.append(namespace.get('test_passed', False))
        except Exception:
            test_results.append(False)
    
    # Return the proportion of tests passed
    if not test_results:
        return 0.0  # No tests were actually run
    return sum(test_results) / len(test_results)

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
