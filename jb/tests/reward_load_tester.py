import json
import time
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed

def send_request(session, url, generations):
    """
    Sends a POST request to the given URL and measures the response time.

    :param session: A requests.Session object for connection reuse.
    :param url: The API endpoint to test.
    :param payload: JSON payload to send with the request.
    :returns: Tuple of (status_code, response_time in seconds).
    """
    start = time.time()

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
        "http://localhost:8080/api/compiler/test", 
        headers=headers, 
        data=json.dumps(payload)
    )

    duration = time.time() - start
    return response.status_code, duration


def load_test(url, code, num_requests=100, concurrency=10, batched=False):
    """
    Performs a simple load test by sending concurrent POST requests to an API.

    :param url: API endpoint to test.
    :param payload: Optional JSON payload for the POST requests.
    :param num_requests: Total number of requests to send.
    :param concurrency: Number of concurrent threads to use.
    """
    results = []
    if not batched:
        with requests.Session() as session:
            with ThreadPoolExecutor(max_workers=concurrency) as executor:
                futures = [
                    executor.submit(send_request, session, url, [code])
                    for _ in range(num_requests)
                ]
                for future in as_completed(futures):
                    result = future.result()
                    results.append(result)
    else:
        with requests.Session() as session:
            results = [send_request(session, url, [code] * num_requests)]

    # Summary
    success = [r for r in results if isinstance(r[0], int) and 200 <= r[0] < 300]
    failures = [r for r in results if not isinstance(r[0], int) or not (200 <= r[0] < 300)]

    print(f"\nTotal Requests: {num_requests}")
    print(f"Successful: {len(success)}")
    print(f"Failed: {len(failures)}")
    if success:
        avg_time = sum(t for _, t in success) / len(success)
        max_time = max(t for _, t in success)
        min_time = min(t for _, t in success)
        print(f"Average Response Time (successes only): {avg_time:.3f} s")
        print(f"Max Response Time (successes only): {max_time:.3f} s")
        print(f"Min Response Time (successes only): {min_time:.3f} s")


test_code = """
fun evaluateExpression(expr: String): Double {
    var pos = -1
    var ch: Int = 0

    fun nextChar() {
        pos++
        ch = if (pos < expr.length) expr[pos].code else -1
    }

    fun eat(charToEat: Int): Boolean {
        while (ch == ' '.code) nextChar()
        if (ch == charToEat) {
            nextChar()
            return true
        }
        return false
    }

    return parse()
}"""


if __name__ == "__main__":
    load_test(
        "http://localhost:8080/api/compiler/test", 
        code=test_code,
        num_requests=1000,
        concurrency=1000,
        # batched=True,
    )

# Large function: 
# Separate:
# Total Requests: 1000
# Successful: 1000
# Failed: 0
# Average Response Time (successes only): 55.665 s
# Max Response Time (successes only): 111.216 s
# Min Response Time (successes only): 0.329 s

# Batched:
# Total Requests: 1000
# Successful: 1000
# Failed: 0
# Average Response Time (successes only): 24.208 s
# Max Response Time (successes only): 24.208 s
# Min Response Time (successes only): 24.208 s

# Small function:
# Separate:
# Total Requests: 1000
# Successful: 1000
# Failed: 0
# Average Response Time (successes only): 45.125 s
# Max Response Time (successes only): 86.073 s
# Min Response Time (successes only): 0.518 s

# Batched:
# Total Requests: 1000
# Successful: 1
# Failed: 0
# Average Response Time (successes only): 5.709 s
# Max Response Time (successes only): 5.709 s
# Min Response Time (successes only): 5.709 s
