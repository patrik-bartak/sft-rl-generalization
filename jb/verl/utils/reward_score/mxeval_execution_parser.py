from datetime import datetime
from pathlib import Path
from typing import Tuple

import pandas as pd


class ExecutionParser:
    def __init__(self):
        self.results_description = [
            ("pass_rate", "passed"),
            ("test_fail_rate", "test"),
            ("compilation_error_rate", "error"),
            ("runtime_error_rate", "Exception"),
            ("out_of_time_rate", "timed out"),
        ]

        self.temp = None

    def parse_execution_results(self, output_file: str) -> Tuple[dict, dict]:
        model_execution_results = Path(output_file + "_results.jsonl")

        results = pd.read_json(model_execution_results, lines=True)

        aggregate_rates_dict = dict()
        # Replace empty string with passed
        results.loc[results.passed, "result"] = "passed"

        for metric_name, keyword_to_look_for in self.results_description:
            # Checking if the compilation message contains the keyword
            result_has_keyword = results.result.str.contains(keyword_to_look_for)
            # Noting down individual pass rates
            # Removing the suffix because it is not a rate for individual rows, rather a boolean
            results["is_" + metric_name.removesuffix("_rate")] = result_has_keyword
            # Calculating the aggregate rates
            aggregate_rates_dict[metric_name] = self.get_rate(sum(result_has_keyword), len(results))

        results = results.drop(columns=["passed"])

        # Make dict with task_id as key for easy handling
        results = results.set_index("task_id")
        dict_by_task_id = results.to_dict(orient="index")

        return aggregate_rates_dict, dict_by_task_id

    @staticmethod
    def timestamp(short=False) -> str:
        return datetime.now().strftime("%H-%M") if short else datetime.now().strftime("%Y%m%d-%H-%M")

    @staticmethod
    def get_rate(scores: int, total: int) -> float:
        return round(100 * scores / total, 2)
