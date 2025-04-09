import unittest

from verl.utils.reward_score.reward_helper_fns import (
    strip_prompt_overlap_from_completion,
)


class TestStripPromptOverlap(unittest.TestCase):

    def test_no_overlap(self):
        prompt = "def hello():"
        completion = "print('Hello')"
        self.assertEqual(strip_prompt_overlap_from_completion(prompt, completion), "\"No overlap\"")

    def test_exact_match(self):
        prompt = "def hello():"
        completion = "def hello():"
        self.assertEqual(strip_prompt_overlap_from_completion(prompt, completion), "")

    def test_partial_overlap(self):
        prompt = "def hello():"
        completion = "():\n    print('Hello')"
        self.assertEqual(strip_prompt_overlap_from_completion(prompt, completion), "\n    print('Hello')")

    def test_suffix_overlap(self):
        prompt = "fun sortThird(l: List<Int>): List<Int> {"
        completion = "fun sortThird(l: List<Int>): List<Int> {\n    val x = 1\n}"
        expected = "\n    val x = 1\n}"
        self.assertEqual(strip_prompt_overlap_from_completion(prompt, completion), expected)

    def test_empty_completion(self):
        prompt = "def foo():"
        completion = ""
        self.assertEqual(strip_prompt_overlap_from_completion(prompt, completion), "")

    def test_empty_prompt(self):
        prompt = ""
        completion = "def bar():"
        self.assertEqual(strip_prompt_overlap_from_completion(prompt, completion), "def bar():")

    def test_multiple_possible_overlaps(self):
        prompt = "abcabcabc"
        completion = "abcabcabcxyz"
        self.assertEqual(strip_prompt_overlap_from_completion(prompt, completion), "xyz")

if __name__ == "__main__":
    unittest.main()
