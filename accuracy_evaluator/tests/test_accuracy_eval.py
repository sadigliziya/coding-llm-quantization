"""
Tests for the Accuracy Evaluator.

Run from the project root with:
    python -m unittest discover -s tests -v

Everything runs against the offline bundled sample datasets and the
MockInferenceServer, so no network, no HuggingFace `datasets`, and no live
model are required. The three mock modes exercise the full taxonomy:
    oracle -> correct code passes
    buggy  -> compiles but fails tests  (wrong_answer / runtime_error)
    empty  -> no code at all            (no_code)
"""
import unittest

from accuracy_eval.contract import Problem, Request, Response, last_assistant_message
from accuracy_eval.datasets_loader import (
    LOADERS,
    load_all,
    load_humaneval,
    load_humaneval_plus,
    load_mbpp,
    load_mbpp_plus,
)
from accuracy_eval.extract import defines_entry_point, extract_code
from accuracy_eval.grader import grade
from accuracy_eval.metrics import aggregate_pass_at_k, pass_at_k
from accuracy_eval.mock_server import MockInferenceServer
from accuracy_eval.runner import evaluate


# --------------------------------------------------------------------------- #
# pass@k math (Chen et al. 2021)
# --------------------------------------------------------------------------- #
class TestMetrics(unittest.TestCase):
    def test_greedy_pass_and_fail(self):
        self.assertEqual(pass_at_k(1, 1, 1), 1.0)   # single correct sample
        self.assertEqual(pass_at_k(1, 0, 1), 0.0)   # single wrong sample

    def test_partial_coverage(self):
        # 1 of 5 samples correct -> pass@1 == 0.2
        self.assertAlmostEqual(pass_at_k(5, 1, 1), 0.2)

    def test_guaranteed_pass_when_few_failures(self):
        # only 1 possible failure but we draw k=2 -> always at least one pass
        self.assertEqual(pass_at_k(2, 1, 2), 1.0)

    def test_k_greater_than_n_raises(self):
        with self.assertRaises(ValueError):
            pass_at_k(1, 1, 2)

    def test_aggregate_empty_is_zero_not_crash(self):
        # empty problem set must not blow up on mean([])
        self.assertEqual(aggregate_pass_at_k([], 1), 0.0)

    def test_aggregate_mean(self):
        self.assertAlmostEqual(aggregate_pass_at_k([(1, 1), (1, 0)], 1), 0.5)


# --------------------------------------------------------------------------- #
# Code extraction
# --------------------------------------------------------------------------- #
class TestExtract(unittest.TestCase):
    def test_extracts_last_fenced_block(self):
        raw = "blah\n```python\ndef f():\n    return 1\n```\n"
        self.assertEqual(extract_code(raw), "def f():\n    return 1")

    def test_plain_text_used_as_is(self):
        self.assertEqual(extract_code("def f():\n    return 1"), "def f():\n    return 1")

    def test_none_and_empty(self):
        self.assertEqual(extract_code(None), "")
        self.assertEqual(extract_code(""), "")

    def test_defines_entry_point(self):
        self.assertTrue(defines_entry_point("def foo():\n    pass", "foo"))
        self.assertFalse(defines_entry_point("def bar():\n    pass", "foo"))


# --------------------------------------------------------------------------- #
# Contract helper
# --------------------------------------------------------------------------- #
class TestContract(unittest.TestCase):
    def test_last_assistant_message(self):
        conv = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
        self.assertEqual(last_assistant_message(conv), "a")

    def test_empty_and_none_conversation(self):
        self.assertEqual(last_assistant_message([]), "")
        self.assertEqual(last_assistant_message(None), "")

    def test_none_content_becomes_empty_string(self):
        conv = [{"role": "assistant", "content": None}]
        self.assertEqual(last_assistant_message(conv), "")


# --------------------------------------------------------------------------- #
# Grader — a hand-built Problem so the taxonomy is checked directly
# --------------------------------------------------------------------------- #
_PROBLEM = Problem(
    task_id="T/0",
    dataset="unit",
    language="python",
    prompt="def add(a, b):\n    ",
    entry_point="add",
    test_code="assert add(2, 3) == 5\n",
    canonical_solution="def add(a, b):\n    return a + b\n",
)


class TestGrader(unittest.TestCase):
    def test_correct_code_passes(self):
        g = grade("def add(a, b):\n    return a + b\n", _PROBLEM)
        self.assertTrue(g.passed)
        self.assertEqual(g.error_type, "passed")

    def test_wrong_answer(self):
        g = grade("def add(a, b):\n    return a - b\n", _PROBLEM)
        self.assertFalse(g.passed)
        self.assertEqual(g.error_type, "wrong_answer")

    def test_missing_entry_point_is_no_code(self):
        g = grade("x = 1\n", _PROBLEM)
        self.assertFalse(g.passed)
        self.assertEqual(g.error_type, "no_code")

    def test_empty_code_is_no_code(self):
        g = grade("", _PROBLEM)
        self.assertFalse(g.passed)
        self.assertEqual(g.error_type, "no_code")

    def test_syntax_error(self):
        g = grade("def add(a, b):\n    return a +\n", _PROBLEM)
        self.assertFalse(g.passed)
        self.assertEqual(g.error_type, "syntax_error")


# --------------------------------------------------------------------------- #
# Dataset loaders (offline bundled sample)
# --------------------------------------------------------------------------- #
class TestLoaders(unittest.TestCase):
    def test_humaneval_sample_loads(self):
        probs = load_humaneval()
        self.assertGreater(len(probs), 0)
        self.assertTrue(all(p.dataset == "humaneval" for p in probs))
        self.assertTrue(all(p.entry_point for p in probs))

    def test_mbpp_sample_loads_and_normalizes_task_id(self):
        probs = load_mbpp()
        self.assertGreater(len(probs), 0)
        self.assertTrue(all(isinstance(p.task_id, str) for p in probs))
        self.assertTrue(all(p.dataset == "mbpp" for p in probs))

    def test_humaneval_plus_sample_loads(self):
        probs = load_humaneval_plus()
        self.assertGreater(len(probs), 0)
        self.assertTrue(all(p.dataset == "humaneval_plus" for p in probs))
        self.assertTrue(all(p.entry_point for p in probs))
        self.assertTrue(all("check(" in p.test_code for p in probs))

    def test_mbpp_plus_sample_loads_and_normalizes_task_id(self):
        probs = load_mbpp_plus()
        self.assertGreater(len(probs), 0)
        self.assertTrue(all(isinstance(p.task_id, str) for p in probs))
        self.assertTrue(all(p.dataset == "mbpp_plus" for p in probs))

    def test_load_all_covers_every_registered_dataset(self):
        datasets = {p.dataset for p in load_all()}
        self.assertEqual(datasets, set(LOADERS))

    def test_limit_is_respected_per_loader(self):
        for load in LOADERS.values():
            self.assertLessEqual(len(load(limit=1)), 1)


# --------------------------------------------------------------------------- #
# End-to-end evaluation through the runner + mock server
# --------------------------------------------------------------------------- #
class TestEvaluateEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.problems = load_all()

    def test_oracle_gets_perfect_score(self):
        server = MockInferenceServer(self.problems, mode="oracle", config_id="mock-oracle")
        result = evaluate(server, self.problems, n_samples=1)
        self.assertEqual(result["config_id"], "mock-oracle")
        self.assertEqual(result["metrics"]["pass@1"], 1.0)
        self.assertTrue(all(r["passed"] for r in result["rows"]))

    def test_buggy_fails_with_expected_taxonomy(self):
        server = MockInferenceServer(self.problems, mode="buggy", config_id="mock-buggy")
        result = evaluate(server, self.problems, n_samples=1)
        self.assertEqual(result["metrics"]["pass@1"], 0.0)
        self.assertTrue(all(not r["passed"] for r in result["rows"]))
        self.assertTrue(all(
            r["error_type"] in {"wrong_answer", "runtime_error"} for r in result["rows"]
        ))

    def test_empty_registers_no_code(self):
        server = MockInferenceServer(self.problems, mode="empty", config_id="mock-empty")
        result = evaluate(server, self.problems, n_samples=1)
        self.assertEqual(result["metrics"]["pass@1"], 0.0)
        self.assertTrue(all(r["error_type"] == "no_code" for r in result["rows"]))

    def test_empty_problem_set_does_not_crash(self):
        server = MockInferenceServer([], mode="oracle")
        result = evaluate(server, [], n_samples=1)
        self.assertEqual(result["n_problems"], 0)
        self.assertEqual(result["rows"], [])
        self.assertEqual(result["metrics"]["pass@1"], 0.0)

    def test_invalid_n_samples_raises(self):
        server = MockInferenceServer(self.problems, mode="oracle")
        with self.assertRaises(ValueError):
            evaluate(server, self.problems, n_samples=0)

    def test_writes_jsonl(self):
        import json
        import os
        import tempfile

        server = MockInferenceServer(self.problems, mode="oracle", config_id="mock-oracle")
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "results.jsonl")
            evaluate(server, self.problems, n_samples=1, out_path=out)
            with open(out, encoding="utf-8") as f:
                lines = [json.loads(line) for line in f if line.strip()]
        self.assertEqual(len(lines), len(self.problems))
        self.assertTrue(all(row["config_id"] == "mock-oracle" for row in lines))


if __name__ == "__main__":
    unittest.main()
