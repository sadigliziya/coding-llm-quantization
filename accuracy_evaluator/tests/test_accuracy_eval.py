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

setUpModule pins $ACCURACY_DATASET_SOURCE=offline to make that docstring true.
Without it the loaders reach for the hub whenever `datasets` happens to be
installed, which turned this suite into a slow, network-dependent one that
graded the full 963-problem benchmark instead of the 14 bundled samples.
"""
import contextlib
import io
import json
import os
import re
import sys
import unittest
from unittest import mock

from accuracy_eval.contract import Problem, Request, Response, last_assistant_message
from accuracy_eval.datasets_loader import (
    LOADERS,
    PYTHON_LOADERS,
    SOURCE_BUNDLED,
    DatasetSourceError,
    _ensure_check_invoked,
    _guess_entry_point,
    _load_rows,
    _normalize_mbpp_rows,
    load_all,
    load_humaneval,
    load_humaneval_plus,
    load_mbpp,
    load_mbpp_plus,
    source_policy,
)
from accuracy_eval.extract import defines_entry_point, extract_code
from accuracy_eval.grader import _build_program, _strip_cpp_main, grade
from accuracy_eval.metrics import aggregate_pass_at_k, pass_at_k
from accuracy_eval.mock_server import MockInferenceServer
from accuracy_eval.prompts import build_prompt
from accuracy_eval.runner import evaluate
from accuracy_eval.sandbox import find_cpp_compiler, run_code, run_cpp

_SOURCE_ENV = "ACCURACY_DATASET_SOURCE"
_saved_source_env = None


def setUpModule():
    global _saved_source_env
    _saved_source_env = os.environ.get(_SOURCE_ENV)
    os.environ[_SOURCE_ENV] = "offline"


def tearDownModule():
    if _saved_source_env is None:
        os.environ.pop(_SOURCE_ENV, None)
    else:
        os.environ[_SOURCE_ENV] = _saved_source_env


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
# Code extraction when a failed agentic turn leaves a trailing ```json tool call
# --------------------------------------------------------------------------- #
class TestExtractAgenticLeftover(unittest.TestCase):
    """The model writes the function in a ```python block, then appends a ```json
    tool call in the SAME turn (the loop failed to parse it out). extract_code
    must return the function, not the JSON — which graded as no_code before."""

    _RAW = (
        "```python\n"
        "def has_close_elements(numbers, threshold):\n"
        "    return False\n"
        "```\n\n"
        "Let's test it with the execute_python tool:\n\n"
        "```json\n"
        '{"name": "execute_python", "arguments": {"code": "print(1)"}}\n'
        "```"
    )

    def test_entry_point_block_is_picked_over_trailing_json(self):
        code = extract_code(self._RAW, entry_point="has_close_elements")
        self.assertIn("def has_close_elements", code)
        self.assertFalse(code.strip().startswith("{"))

    def test_without_entry_point_still_skips_the_tool_call_json(self):
        code = extract_code(self._RAW)
        self.assertNotIn('"arguments"', code)
        self.assertIn("def has_close_elements", code)

    def test_malformed_tool_call_json_is_still_skipped(self):
        # String-shaped detection, not json.loads, so a broken call is skipped too.
        raw = ("```python\ndef f():\n    return 1\n```\n\n"
               '```json\n{"name": "execute_python", "arguments": {not valid}}\n```')
        self.assertIn("def f", extract_code(raw))

    def test_baseline_single_block_unaffected(self):
        raw = "```python\ndef add(a, b):\n    return a + b\n```"
        self.assertEqual(extract_code(raw, entry_point="add"),
                         "def add(a, b):\n    return a + b")

    def test_cpp_entry_point_picked_over_trailing_json(self):
        raw = ("```cpp\nint f(int x) { return x; }\n```\n\n"
               '```json\n{"name": "execute_cpp", "arguments": {}}\n```')
        code = extract_code(raw, entry_point="f", language="cpp")
        self.assertIn("int f(int x)", code)


# --------------------------------------------------------------------------- #
# The AGENTIC --tool-call-pattern accuracy.sh sets for the server
# --------------------------------------------------------------------------- #
class TestAgenticToolCallPattern(unittest.TestCase):
    """The server compiles --tool-call-pattern with re.DOTALL and searches it
    with finditer. The AGENTIC pattern must catch the model's EMBEDDED ```json
    tool call while never matching a ```python code block, in ONE capture group."""

    # Mirrors accuracy.sh's AGENTIC pattern. There the backtick is written \\x60
    # so bash does not run command substitution; here real backticks, same regex.
    # test_accuracy_sh_still_carries_this_pattern guards against drift.
    PATTERN = (r"(?:```json\s*|<tool_call>\s*|<tools>\s*)(.*?)"
               r"(?:\s*```|\s*</tool_call>|\s*</tools>)")

    def _find(self, text):
        return list(re.compile(self.PATTERN, re.DOTALL).finditer(text))

    def test_matches_embedded_json_fence_and_captures_valid_json(self):
        text = ("```python\ndef f(): pass\n```\n\n"
                '```json\n{"name": "execute_python", "arguments": {}}\n```')
        matches = self._find(text)
        self.assertEqual(len(matches), 1)
        self.assertEqual(json.loads(matches[0].group(1))["name"], "execute_python")

    def test_does_not_match_a_python_code_block(self):
        self.assertEqual(self._find("```python\ndef f():\n    return 1\n```"), [])

    def test_still_matches_hermes_tags(self):
        self.assertEqual(len(self._find('<tool_call>\n{"name": "x"}\n</tool_call>')), 1)

    def test_exactly_one_capture_group(self):
        # model_runner._parse_tool_calls reads group(1); more than one breaks it.
        self.assertEqual(re.compile(self.PATTERN).groups, 1)

    def test_accuracy_sh_still_carries_this_pattern(self):
        from pathlib import Path
        sh = Path(__file__).resolve().parents[2] / "accuracy.sh"
        self.assertIn(r"\x60\x60\x60json", sh.read_text(encoding="utf-8"))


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
        # Python only: every mock mode replays canonical_solution, and MultiPL-E
        # (the C++ sets) ships none. See MockInferenceServer's docstring.
        cls.problems = [p for name in PYTHON_LOADERS for p in LOADERS[name]()]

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


# --------------------------------------------------------------------------- #
# Prompt building — the two shapes, and MBPP's unguessable entry point
# --------------------------------------------------------------------------- #
_MBPP_SHAPED = Problem(
    task_id="Mbpp/1", dataset="mbpp", language="python",
    prompt="Write a python function to remove the first and last occurrence of a character.",
    entry_point="remove_Occ",
    test_code='assert remove_Occ("hello","l") == "heo"\n',
    canonical_solution="def remove_Occ(s, ch):\n    return s\n",
)


class TestPrompts(unittest.TestCase):
    def test_humaneval_shaped_asks_for_completion(self):
        # `prompt` already defines the entry point, so no tests are appended.
        text = build_prompt(_PROBLEM)
        self.assertIn("def add(a, b):", text)
        self.assertNotIn("assert add(2, 3)", text)

    def test_mbpp_shaped_prompt_carries_the_entry_point(self):
        """The regression that mattered: MBPP ships only prose, but grading
        demands one exact function name. If the prompt does not carry the name,
        the model cannot guess it and every MBPP sample grades as no_code."""
        text = build_prompt(_MBPP_SHAPED)
        self.assertIn("remove_Occ", text)
        self.assertIn('assert remove_Occ("hello","l") == "heo"', text)

    def test_mbpp_shaped_prompt_includes_the_description(self):
        self.assertIn("remove the first and last occurrence",
                      build_prompt(_MBPP_SHAPED))

    def test_every_real_problem_prompt_names_its_entry_point(self):
        """Across every bundled dataset, whatever the shape, the model is always
        told the name it is graded on."""
        for p in load_all():
            self.assertIn(p.entry_point, build_prompt(p), f"{p.task_id} hides its entry point")


# --------------------------------------------------------------------------- #
# Sandbox
# --------------------------------------------------------------------------- #
class TestSandbox(unittest.TestCase):
    def test_non_ascii_source_runs(self):
        """Regression: the temp file was opened without an explicit encoding, so
        on Windows (cp1252) any non-ASCII in a real problem or in model output
        raised UnicodeEncodeError and killed the whole run instead of grading."""
        res = run_code('# —"…é中\ns = "naïve café"\nassert s.startswith("na")\nprint(s)\n')
        self.assertTrue(res.ok, res.detail)
        self.assertEqual(res.status, "passed")

    def test_non_ascii_in_failure_output_is_classified(self):
        res = run_code('raise ValueError("café 中文")\n')
        self.assertFalse(res.ok)
        self.assertEqual(res.status, "runtime_error")

    def test_timeout(self):
        res = run_code("while True:\n    pass\n", timeout=1.0)
        self.assertFalse(res.ok)
        self.assertEqual(res.status, "timeout")


# --------------------------------------------------------------------------- #
# Dataset source policy
# --------------------------------------------------------------------------- #
class TestDatasetSourcePolicy(unittest.TestCase):
    def test_offline_policy_is_active_in_this_suite(self):
        self.assertEqual(source_policy(), "offline")

    def test_offline_policy_uses_bundled_sample_without_touching_the_hub(self):
        rows, source = _load_rows("openai/openai_humaneval", None, "test",
                                  "sample_humaneval.jsonl")
        self.assertEqual(source, SOURCE_BUNDLED)
        self.assertGreater(len(rows), 0)

    def test_unknown_policy_raises(self):
        with mock.patch.dict(os.environ, {_SOURCE_ENV: "nonsense"}):
            with self.assertRaises(ValueError):
                source_policy()

    def test_strict_policy_refuses_the_bundled_fallback(self):
        """A Kaggle notebook with internet disabled must fail loudly rather than
        silently score pass@1 over 3 bundled problems. sys.modules['datasets']
        = None makes the `from datasets import ...` raise, standing in for an
        unreachable hub."""
        with mock.patch.dict(os.environ, {_SOURCE_ENV: "strict"}), \
             mock.patch.dict(sys.modules, {"datasets": None}):
            with self.assertRaises(DatasetSourceError):
                _load_rows("openai/openai_humaneval", None, "test",
                           "sample_humaneval.jsonl")

    def test_auto_policy_falls_back_instead_of_raising(self):
        with mock.patch.dict(os.environ, {_SOURCE_ENV: "auto"}), \
             mock.patch.dict(sys.modules, {"datasets": None}):
            rows, source = _load_rows("openai/openai_humaneval", None, "test",
                                      "sample_humaneval.jsonl")
        self.assertEqual(source, SOURCE_BUNDLED)
        self.assertGreater(len(rows), 0)


# --------------------------------------------------------------------------- #
# The harness must actually EXECUTE: wrong code has to fail
# --------------------------------------------------------------------------- #
class TestWrongCodeIsRejected(unittest.TestCase):
    """The inverse of the oracle check, and the only thing that catches a test
    suite that never runs.

    HumanEval/HumanEval+ ship a `test` field that DEFINES check(candidate) but
    never CALLS it. Grading candidate+test then just defined a function and
    exited 0, scoring every sample `passed` — live, all 164 HumanEval and all
    164 HumanEval+ problems passed for a stub returning None, at every
    quantisation. An oracle (correct code must pass) cannot detect this, since
    a harness that never executes passes correct code too.
    """

    def test_stub_fails_every_python_benchmark(self):
        for name in PYTHON_LOADERS:
            for p in LOADERS[name](None):
                stub = f"def {p.entry_point}(*args, **kwargs):\n    return None\n"
                g = grade(stub, p)
                self.assertFalse(
                    g.passed,
                    f"{p.task_id} ({name}): a stub returning None was graded "
                    f"'{g.error_type}' — the test harness is not executing.",
                )

    def test_humaneval_harness_is_invoked(self):
        """The concrete regression: the appended check(<entry_point>) call."""
        for name in ("humaneval", "humaneval_plus"):
            for p in LOADERS[name](None):
                self.assertRegex(
                    p.test_code, rf"(?m)^\s*check\({re.escape(p.entry_point)}\)",
                    f"{p.task_id}: harness defines check() but never calls it",
                )

    def test_ensure_check_invoked_is_idempotent(self):
        already = "def check(candidate):\n    assert candidate(1) == 1\n\ncheck(f)\n"
        self.assertEqual(_ensure_check_invoked(already, "f"), already)

    def test_ensure_check_invoked_leaves_bare_asserts_alone(self):
        mbpp_style = "assert add(2, 3) == 5\n"
        self.assertEqual(_ensure_check_invoked(mbpp_style, "add"), mbpp_style)


# --------------------------------------------------------------------------- #
# MBPP+ grades on the EvalPlus harness, but never shows it to the model
# --------------------------------------------------------------------------- #
_MBPP_PLUS_ROW = {
    "task_id": 2,
    "prompt": "Write a function to find the shared elements.",
    "code": "def similar_elements(a, b):\n    return tuple(set(a) & set(b))\n",
    "test_imports": [],
    "test_list": ["assert set(similar_elements((3,4),(4,5))) == set((4,))"],
    "test": "# " + "x" * 5000 + "\nassert similar_elements((3,4),(4,5)) == (4,)\n",
}


class TestMbppPlusExtendedTests(unittest.TestCase):
    def test_plus_grades_on_the_extended_harness(self):
        """Without this, mbpp_plus read `test_list` — the ORIGINAL three MBPP
        asserts — making it a byte-identical copy of mbpp's weak tests, so the
        MBPP -> MBPP+ comparison was flat by construction."""
        p = _normalize_mbpp_rows([_MBPP_PLUS_ROW], "mbpp_plus", use_extended_test=True)[0]
        self.assertEqual(p.test_code, _MBPP_PLUS_ROW["test"].strip())
        self.assertNotIn("assert set(similar_elements", p.test_code)

    def test_base_mbpp_still_grades_on_its_asserts(self):
        p = _normalize_mbpp_rows([_MBPP_PLUS_ROW], "mbpp", use_extended_test=False)[0]
        self.assertIn("assert set(similar_elements", p.test_code)
        self.assertNotIn("xxxxx", p.test_code)

    def test_the_extended_harness_never_reaches_the_prompt(self):
        """It is ~9KB of generated cases with every expected output inlined."""
        p = _normalize_mbpp_rows([_MBPP_PLUS_ROW], "mbpp_plus", use_extended_test=True)[0]
        text = build_prompt(p)
        self.assertNotIn("xxxxx", text)
        self.assertIn("similar_elements", text)
        self.assertLess(len(text), 1000)

    def test_missing_extended_column_falls_back(self):
        """The bundled offline samples carry no `test` column."""
        row = {k: v for k, v in _MBPP_PLUS_ROW.items() if k != "test"}
        p = _normalize_mbpp_rows([row], "mbpp_plus", use_extended_test=True)[0]
        self.assertIn("assert set(similar_elements", p.test_code)


# --------------------------------------------------------------------------- #
# MBPP entry-point derivation
# --------------------------------------------------------------------------- #
class TestGuessEntryPoint(unittest.TestCase):
    """The entry point is the defined function the tests CALL. Taking the first
    `def` picks a helper on real rows (Mbpp/18, /56, /70), which makes the
    problem unpassable even for the canonical solution."""

    def test_helper_defined_first_is_not_the_entry_point(self):
        row = {
            "code": "def rev(num):\n    return num\ndef check(n):\n    return 2 * rev(n) == n + 1\n",
            "test_list": ["assert check(70) == False"],
        }
        self.assertEqual(_guess_entry_point(row), "check")

    def test_single_function(self):
        row = {
            "code": "def similar_elements(a, b):\n    return ()\n",
            "test_list": ["assert set(similar_elements((3,4),(4,5))) == set((4,))"],
        }
        self.assertEqual(_guess_entry_point(row), "similar_elements")

    def test_falls_back_to_last_def_when_tests_call_nothing_defined(self):
        row = {"code": "def a():\n    pass\ndef b():\n    pass\n", "test_list": ["assert True"]}
        self.assertEqual(_guess_entry_point(row), "b")

    def test_no_def_at_all(self):
        self.assertEqual(_guess_entry_point({"code": "x = 1", "test_list": []}), "solution")

    def test_every_bundled_mbpp_canonical_defines_its_entry_point(self):
        """The invariant the 3 broken rows violated: if the canonical solution
        does not define the entry point, nothing can ever pass the problem."""
        for name in ("mbpp", "mbpp_plus"):
            for p in LOADERS[name](None):
                self.assertTrue(
                    defines_entry_point(p.canonical_solution, p.entry_point),
                    f"{p.task_id}: canonical does not define {p.entry_point!r}",
                )


# --------------------------------------------------------------------------- #
# Runner: crash-safe streaming + generation params
# --------------------------------------------------------------------------- #
class _RecordingServer:
    """Captures the Requests the runner sends, and can fail on demand.

    When it receives a system_prompt (agentic), it replies with a multi-turn
    conversation whose code is in the FINAL assistant message, after a tool turn
    — the shape last_assistant_message must read past."""

    def __init__(self, fail_after: int | None = None):
        self.requests: list[Request] = []
        self.fail_after = fail_after

    def generate(self, request: Request) -> Response:
        if self.fail_after is not None and len(self.requests) >= self.fail_after:
            raise RuntimeError("server died mid-run")
        self.requests.append(request)
        answer = "```python\ndef add(a, b):\n    return a + b\n```"
        if request.system_prompt:
            conversation = [
                {"role": "assistant", "content": "",
                 "tool_calls": [{"function": {"name": "execute_python"}}]},
                {"role": "tool", "name": "execute_python", "content": "5\n"},
                {"role": "assistant", "content": "verified: " + answer},
            ]
        else:
            conversation = [{"role": "assistant", "content": answer}]
        return Response(conversation=conversation, performance={}, config_id="rec")


class TestRunnerStreaming(unittest.TestCase):
    def test_max_tokens_is_forwarded(self):
        server = _RecordingServer()
        evaluate(server, [_PROBLEM], n_samples=1, max_tokens=128)
        self.assertEqual(server.requests[0].generation_params["max_tokens"], 128)

    def test_max_tokens_defaults_to_512(self):
        server = _RecordingServer()
        evaluate(server, [_PROBLEM], n_samples=1)
        self.assertEqual(server.requests[0].generation_params["max_tokens"], 512)

    def test_rows_record_the_language(self):
        """Results are self-describing: plot_results.py splits Python from C++ on
        this rather than guessing from dataset names."""
        server = _RecordingServer()
        result = evaluate(server, [_PROBLEM], n_samples=1)
        self.assertEqual(result["rows"][0]["language"], "python")

    def test_cpp_rows_record_cpp(self):
        server = _RecordingServer()
        problem = Problem("T/c", "humaneval_cpp", "cpp", "int f() {", "f",
                          "}\nint main(){}\n", "")
        result = evaluate(server, [problem], n_samples=1)
        self.assertEqual(result["rows"][0]["language"], "cpp")

    def test_progress_is_line_based_and_reports_eta(self):
        """A Kaggle 'Save & Run All' log is captured text: a \\r bar renders as
        nothing, leaving an hours-long run indistinguishable from a wedged one.
        These lines must survive capture, and carry an ETA."""
        problems = [_PROBLEM] * 10
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            evaluate(_RecordingServer(), problems, n_samples=1,
                     progress=True, progress_every=5)
        lines = [l for l in buf.getvalue().splitlines() if l.startswith("[")]
        # first, 5, 10 -> and the last is always emitted
        self.assertEqual(len(lines), 3, buf.getvalue())
        self.assertIn("[    1/10]", lines[0])
        self.assertIn("[   10/10]", lines[-1])
        for line in lines:
            self.assertIn("eta", line)
            self.assertIn("unit", line)  # the dataset name

    def test_progress_is_silent_by_default(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            evaluate(_RecordingServer(), [_PROBLEM] * 3, n_samples=1)
        self.assertEqual(buf.getvalue(), "")

    def test_baseline_sends_no_system_prompt(self):
        server = _RecordingServer()
        evaluate(server, [_PROBLEM], n_samples=1, agentic=False)
        self.assertIsNone(server.requests[0].system_prompt)

    def test_agentic_sends_a_language_matched_system_prompt(self):
        server = _RecordingServer()
        cpp = Problem("T/c", "humaneval_cpp", "cpp", "int f() {", "f",
                      "}\nint main(){}\n", "")
        evaluate(server, [_PROBLEM, cpp], n_samples=1, agentic=True)
        py_sp, cpp_sp = server.requests[0].system_prompt, server.requests[1].system_prompt
        self.assertIn("execute_python", py_sp)
        self.assertNotIn("execute_cpp", py_sp)
        self.assertIn("execute_cpp", cpp_sp)
        self.assertNotIn("execute_python", cpp_sp)

    def test_agentic_extracts_code_from_the_final_turn(self):
        """The agent loop puts tool turns before the final answer; grading must
        read the last assistant message, not the first."""
        server = _RecordingServer()
        result = evaluate(server, [_PROBLEM], n_samples=1, agentic=True)
        self.assertTrue(result["rows"][0]["passed"], result["rows"][0]["detail"])
        self.assertEqual(result["metrics"]["pass@1"], 1.0)

    def test_client_forwards_system_prompt_only_when_set(self):
        """The server rejects a blank system_prompt, so the client must omit the
        field entirely for the baseline rather than send ''."""
        from accuracy_eval.client import LiveInferenceServer
        payloads = []

        class _FakeResp:
            def raise_for_status(self): pass
            def json(self):
                return {"conversation": [{"role": "assistant", "content": "x"}],
                        "performance": {}, "configuration": {}}

        def fake_post(url, json=None, timeout=None):
            payloads.append(json)
            return _FakeResp()

        client = LiveInferenceServer("http://x")
        with mock.patch("accuracy_eval.client.requests.post", fake_post):
            client.generate(Request(prompt="p"))
            client.generate(Request(prompt="p", system_prompt="sys"))
        self.assertNotIn("system_prompt", payloads[0])
        self.assertEqual(payloads[1]["system_prompt"], "sys")

    def test_rows_survive_a_crash_mid_run(self):
        """A full run is hours long on a preemptible Kaggle session. Rows are
        flushed as they are graded, so a crash at problem N leaves the first
        N-1 on disk as valid JSONL instead of losing everything."""
        import json
        import tempfile

        problems = [_PROBLEM, _PROBLEM, _PROBLEM]
        server = _RecordingServer(fail_after=2)
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "partial.jsonl")
            with self.assertRaises(RuntimeError):
                evaluate(server, problems, n_samples=1, out_path=out)
            with open(out, encoding="utf-8") as f:
                lines = [json.loads(line) for line in f if line.strip()]
        self.assertEqual(len(lines), 2)
        self.assertTrue(all(row["config_id"] == "rec" for row in lines))


# --------------------------------------------------------------------------- #
# C++ / MultiPL-E
# --------------------------------------------------------------------------- #
# A real MultiPL-E shape in miniature: the prompt OPENS the function body and
# the tests CLOSE it. That interlock is what _build_program has to respect.
_CPP_PROBLEM = Problem(
    task_id="HumanEval_23_strlen",
    dataset="humaneval_cpp",
    language="cpp",
    prompt=("#include<assert.h>\n#include<bits/stdc++.h>\n"
            "// Return length of given string\n"
            "long strlen_(std::string string) {\n"),
    entry_point="strlen_",
    test_code=("}\nint main() {\n    auto candidate = strlen_;\n"
               '    assert(candidate(("")) == (0));\n'
               '    assert(candidate(("abc")) == (3));\n}\n'),
    canonical_solution="",
)

_CPP_FULL_FUNCTION = 'long strlen_(std::string string) {\n    return string.length();\n}'
_CPP_BODY_ONLY = '    return string.length();\n'

_HAS_CPP = find_cpp_compiler() is not None


class TestCppProgramAssembly(unittest.TestCase):
    """No compiler needed: the assembly is pure string work, and it is where the
    interlocking braces go wrong."""

    def test_full_function_drops_the_tests_closing_brace(self):
        prog = _build_program(_CPP_FULL_FUNCTION, _CPP_PROBLEM)
        self.assertEqual(prog.count("int main()"), 1)
        self.assertEqual(prog.count("strlen_(std::string string) {"), 1)
        # Braces must balance; a stray `}` from the tests is the classic failure.
        self.assertEqual(prog.count("{"), prog.count("}"), f"unbalanced braces:\n{prog}")

    def test_body_only_uses_the_prompt_as_prefix(self):
        prog = _build_program(_CPP_BODY_ONLY, _CPP_PROBLEM)
        self.assertTrue(prog.startswith("#include<assert.h>"))
        self.assertIn("return string.length();", prog)
        self.assertEqual(prog.count("int main()"), 1)
        self.assertEqual(prog.count("{"), prog.count("}"), f"unbalanced braces:\n{prog}")

    def test_full_function_gets_the_includes(self):
        self.assertIn("bits/stdc++.h", _build_program(_CPP_FULL_FUNCTION, _CPP_PROBLEM))

    def test_python_assembly_unchanged(self):
        prog = _build_program("def add(a, b):\n    return a + b", _PROBLEM)
        self.assertEqual(prog, "def add(a, b):\n    return a + b\n\nassert add(2, 3) == 5\n\n")

    def test_every_bundled_cpp_problem_assembles_with_balanced_braces(self):
        for name in ("humaneval_cpp", "mbpp_cpp"):
            for p in LOADERS[name](None):
                prog = _build_program(f"int {p.entry_point}(int x) {{ return x; }}", p)
                self.assertEqual(prog.count("{"), prog.count("}"),
                                 f"{p.task_id}: unbalanced braces")
                self.assertEqual(prog.count("int main()"), 1, p.task_id)


class TestCppMainStripping(unittest.TestCase):
    """The harness owns main(); a model-supplied one is a redefinition.

    Agentic runs hit this constantly: to call execute_cpp the model must write a
    complete runnable program including main(), and it keeps that main() in its
    final answer. On a live agentic run this accounted for 117 of 145 C++
    compile failures, scoring correct functions as syntax_error.
    """

    _AGENTIC_ANSWER = ("long strlen_(std::string s) {\n    return s.length();\n}\n\n"
                       "int main() {\n    std::cout << strlen_(\"abc\");\n    return 0;\n}")

    def test_assembled_program_has_exactly_one_main(self):
        prog = _build_program(self._AGENTIC_ANSWER, _CPP_PROBLEM)
        self.assertEqual(prog.count("int main()"), 1)
        self.assertEqual(prog.count("{"), prog.count("}"))

    def test_entry_point_survives_stripping(self):
        prog = _build_program(self._AGENTIC_ANSWER, _CPP_PROBLEM)
        self.assertIn("long strlen_(std::string s)", prog)

    def test_helpers_around_main_survive(self):
        code = ("int helper(int x) { return x; }\n"
                "int main() { return 0; }\n"
                "long strlen_(std::string s) { return helper(s.length()); }")
        out = _strip_cpp_main(code)
        self.assertIn("int helper", out)
        self.assertIn("strlen_", out)
        self.assertNotIn("int main", out)

    def test_code_without_main_is_untouched(self):
        code = "long strlen_(std::string s) {\n    return s.length();\n}"
        self.assertEqual(_strip_cpp_main(code), code)

    def test_braces_inside_string_literals_do_not_confuse_matching(self):
        # MultiPL-E problems genuinely contain "{" in test data.
        code = ('int main() { std::string s = "}{"; return 0; }\n'
                "long strlen_(std::string s) { return 1; }")
        out = _strip_cpp_main(code)
        self.assertIn("strlen_", out)
        self.assertNotIn("int main", out)

    def test_truncated_main_does_not_swallow_everything(self):
        code = "long strlen_(std::string s) { return 1; }\nint main() { std::cout <<"
        out = _strip_cpp_main(code)
        self.assertIn("strlen_", out)

    def test_python_assembly_unaffected(self):
        prog = _build_program("def add(a, b):\n    return a + b", _PROBLEM)
        self.assertIn("def add(a, b)", prog)
        self.assertIn("assert add(2, 3) == 5", prog)


class TestCppLoader(unittest.TestCase):
    def test_entry_point_comes_from_the_harness(self):
        for name in ("humaneval_cpp", "mbpp_cpp"):
            probs = LOADERS[name](None)
            self.assertGreater(len(probs), 0)
            for p in probs:
                self.assertEqual(p.language, "cpp")
                self.assertEqual(p.dataset, name)
                self.assertTrue(p.entry_point)
                # The harness calls exactly the entry point we will grade on.
                self.assertIn(f"auto candidate = {p.entry_point};", p.test_code)

    def test_prompt_opens_a_body_and_tests_close_it(self):
        for p in LOADERS["humaneval_cpp"](None):
            self.assertTrue(p.prompt.rstrip().endswith("{"), p.task_id)
            self.assertTrue(p.test_code.lstrip().startswith("}"), p.task_id)

    def test_multipl_e_has_no_canonical_solution(self):
        """Documents why oracle mode is Python-only."""
        self.assertTrue(all(p.canonical_solution == "" for p in LOADERS["humaneval_cpp"](None)))


class TestCppPrompt(unittest.TestCase):
    def test_says_cpp_not_python(self):
        text = build_prompt(_CPP_PROBLEM)
        self.assertIn("C++", text)
        self.assertNotIn("Python", text)

    def test_uses_completion_shape_for_multipl_e(self):
        # The C++ prompt already carries the signature, so no tests are appended.
        text = build_prompt(_CPP_PROBLEM)
        self.assertIn("long strlen_(std::string string) {", text)
        self.assertNotIn("int main()", text)

    def test_python_prompt_still_says_python(self):
        self.assertIn("Python", build_prompt(_PROBLEM))


class TestCppNoCodeGate(unittest.TestCase):
    def test_prose_is_no_code(self):
        g = grade("Sure! Here is how you would approach it.", _CPP_PROBLEM)
        self.assertEqual(g.error_type, "no_code")

    def test_empty_is_no_code(self):
        self.assertEqual(grade("", _CPP_PROBLEM).error_type, "no_code")

    @unittest.skipUnless(_HAS_CPP, "no C++ compiler on PATH")
    def test_body_only_is_not_no_code(self):
        """A bare body is legal under MultiPL-E's contract; demanding a signature
        would mark correct answers no_code."""
        self.assertNotEqual(grade(_CPP_BODY_ONLY, _CPP_PROBLEM).error_type, "no_code")


@unittest.skipUnless(_HAS_CPP, "no C++ compiler on PATH (runs on Kaggle/Colab)")
class TestCppGrading(unittest.TestCase):
    def test_correct_full_function_passes(self):
        g = grade(_CPP_FULL_FUNCTION, _CPP_PROBLEM)
        self.assertTrue(g.passed, g.detail)
        self.assertEqual(g.error_type, "passed")

    def test_correct_body_only_passes(self):
        g = grade(_CPP_BODY_ONLY, _CPP_PROBLEM)
        self.assertTrue(g.passed, g.detail)

    def test_wrong_answer(self):
        g = grade('long strlen_(std::string s) {\n    return 42;\n}', _CPP_PROBLEM)
        self.assertFalse(g.passed)
        self.assertEqual(g.error_type, "wrong_answer")

    def test_compile_error_is_syntax_error(self):
        g = grade('long strlen_(std::string s) {\n    return s.nope(;\n}', _CPP_PROBLEM)
        self.assertFalse(g.passed)
        self.assertEqual(g.error_type, "syntax_error")

    def test_timeout(self):
        g = grade('long strlen_(std::string s) {\n    while(true){}\n    return 0;\n}',
                  _CPP_PROBLEM, timeout=2.0)
        self.assertEqual(g.error_type, "timeout")


class TestCppWithoutCompilerFailsLoudly(unittest.TestCase):
    def test_missing_compiler_raises_rather_than_scoring_zero(self):
        """Without a compiler every C++ sample would grade syntax_error and the
        run would report pass@1=0, indistinguishable from a bad model."""
        with mock.patch("accuracy_eval.sandbox.find_cpp_compiler", return_value=None):
            with self.assertRaises(RuntimeError):
                run_cpp("int main(){}")


if __name__ == "__main__":
    unittest.main()
