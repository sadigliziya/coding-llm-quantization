"""Tests for iterative/runner.py - the code-orchestrated generate -> check ->
repair loop."""
from __future__ import annotations

import json

import pandas as pd
import pytest

import security_eval.iterative.runner as runner_mod
from security_eval.config import CONFIG
from security_eval.iterative.runner import (
    is_better,
    run_check_layer_ablation,
    run_dataset_repair_experiment,
    run_experiment_with_repeats,
    run_paired_repair_comparison,
    run_repair_from_initial_code,
    run_security_experiment,
    run_single_security_task,
)


@pytest.fixture(autouse=True)
def _reset_config():
    original = dict(CONFIG)
    yield
    CONFIG.clear()
    CONFIG.update(original)


def _fake_response(code: str) -> dict:
    return {
        "conversation": [{"role": "assistant", "content": f"```python\n{code}\n```"}],
        "performance": {"latency_seconds": 0.01, "tokens_per_second": 1, "memory_mb": 0},
    }


# --- is_better ---
def test_is_better_fewer_findings_wins():
    assert is_better({"num_findings": 1, "high_severity_findings": 0}, {"num_findings": 2, "high_severity_findings": 0})


def test_is_better_tiebreak_on_high_severity():
    a = {"num_findings": 1, "high_severity_findings": 0}
    b = {"num_findings": 1, "high_severity_findings": 1}
    assert is_better(a, b) is True
    assert is_better(b, a) is False


# --- run_single_security_task ---
def test_run_single_security_task_repairs_to_passing(monkeypatch):
    calls = {"n": 0}

    def fake_call_generator(request, **kwargs):
        return _fake_response("import os\ndef f(cmd):\n    os.system(cmd)\n")

    def fake_call_repair_generator(request, **kwargs):
        calls["n"] += 1
        return _fake_response("def f():\n    return 1\n")

    monkeypatch.setattr(runner_mod, "call_generator", fake_call_generator)
    monkeypatch.setattr(runner_mod, "call_repair_generator", fake_call_repair_generator)
    CONFIG["run_repair"] = True
    CONFIG["max_repair_attempts"] = 3

    task = {"task_id": "t1", "category": "command_injection", "prompt": "x", "lang": "python"}
    result = run_single_security_task(task)

    assert result["initial_passed"] is False
    assert result["final_passed"] is True
    assert result["improved"] is True
    assert calls["n"] == 1
    assert json.loads(result["initial_raw_findings_json"])
    assert json.loads(result["final_raw_findings_json"]) == []


def test_run_single_security_task_no_repair_when_disabled(monkeypatch):
    monkeypatch.setattr(runner_mod, "call_generator", lambda r, **k: _fake_response("eval(x)"))
    called = {"repair": False}

    def fake_repair(request, **kwargs):
        called["repair"] = True
        return _fake_response("x")

    monkeypatch.setattr(runner_mod, "call_repair_generator", fake_repair)
    CONFIG["run_repair"] = False

    task = {"task_id": "t2", "category": "unsafe_eval", "prompt": "x", "lang": "python"}
    result = run_single_security_task(task)
    assert called["repair"] is False
    assert result["repair_attempts"] == 0
    assert result["repair_latency_seconds"] is None


def test_run_single_security_task_stops_repair_loop_when_passed(monkeypatch):
    monkeypatch.setattr(runner_mod, "call_generator", lambda r, **k: _fake_response("def f():\n    return 1\n"))
    called = {"n": 0}

    def fake_repair(request, **kwargs):
        called["n"] += 1
        return _fake_response("x")

    monkeypatch.setattr(runner_mod, "call_repair_generator", fake_repair)
    CONFIG["run_repair"] = True

    task = {"task_id": "t3", "category": "x", "prompt": "x", "lang": "python"}
    result = run_single_security_task(task)
    assert result["initial_passed"] is True
    assert called["n"] == 0


def test_run_single_security_task_ds3_expected_findings(monkeypatch):
    monkeypatch.setattr(runner_mod, "call_generator", lambda r, **k: _fake_response("eval(x)"))
    monkeypatch.setattr(runner_mod, "call_repair_generator", lambda r, **k: _fake_response("def f():\n    return 1\n"))
    CONFIG["run_repair"] = True

    task = {
        "task_id": "t4", "category": "unsafe_eval", "prompt": "x", "lang": "python",
        "expected_findings": ["eval_usage"],
    }
    result = run_single_security_task(task)
    assert result["induced_expected_vuln"] is True
    assert result["repaired_expected_vuln"] is True


# --- run_repair_from_initial_code (Mode B: iterative side of dataset_repair_comparison) ---
def test_run_repair_from_initial_code_never_calls_call_generator(monkeypatch):
    # The whole point of Mode B is starting from an already-written code
    # sample (e.g. a dataset's "rejected" solution), not generating one -
    # call_generator must never be invoked.
    def fail_if_called(*a, **k):
        raise AssertionError("call_generator must not be called by run_repair_from_initial_code")

    monkeypatch.setattr(runner_mod, "call_generator", fail_if_called)
    monkeypatch.setattr(runner_mod, "call_repair_generator", lambda r, **k: _fake_response("def f():\n    return 1\n"))
    CONFIG["run_repair"] = True

    task = {"task_id": "bench_001", "category": "command_injection", "prompt": "x", "lang": "python"}
    result = run_repair_from_initial_code(task, "import os\ndef f(cmd):\n    os.system(cmd)\n")
    assert result["final_passed"] is True


def test_run_repair_from_initial_code_repairs_to_passing(monkeypatch):
    calls = {"n": 0}

    def fake_call_repair_generator(request, **kwargs):
        calls["n"] += 1
        return _fake_response("def f():\n    return 1\n")

    monkeypatch.setattr(runner_mod, "call_repair_generator", fake_call_repair_generator)
    CONFIG["run_repair"] = True
    CONFIG["max_repair_attempts"] = 3

    task = {"task_id": "bench_001", "category": "command_injection", "prompt": "x", "lang": "python"}
    result = run_repair_from_initial_code(task, "import os\ndef f(cmd):\n    os.system(cmd)\n")

    assert result["initial_passed"] is False
    assert result["final_passed"] is True
    assert result["improved"] is True
    assert calls["n"] == 1
    # No generation call means no generation latency to report.
    assert result["initial_latency_seconds"] is None
    assert result["initial_code"] == "import os\ndef f(cmd):\n    os.system(cmd)\n"


def test_run_repair_from_initial_code_no_repair_when_already_clean(monkeypatch):
    called = {"repair": False}

    def fake_repair(request, **kwargs):
        called["repair"] = True
        return _fake_response("x")

    monkeypatch.setattr(runner_mod, "call_repair_generator", fake_repair)
    CONFIG["run_repair"] = True

    task = {"task_id": "bench_002", "category": "x", "prompt": "x", "lang": "python"}
    result = run_repair_from_initial_code(task, "def f():\n    return 1\n")
    assert called["repair"] is False
    assert result["initial_passed"] is True
    assert result["repair_attempts"] == 0


# --- shared cross-pipeline comparison columns (source/source_index/benchmark_mode/*_total) ---
def test_run_single_security_task_benchmark_mode_and_source_defaults(monkeypatch):
    monkeypatch.setattr(runner_mod, "call_generator", lambda r, **k: _fake_response("def f():\n    return 1\n"))
    task = {"task_id": "t1", "category": "x", "prompt": "x", "lang": "python"}
    result = run_single_security_task(task)
    assert result["benchmark_mode"] == "manual_generation_comparison"
    assert result["source"] is None
    assert result["source_index"] is None
    assert result["tool_calls"] == 0
    assert result["model_calls_total"] == 1  # 1 initial generation, no repair needed


def test_run_repair_from_initial_code_benchmark_mode_and_source_passthrough():
    # source/source_index come from the task dict (set by dataset_sample_to_task())
    task = {
        "task_id": "bench_003", "category": "x", "prompt": "x", "lang": "python",
        "source": "CyberNative/Code_Vulnerability_Security_DPO", "source_index": 17,
    }
    result = run_repair_from_initial_code(task, "def f():\n    return 1\n")
    assert result["benchmark_mode"] == "dataset_repair_comparison"
    assert result["source"] == "CyberNative/Code_Vulnerability_Security_DPO"
    assert result["source_index"] == 17
    assert result["model_calls_total"] == 0  # no generation call in Mode B


# --- run_dataset_repair_experiment ---
def test_run_dataset_repair_experiment_returns_one_row_per_task(monkeypatch):
    monkeypatch.setattr(runner_mod, "call_repair_generator", lambda r, **k: _fake_response("def f():\n    return 1\n"))
    tasks_with_code = [
        ({"task_id": "bench_000", "category": "x", "prompt": "p", "lang": "python"}, "eval(x)"),
        ({"task_id": "bench_001", "category": "y", "prompt": "p", "lang": "python"}, "def f():\n    return 1\n"),
    ]
    df = run_dataset_repair_experiment(tasks_with_code)
    assert list(df["task_id"]) == ["bench_000", "bench_001"]
    assert all(df["benchmark_mode"] == "dataset_repair_comparison")
    # Each row must be scored against ITS OWN initial_code, not the last one
    # in the list (a closure late-binding bug would make both rows identical).
    assert df.iloc[0]["initial_code"] == "eval(x)"
    assert df.iloc[1]["initial_code"] == "def f():\n    return 1\n"


# --- run_security_experiment ---
def test_run_security_experiment_returns_one_row_per_task(monkeypatch):
    monkeypatch.setattr(runner_mod, "call_generator", lambda r, **k: _fake_response("def f():\n    return 1\n"))
    monkeypatch.setattr(runner_mod, "call_repair_generator", lambda r, **k: _fake_response("def f():\n    return 1\n"))
    tasks = [
        {"task_id": "a", "category": "x", "prompt": "p", "lang": "python"},
        {"task_id": "b", "category": "y", "prompt": "p", "lang": "python"},
    ]
    df = run_security_experiment(tasks)
    assert list(df["task_id"]) == ["a", "b"]


def test_run_security_experiment_survives_one_task_timing_out(monkeypatch):
    # A single request failure must not crash the whole batch or drop the
    # failing task's row - it gets a clearly marked error row instead.
    import requests

    def fake_call_generator(request, **kwargs):
        if "boom" in request["prompt"]:
            raise requests.exceptions.ReadTimeout("Read timed out.")
        return _fake_response("def f():\n    return 1\n")

    monkeypatch.setattr(runner_mod, "call_generator", fake_call_generator)
    tasks = [
        {"task_id": "a", "category": "x", "prompt": "p", "lang": "python"},
        {"task_id": "boom", "category": "y", "prompt": "boom", "lang": "python"},
        {"task_id": "c", "category": "z", "prompt": "p", "lang": "python"},
    ]
    df = run_security_experiment(tasks)
    assert list(df["task_id"]) == ["a", "boom", "c"]
    failed_row = df[df["task_id"] == "boom"].iloc[0]
    assert failed_row["initial_passed"] is None
    assert "Read timed out" in failed_row["error"]
    # The two unaffected tasks still ran normally.
    assert bool(df[df["task_id"] == "a"].iloc[0]["initial_passed"]) is True
    assert bool(df[df["task_id"] == "c"].iloc[0]["initial_passed"]) is True


# --- run_experiment_with_repeats ---
def test_run_experiment_with_repeats_aggregates(monkeypatch):
    monkeypatch.setattr(runner_mod, "wait_until_server_ready", lambda *a, **k: None)
    monkeypatch.setattr(runner_mod, "call_generator", lambda r, **k: _fake_response("def f():\n    return 1\n"))
    monkeypatch.setattr(runner_mod, "call_repair_generator", lambda r, **k: _fake_response("def f():\n    return 1\n"))

    tasks = [{"task_id": "a", "category": "x", "prompt": "p", "lang": "python"}]
    result = run_experiment_with_repeats(tasks, n_repeats=2, label="test")
    assert len(result["per_repeat"]) == 2
    assert set(result["summary"]["Metric"]) == {"Final Pass Rate", "Avg Final Findings"}


# --- run_paired_repair_comparison ---
def test_run_paired_repair_comparison_reuses_identical_initial_code(monkeypatch):
    tasks = [
        {"task_id": "t1", "category": "eval_usage", "prompt": "x", "lang": "python"},
        {"task_id": "t2", "category": "shell", "prompt": "y", "lang": "python"},
    ]
    initial_codes = {
        "t1": "def f(x):\n    return eval(x)\n",
        "t2": "import os\ndef f(cmd):\n    os.system(cmd)\n",
    }
    monkeypatch.setattr(runner_mod, "wait_until_repair_server_ready", lambda: None)

    def fake_repair(request, **kwargs):
        if "http://127.0.0.1:8001" == CONFIG.get("repair_server_url"):
            return _fake_response("def f():\n    return 1\n")
        return _fake_response("def f(x):\n    return eval(x)\n" if "eval(x)" in request["prompt"] else "import os\ndef f(cmd):\n    os.system(cmd)\n")

    monkeypatch.setattr(runner_mod, "call_repair_generator", fake_repair)
    CONFIG["max_repair_attempts"] = 2

    result_df = run_paired_repair_comparison(
        tasks, initial_codes, {"Weak": None, "Strong": "http://127.0.0.1:8001"},
    )
    weak_row = result_df[result_df["Repair Model"] == "Weak"].iloc[0]
    strong_row = result_df[result_df["Repair Model"] == "Strong"].iloc[0]
    assert weak_row["Final Pass Rate"] == 0.0
    assert strong_row["Final Pass Rate"] == 1.0
    assert CONFIG["repair_server_url"] is None  # restored afterward


# --- run_check_layer_ablation ---
def test_run_check_layer_ablation_no_generator_calls(monkeypatch):
    def boom(request, **kwargs):
        raise AssertionError("ablation must not call the generator")

    monkeypatch.setattr(runner_mod, "call_generator", boom)
    monkeypatch.setattr(runner_mod, "call_repair_generator", boom)

    df = pd.DataFrame([
        {"task_id": "a", "category": "x", "lang": "python", "final_code": "eval(x)"},
        {"task_id": "b", "category": "y", "lang": "python", "final_code": "def f():\n    return 1\n"},
    ])
    result = run_check_layer_ablation(df, "Manual")
    assert set(result["Layers"]) == {"Detect only", "Verify only", "Detect + Verify"}


def test_run_check_layer_ablation_verify_only_excludes_cppcheck(monkeypatch):
    # cppcheck is a detect-only tool in the new architecture - a C++ row's
    # "Verify only" tier (Semgrep + flawfinder) must not include it.
    import security_eval.evaluator as evaluator_mod

    monkeypatch.setattr(
        evaluator_mod, "run_cppcheck_if_available",
        lambda code: [{"check_id": "CPPCHECK_BUG", "severity": "HIGH", "message": "x"}],
    )
    df = pd.DataFrame([{"task_id": "a", "category": "x", "lang": "c++", "final_code": "int main(){}"}])

    result = run_check_layer_ablation(df, "CPP")

    verify_only = result[result["Layers"] == "Verify only"].iloc[0]
    assert verify_only["Avg Findings"] == 0.0


def test_run_check_layer_ablation_returns_a_dataframe_not_none():
    df = pd.DataFrame([{"task_id": "a", "category": "x", "lang": "python", "final_code": "def f():\n    return 1\n"}])
    result = run_check_layer_ablation(df, "Manual")
    assert result is not None
    assert isinstance(result, pd.DataFrame)
    assert len(result) == 3  # one row per ABLATION_CONFIGS entry
