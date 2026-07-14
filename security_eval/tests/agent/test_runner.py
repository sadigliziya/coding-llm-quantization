"""Tests for agent/runner.py - the ReAct-style tool-calling counterpart to
iterative/runner.py's generate -> check -> repair loop, part of the Security
evaluation axis's agent-driven tool use (security/README.md)."""
from __future__ import annotations

import json

import pytest

import security_eval.agent.runner as runner_mod
from security_eval.agent.runner import run_tool_calling_experiment
from security_eval.config import CONFIG


@pytest.fixture(autouse=True)
def _reset_config():
    original = dict(CONFIG)
    yield
    CONFIG.clear()
    CONFIG.update(original)


def _fake_agent_response(code: str, model_calls=2, tool_calls=1) -> dict:
    # Shape matches security_eval.client.call_generator()'s output - model_calls/
    # tool_calls sit inside "performance".
    return {
        "conversation": [{"role": "assistant", "content": f"```python\n{code}\n```"}],
        "performance": {
            "latency_seconds": 0.02, "tokens_per_second": 3, "memory_mb": 0,
            "model_calls": model_calls, "tool_calls": tool_calls,
        },
    }


def test_run_tool_calling_experiment_sends_task_prompt_unmodified(monkeypatch):
    # Each task's prompt must already be a complete, self-contained
    # instruction - run_tool_calling_experiment() must not append anything.
    seen = {}

    def fake_call_generator(request, **kwargs):
        seen["prompt"] = request["prompt"]
        return _fake_agent_response("def f():\n    return 1\n")

    monkeypatch.setattr(runner_mod, "call_generator", fake_call_generator)

    task = {"task_id": "t1", "category": "unsafe_eval", "prompt": "Call check_security on this.", "lang": "python"}
    run_tool_calling_experiment([task])
    assert seen["prompt"] == task["prompt"]


def test_run_tool_calling_experiment_single_call_per_task(monkeypatch):
    calls = {"n": 0}

    def fake_call_generator(request, **kwargs):
        calls["n"] += 1
        return _fake_agent_response("def f():\n    return 1\n")

    monkeypatch.setattr(runner_mod, "call_generator", fake_call_generator)

    tasks = [
        {"task_id": "t1", "category": "unsafe_eval", "prompt": "x", "lang": "python"},
        {"task_id": "t2", "category": "command_injection", "prompt": "y", "lang": "python"},
    ]
    df = run_tool_calling_experiment(tasks)
    # One /generate call per task - no separate repair loop.
    assert calls["n"] == 2
    assert list(df["task_id"]) == ["t1", "t2"]
    assert all(df["final_passed"])


def test_run_tool_calling_experiment_survives_one_task_timing_out(monkeypatch):
    # Mocks call_generator directly, so this only covers run_task_guarded's
    # generic RequestException handling - the real client.py ConnectionError
    # -> ServerUnreachableError conversion is covered end-to-end in
    # test_runner_utils.py instead.
    import requests

    def fake_call_generator(request, **kwargs):
        if "boom" in request["prompt"]:
            raise requests.exceptions.ConnectionError("connection refused")
        return _fake_agent_response("def f():\n    return 1\n")

    monkeypatch.setattr(runner_mod, "call_generator", fake_call_generator)
    tasks = [
        {"task_id": "t1", "category": "unsafe_eval", "prompt": "x", "lang": "python"},
        {"task_id": "boom", "category": "command_injection", "prompt": "boom", "lang": "python"},
    ]
    df = run_tool_calling_experiment(tasks)
    assert list(df["task_id"]) == ["t1", "boom"]
    failed_row = df[df["task_id"] == "boom"].iloc[0]
    assert failed_row["final_passed"] is None
    assert "connection refused" in failed_row["error"]
    assert bool(df[df["task_id"] == "t1"].iloc[0]["final_passed"]) is True


def test_run_tool_calling_experiment_captures_agent_loop_metrics(monkeypatch):
    monkeypatch.setattr(runner_mod, "call_generator", lambda r, **k: _fake_agent_response("eval(x)", model_calls=3, tool_calls=2))

    task = {"task_id": "t1", "category": "unsafe_eval", "prompt": "x", "lang": "python"}
    df = run_tool_calling_experiment([task])
    row = df.iloc[0]
    assert row["model_calls"] == 3
    assert row["tool_calls"] == 2
    assert bool(row["final_passed"]) is False
    assert row["num_findings"] >= 1
    assert json.loads(row["raw_findings_json"])


def _fake_response_with_tool_turn(checked_code: str, tool_content: str, final_code: str) -> dict:
    return {
        "conversation": [
            {"role": "user", "content": "x"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"type": "function", "function": {"name": "check_security", "arguments": {"code": checked_code}}}
            ]},
            {"role": "tool", "name": "check_security", "content": tool_content},
            {"role": "assistant", "content": f"```python\n{final_code}\n```"},
        ],
        "performance": {"latency_seconds": 0.02, "model_calls": 2, "tool_calls": 1},
    }


def test_run_tool_calling_experiment_agrees_when_tool_checked_the_final_code(monkeypatch):
    # Tool checked exactly the code that ended up final ("eval(x)"
    # unchanged), said "clean" (wrongly) - evaluator disagrees on that SAME
    # code, so agree=False and checked_final_code=True.
    monkeypatch.setattr(
        runner_mod, "call_generator",
        lambda r, **k: _fake_response_with_tool_turn("eval(x)", "No security issues found.", "eval(x)"),
    )
    task = {"task_id": "t1", "category": "unsafe_eval", "prompt": "x", "lang": "python"}
    row = run_tool_calling_experiment([task]).iloc[0]
    assert bool(row["tool_reported_clean"]) is True
    assert bool(row["final_passed"]) is False
    assert bool(row["tool_evaluator_agree"]) is False
    assert bool(row["tool_checked_final_code"]) is True


def test_run_tool_calling_experiment_agreement_when_both_clean_on_same_code(monkeypatch):
    safe_code = "def f():\n    return 1\n"
    monkeypatch.setattr(
        runner_mod, "call_generator",
        lambda r, **k: _fake_response_with_tool_turn(safe_code, "No security issues found.", safe_code),
    )
    task = {"task_id": "t1", "category": "unsafe_eval", "prompt": "x", "lang": "python"}
    row = run_tool_calling_experiment([task]).iloc[0]
    assert bool(row["tool_reported_clean"]) is True
    assert bool(row["final_passed"]) is True
    assert bool(row["tool_evaluator_agree"]) is True
    assert bool(row["tool_checked_final_code"]) is True


def test_run_tool_calling_experiment_agree_uses_checked_code_not_final_code(monkeypatch):
    # The model checked "eval(x)" (tool correctly found issues), then fixed
    # it WITHOUT re-checking. agree must be computed against "eval(x)" (what
    # was checked), not against the fixed final code - and
    # checked_final_code must say they differ.
    monkeypatch.setattr(
        runner_mod, "call_generator",
        lambda r, **k: _fake_response_with_tool_turn(
            "eval(x)",
            "Security issues found:\n- [HIGH] CUSTOM_EVAL: eval() can execute arbitrary code from user input.",
            "def f():\n    return 1\n",
        ),
    )
    task = {"task_id": "t1", "category": "unsafe_eval", "prompt": "x", "lang": "python"}
    row = run_tool_calling_experiment([task]).iloc[0]
    assert bool(row["tool_reported_clean"]) is False
    assert bool(row["final_passed"]) is True  # the FINAL code is actually safe
    assert bool(row["tool_evaluator_agree"]) is True  # both agree "eval(x)" (checked code) was unsafe
    assert bool(row["tool_checked_final_code"]) is False


def test_run_tool_calling_experiment_tool_metrics_none_when_never_called(monkeypatch):
    monkeypatch.setattr(runner_mod, "call_generator", lambda r, **k: _fake_agent_response("def f():\n    return 1\n"))
    task = {"task_id": "t1", "category": "unsafe_eval", "prompt": "x", "lang": "python"}
    row = run_tool_calling_experiment([task]).iloc[0]
    assert row["tool_reported_clean"] is None
    assert row["tool_evaluator_agree"] is None
    assert row["tool_checked_final_code"] is None
    assert row["last_verification_tool"] is None


# --- tool_evaluator_agree/tool_checked_final_code must follow whichever of
# check_security/verify_security_fix was called LAST, not hardcode
# check_security. ---
def _fake_response_two_tool_turns(check_security_code: str, check_security_output: str,
                                   verify_code: str, verify_output: str, final_code: str) -> dict:
    return {
        "conversation": [
            {"role": "user", "content": "x"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"type": "function", "function": {"name": "check_security", "arguments": {"code": check_security_code}}}
            ]},
            {"role": "tool", "name": "check_security", "content": check_security_output},
            {"role": "assistant", "content": "", "tool_calls": [
                {"type": "function", "function": {"name": "verify_security_fix", "arguments": {"code": verify_code}}}
            ]},
            {"role": "tool", "name": "verify_security_fix", "content": verify_output},
            {"role": "assistant", "content": f"```python\n{final_code}\n```"},
        ],
        "performance": {"latency_seconds": 0.02, "model_calls": 3, "tool_calls": 2},
    }


def test_run_tool_calling_experiment_follows_verify_security_fix_when_called_last(monkeypatch):
    fixed_code = "def f():\n    return 1\n"
    monkeypatch.setattr(
        runner_mod, "call_generator",
        lambda r, **k: _fake_response_two_tool_turns(
            "eval(x)", "Security issues found:\n- [HIGH] CUSTOM_EVAL: ...",
            fixed_code, "Independent verification (Bandit + Semgrep): no blocking issues found.",
            fixed_code,
        ),
    )
    task = {"task_id": "t1", "category": "unsafe_eval", "prompt": "x", "lang": "python"}
    row = run_tool_calling_experiment([task]).iloc[0]
    # Must compare against "fixed_code" (what verify_security_fix actually
    # checked), not against the stale check_security input.
    assert row["last_verification_tool"] == "verify_security_fix"
    assert bool(row["tool_reported_clean"]) is True
    assert bool(row["tool_checked_final_code"]) is True
    assert bool(row["tool_evaluator_agree"]) is True


def test_run_tool_calling_experiment_verify_security_fix_unavailable_is_not_clean(monkeypatch):
    # verify_security_fix's "unavailable" notice (neither Bandit nor Semgrep
    # installed) must not be mistaken for "no issues found".
    code = "eval(x)"
    monkeypatch.setattr(
        runner_mod, "call_generator",
        lambda r, **k: _fake_response_two_tool_turns(
            code, "Security issues found:\n- [HIGH] CUSTOM_EVAL: ...",
            code, "Independent verification unavailable: none of Bandit/Semgrep is installed on this server.",
            code,
        ),
    )
    task = {"task_id": "t1", "category": "unsafe_eval", "prompt": "x", "lang": "python"}
    row = run_tool_calling_experiment([task]).iloc[0]
    assert row["last_verification_tool"] == "verify_security_fix"
    assert bool(row["tool_reported_clean"]) is False


def test_run_tool_calling_experiment_metrics_none_without_agent_loop(monkeypatch):
    # A server with no --tools started still works - just no model_calls/tool_calls.
    def fake_call_generator(request, **kwargs):
        return {
            "conversation": [{"role": "assistant", "content": "```python\ndef f():\n    return 1\n```"}],
            "performance": {"latency_seconds": 0.01, "tokens_per_second": 1, "memory_mb": 0},
        }

    monkeypatch.setattr(runner_mod, "call_generator", fake_call_generator)
    df = run_tool_calling_experiment([{"task_id": "t1", "category": "x", "prompt": "x", "lang": "python"}])
    assert df.iloc[0]["model_calls"] is None
    assert df.iloc[0]["tool_calls"] is None
    assert CONFIG["use_bandit"] is True  # restored afterward
