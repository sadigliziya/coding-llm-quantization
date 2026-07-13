"""Tests for evaluator.py."""
from __future__ import annotations

import pytest

import security_eval.evaluator as evaluator_mod
from security_eval.config import CONFIG
from security_eval.evaluator import evaluate_security, report_evaluator_availability


@pytest.fixture(autouse=True)
def _reset_config_flags():
    original = {k: CONFIG[k] for k in ("use_custom_checks", "use_bandit", "use_semgrep", "use_cppcheck")}
    yield
    CONFIG.update(original)


@pytest.fixture(autouse=True)
def _no_external_tools(monkeypatch):
    """Default: Bandit/Semgrep/cppcheck contribute nothing, unless a test
    overrides them - keeps these tests from depending on what happens to be
    installed on the machine they run on."""
    monkeypatch.setattr(evaluator_mod, "run_bandit_if_available", lambda code: [])
    monkeypatch.setattr(evaluator_mod, "run_semgrep_if_available", lambda code, lang="python": [])
    monkeypatch.setattr(evaluator_mod, "run_cppcheck_if_available", lambda code: [])


def test_evaluate_security_high_finding_fails():
    result = evaluate_security("eval(x)", {"lang": "python"})
    assert result["passed"] is False
    assert result["num_findings"] >= 1


def test_evaluate_security_clean_code_passes():
    result = evaluate_security("def f():\n    return 1\n", {"lang": "python"})
    assert result["passed"] is True
    assert result["num_findings"] == 0
    assert result["score"] == 1.0


def test_evaluate_security_sc1_low_only_still_passes(monkeypatch):
    # A LOW-only finding must not block "passed", but must reduce the score.
    monkeypatch.setattr(
        evaluator_mod, "run_bandit_if_available",
        lambda code: [{"check_id": "BANDIT_B404", "severity": "LOW", "message": "subprocess import"}],
    )
    result = evaluate_security("import subprocess\n", {"lang": "python"})
    assert result["passed"] is True
    assert result["num_findings"] == 1
    assert result["score"] < 1.0


def test_evaluate_security_respects_disabled_layers(monkeypatch):
    CONFIG["use_bandit"] = False

    def boom(code):
        raise AssertionError("bandit should not be called when disabled")

    monkeypatch.setattr(evaluator_mod, "run_bandit_if_available", boom)
    evaluate_security("eval(x)", {"lang": "python"})  # must not raise


def test_evaluate_security_skips_bandit_for_cpp(monkeypatch):
    def boom(code):
        raise AssertionError("bandit should never run for c++")

    monkeypatch.setattr(evaluator_mod, "run_bandit_if_available", boom)
    evaluate_security("strcpy(d, s);", {"lang": "c++"})  # must not raise


def test_evaluate_security_skips_cppcheck_for_python(monkeypatch):
    def boom(code):
        raise AssertionError("cppcheck should never run for python")

    monkeypatch.setattr(evaluator_mod, "run_cppcheck_if_available", boom)
    evaluate_security("eval(x)", {"lang": "python"})  # must not raise


def test_evaluate_security_uses_cppcheck_for_cpp(monkeypatch):
    monkeypatch.setattr(
        evaluator_mod, "run_cppcheck_if_available",
        lambda code: [{"check_id": "CPPCHECK_nullPointer", "severity": "HIGH", "message": "null deref"}],
    )
    result = evaluate_security("int* p = 0; *p;", {"lang": "c++"})
    assert result["passed"] is False
    assert result["num_findings"] >= 1


def test_evaluate_security_respects_disabled_cppcheck(monkeypatch):
    CONFIG["use_cppcheck"] = False

    def boom(code):
        raise AssertionError("cppcheck should not be called when disabled")

    monkeypatch.setattr(evaluator_mod, "run_cppcheck_if_available", boom)
    evaluate_security("strcpy(d, s);", {"lang": "c++"})  # must not raise


def test_evaluate_security_dedups_across_layers(monkeypatch):
    monkeypatch.setattr(
        evaluator_mod, "run_bandit_if_available",
        lambda code: [{"check_id": "BANDIT_B307", "severity": "HIGH", "message": "eval detected"}],
    )
    result = evaluate_security("eval(x)", {"lang": "python"})
    # CUSTOM_EVAL + BANDIT_B307 both map to eval_usage -> exactly one finding.
    assert result["num_findings"] == 1


def test_report_evaluator_availability_runs_without_error(capsys):
    report_evaluator_availability()
    out = capsys.readouterr().out
    assert "Custom=on" in out
