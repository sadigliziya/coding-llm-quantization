"""Tests for evaluator.py's detect_security()/verify_security() split."""
from __future__ import annotations

import pytest

import security_eval.evaluator as evaluator_mod
from security_eval.config import CONFIG
from security_eval.evaluator import (
    build_result_from_findings,
    detect_security,
    report_evaluator_availability,
    verify_security,
)

_ALL_FLAGS = ("use_custom_checks", "use_bandit", "use_cppcheck", "use_semgrep", "use_dlint", "use_flawfinder")


@pytest.fixture(autouse=True)
def _reset_config_flags():
    original = {k: CONFIG[k] for k in _ALL_FLAGS}
    yield
    CONFIG.update(original)


@pytest.fixture(autouse=True)
def _no_external_tools(monkeypatch):
    """Default: every external tool contributes nothing, unless a test
    overrides it - keeps these tests from depending on what happens to be
    installed on the machine they run on."""
    monkeypatch.setattr(evaluator_mod, "run_bandit_if_available", lambda code: [])
    monkeypatch.setattr(evaluator_mod, "run_semgrep_if_available", lambda code, lang="python": [])
    monkeypatch.setattr(evaluator_mod, "run_cppcheck_if_available", lambda code: [])
    monkeypatch.setattr(evaluator_mod, "run_dlint_if_available", lambda code: [])
    monkeypatch.setattr(evaluator_mod, "run_flawfinder_if_available", lambda code: [])


# --- detect_security(): Bandit/cppcheck + Custom Checks ---
def test_detect_security_high_finding_fails():
    result = detect_security("eval(x)", {"lang": "python"})
    assert result["passed"] is False
    assert result["num_findings"] >= 1


def test_detect_security_clean_code_passes():
    result = detect_security("def f():\n    return 1\n", {"lang": "python"})
    assert result["passed"] is True
    assert result["num_findings"] == 0
    assert result["score"] == 1.0


def test_detect_security_low_only_still_passes(monkeypatch):
    # A LOW-only finding must not block "passed", but must reduce the score.
    monkeypatch.setattr(
        evaluator_mod, "run_bandit_if_available",
        lambda code: [{"check_id": "BANDIT_B404", "severity": "LOW", "message": "subprocess import"}],
    )
    result = detect_security("import subprocess\n", {"lang": "python"})
    assert result["passed"] is True
    assert result["num_findings"] == 1
    assert result["score"] < 1.0


def test_detect_security_respects_disabled_bandit(monkeypatch):
    CONFIG["use_bandit"] = False

    def boom(code):
        raise AssertionError("bandit should not be called when disabled")

    monkeypatch.setattr(evaluator_mod, "run_bandit_if_available", boom)
    detect_security("eval(x)", {"lang": "python"})  # must not raise


def test_detect_security_skips_bandit_for_cpp(monkeypatch):
    def boom(code):
        raise AssertionError("bandit should never run for c++")

    monkeypatch.setattr(evaluator_mod, "run_bandit_if_available", boom)
    detect_security("strcpy(d, s);", {"lang": "c++"})  # must not raise


def test_detect_security_skips_cppcheck_for_python(monkeypatch):
    def boom(code):
        raise AssertionError("cppcheck should never run for python")

    monkeypatch.setattr(evaluator_mod, "run_cppcheck_if_available", boom)
    detect_security("eval(x)", {"lang": "python"})  # must not raise


def test_detect_security_uses_cppcheck_for_cpp(monkeypatch):
    monkeypatch.setattr(
        evaluator_mod, "run_cppcheck_if_available",
        lambda code: [{"check_id": "CPPCHECK_nullPointer", "severity": "HIGH", "message": "null deref"}],
    )
    result = detect_security("int* p = 0; *p;", {"lang": "c++"})
    assert result["passed"] is False
    assert result["num_findings"] >= 1


def test_detect_security_respects_disabled_cppcheck(monkeypatch):
    CONFIG["use_cppcheck"] = False

    def boom(code):
        raise AssertionError("cppcheck should not be called when disabled")

    monkeypatch.setattr(evaluator_mod, "run_cppcheck_if_available", boom)
    detect_security("strcpy(d, s);", {"lang": "c++"})  # must not raise


def test_detect_security_dedups_across_layers(monkeypatch):
    monkeypatch.setattr(
        evaluator_mod, "run_bandit_if_available",
        lambda code: [{"check_id": "BANDIT_B307", "severity": "HIGH", "message": "eval detected"}],
    )
    result = detect_security("eval(x)", {"lang": "python"})
    # CUSTOM_EVAL + BANDIT_B307 both map to eval_usage -> exactly one finding.
    assert result["num_findings"] == 1


def test_detect_security_never_calls_semgrep_or_verify_tools(monkeypatch):
    # Custom Checks are detect-only by design - Semgrep/dlint/flawfinder
    # must never be part of detect_security(), or a fix could pass just by
    # evading the exact detect-phase pattern that flagged it.
    def boom(*a, **k):
        raise AssertionError("verify-phase tool must not run in detect_security()")

    monkeypatch.setattr(evaluator_mod, "run_semgrep_if_available", boom)
    monkeypatch.setattr(evaluator_mod, "run_dlint_if_available", boom)
    monkeypatch.setattr(evaluator_mod, "run_flawfinder_if_available", boom)
    detect_security("eval(x)", {"lang": "python"})  # must not raise


# --- verify_security(): Semgrep + dlint/flawfinder, NOT Custom Checks ---
def test_verify_security_high_finding_fails(monkeypatch):
    monkeypatch.setattr(
        evaluator_mod, "run_semgrep_if_available",
        lambda code, lang="python": [{"check_id": "SEMGREP_EVAL", "severity": "HIGH", "message": "eval"}],
    )
    result = verify_security("eval(x)", {"lang": "python"})
    assert result["passed"] is False


def test_verify_security_clean_code_passes():
    result = verify_security("def f():\n    return 1\n", {"lang": "python"})
    assert result["passed"] is True
    assert result["num_findings"] == 0


def test_verify_security_never_runs_custom_checks(monkeypatch):
    # Custom Checks must never contribute to verify_security() - a fix that
    # only evades the exact regex/AST pattern check_security used must not
    # come back "clean" from the same detection path.
    result = verify_security("eval(x)", {"lang": "python"})
    assert result["passed"] is True
    assert result["num_findings"] == 0


def test_verify_security_never_calls_detect_only_tools(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("detect-phase tool must not run in verify_security()")

    monkeypatch.setattr(evaluator_mod, "run_bandit_if_available", boom)
    monkeypatch.setattr(evaluator_mod, "run_cppcheck_if_available", boom)
    verify_security("eval(x)", {"lang": "python"})  # must not raise


def test_verify_security_uses_dlint_for_python(monkeypatch):
    monkeypatch.setattr(
        evaluator_mod, "run_dlint_if_available",
        lambda code: [{"check_id": "DLINT_DUO104", "severity": "HIGH", "message": "eval"}],
    )
    result = verify_security("eval(x)", {"lang": "python"})
    assert result["passed"] is False


def test_verify_security_skips_dlint_for_cpp(monkeypatch):
    def boom(code):
        raise AssertionError("dlint should never run for c++")

    monkeypatch.setattr(evaluator_mod, "run_dlint_if_available", boom)
    verify_security("strcpy(d, s);", {"lang": "c++"})  # must not raise


def test_verify_security_uses_flawfinder_for_cpp(monkeypatch):
    monkeypatch.setattr(
        evaluator_mod, "run_flawfinder_if_available",
        lambda code: [{"check_id": "FLAWFINDER_FF1001", "severity": "HIGH", "message": "strcpy"}],
    )
    result = verify_security("strcpy(d, s);", {"lang": "c++"})
    assert result["passed"] is False


def test_verify_security_skips_flawfinder_for_python(monkeypatch):
    def boom(code):
        raise AssertionError("flawfinder should never run for python")

    monkeypatch.setattr(evaluator_mod, "run_flawfinder_if_available", boom)
    verify_security("eval(x)", {"lang": "python"})  # must not raise


def test_verify_security_respects_disabled_dlint(monkeypatch):
    CONFIG["use_dlint"] = False

    def boom(code):
        raise AssertionError("dlint should not be called when disabled")

    monkeypatch.setattr(evaluator_mod, "run_dlint_if_available", boom)
    verify_security("eval(x)", {"lang": "python"})  # must not raise


def test_verify_security_respects_disabled_flawfinder(monkeypatch):
    CONFIG["use_flawfinder"] = False

    def boom(code):
        raise AssertionError("flawfinder should not be called when disabled")

    monkeypatch.setattr(evaluator_mod, "run_flawfinder_if_available", boom)
    verify_security("strcpy(d, s);", {"lang": "c++"})  # must not raise


# --- build_result_from_findings() ---
def test_build_result_from_findings_empty_is_clean():
    result = build_result_from_findings([])
    assert result["passed"] is True
    assert result["score"] == 1.0


def test_build_result_from_findings_dedups():
    findings = [
        {"check_id": "CUSTOM_EVAL", "severity": "HIGH", "message": "a"},
        {"check_id": "BANDIT_B307", "severity": "HIGH", "message": "b"},
    ]
    result = build_result_from_findings(findings)
    # Both map to eval_usage -> exactly one deduplicated finding.
    assert result["num_findings"] == 1


def test_report_evaluator_availability_runs_without_error(capsys):
    report_evaluator_availability()
    out = capsys.readouterr().out
    assert "Custom=on" in out
    assert "Detect layers" in out
    assert "Verify layers" in out
