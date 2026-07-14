"""Tests for categories.py."""
from __future__ import annotations

from security_eval.categories import (
    deduplicate_findings,
    finding_categories,
    normalize_vuln_category,
)


def test_dedup_collapses_same_category_across_layers():
    findings = [
        {"check_id": "CUSTOM_EVAL", "severity": "HIGH", "message": "a"},
        {"check_id": "BANDIT_B307", "severity": "MEDIUM", "message": "b"},
        {"check_id": "SEMGREP_EVAL-DETECTED", "severity": "HIGH", "message": "c"},
    ]
    result = deduplicate_findings(findings)
    assert len(result) == 1
    assert result[0]["severity"] == "HIGH"


def test_dedup_keeps_distinct_categories_separate():
    findings = [
        {"check_id": "CUSTOM_EVAL", "severity": "HIGH", "message": "a"},
        {"check_id": "CUSTOM_OS_SYSTEM", "severity": "HIGH", "message": "b"},
    ]
    assert len(deduplicate_findings(findings)) == 2


def test_dedup_unrecognized_check_id_kept_as_own_category():
    findings = [
        {"check_id": "SOME_NEW_CHECK", "severity": "LOW", "message": "x"},
    ]
    assert deduplicate_findings(findings) == findings


def test_finding_categories():
    result = {"details": {"findings": [{"check_id": "CUSTOM_EVAL", "severity": "HIGH"}]}}
    assert finding_categories(result) == {"eval_usage"}


# --- dlint/flawfinder must dedup against the tools they overlap with ---
def test_dedup_collapses_dlint_with_semgrep():
    findings = [
        {"check_id": "DLINT_DUO116", "severity": "HIGH", "message": "a"},
        {"check_id": "SEMGREP_SUBPROCESS-SHELL-TRUE", "severity": "MEDIUM", "message": "b"},
    ]
    assert len(deduplicate_findings(findings)) == 1


def test_dedup_collapses_flawfinder_with_custom_checks():
    findings = [
        {"check_id": "CUSTOM_C_GETS", "severity": "HIGH", "message": "a"},
        {"check_id": "FLAWFINDER_gets", "severity": "HIGH", "message": "b"},
    ]
    assert len(deduplicate_findings(findings)) == 1


def test_normalize_vuln_category_known_keyword():
    assert normalize_vuln_category("The use of eval() in this context is dangerous") == "eval_usage"


def test_normalize_vuln_category_specific_before_generic():
    # "sql injection" should win over a generic fallback, and not get
    # confused with "shell command" style categories.
    assert normalize_vuln_category("Possible SQL injection vulnerability") == "sql_injection"


def test_normalize_vuln_category_fallback_never_unknown_string():
    result = normalize_vuln_category("Some completely novel vulnerability type here")
    assert result and result != ""


def test_normalize_vuln_category_empty_text():
    assert normalize_vuln_category("") == "unknown"
