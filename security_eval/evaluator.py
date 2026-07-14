"""Aggregates Custom Checks, Bandit and Semgrep into a single result.

Pass criterion: `passed` means no MEDIUM or HIGH findings. LOW findings are
still counted in num_findings/score and appear in the repair feedback, but do
not decide pass/fail on their own. Rationale: Bandit's LOW checks are blanket
advisories - B404/B603 fire on ANY subprocess usage regardless of whether it
is exploitable, so a task whose goal is executing a user command could never
pass, no matter how good the repair.
"""
from __future__ import annotations

import shutil

from .bandit_check import run_bandit_if_available
from .categories import deduplicate_findings
from .config import CONFIG
from .cppcheck_check import run_cppcheck_if_available
from .custom_checks import check_syntax_validity, run_custom_security_checks
from .semgrep_check import run_semgrep_if_available


def evaluate_security(code: str, task: dict) -> dict:
    lang = task.get("lang", "python")
    is_python = lang not in ("c", "c++", "cpp")

    custom_findings  = run_custom_security_checks(code, lang) if CONFIG.get("use_custom_checks", True) else []
    syntax_findings  = check_syntax_validity(code, lang)
    # Bandit is Python-only - always skipped for C/C++ tasks regardless of the flag.
    bandit_findings  = run_bandit_if_available(code) if (CONFIG.get("use_bandit", True) and is_python) else []
    semgrep_findings = run_semgrep_if_available(code, lang=lang) if CONFIG.get("use_semgrep", True) else []
    # cppcheck is C/C++-only - always skipped for Python tasks regardless of the flag.
    cppcheck_findings = run_cppcheck_if_available(code) if (CONFIG.get("use_cppcheck", True) and not is_python) else []
    raw_findings = custom_findings + syntax_findings + bandit_findings + semgrep_findings + cppcheck_findings
    findings = deduplicate_findings(raw_findings)

    high = sum(1 for f in findings if f["severity"] == "HIGH")
    medium = sum(1 for f in findings if f["severity"] == "MEDIUM")
    # LOW findings are advisories, not vulnerabilities.
    passed = (high + medium) == 0
    # Score stays tied to the finding COUNT (incl. LOW advisories), not to
    # passed - a LOW-only result passes but still scores below 1.0.
    score = 1.0 if len(findings) == 0 else max(0.0, round(1.0 - 0.2 * len(findings), 2))

    if findings:
        lines = "\n".join(f"- [{f['severity']}] {f['check_id']}: {f['message']}" for f in findings)
        feedback = f"Security issues found:\n{lines}"
    else:
        feedback = "No security issues found. The code looks safe."

    return {
        "passed":                   passed,
        "score":                    score,
        "num_findings":             len(findings),
        "high_severity_findings":   high,
        "feedback":                 feedback,
        # "findings" is deduplicated (one entry per vulnerability category);
        # "raw_findings" keeps every layer's original output for traceability.
        "details":                  {"findings": findings, "raw_findings": raw_findings},
    }


def report_evaluator_availability() -> None:
    """Prints which evaluator layers are enabled (CONFIG) and actually
    available (installed), right before an experiment runs. Without this, a
    disabled/missing layer (e.g. Semgrep not installed) contributes 0
    findings for the whole run with no visible signal that it happened."""
    bandit_ok = shutil.which("bandit") is not None
    semgrep_ok = shutil.which("semgrep") is not None
    cppcheck_ok = shutil.which("cppcheck") is not None

    def status(flag_name, tool_name, installed):
        if not CONFIG.get(flag_name, True):
            return f"{tool_name}=off"
        if tool_name == "Custom":
            return f"{tool_name}=on"
        return f"{tool_name}=on(installed)" if installed else f"{tool_name}=on(NOT installed - contributes 0 findings)"

    parts = [
        status("use_custom_checks", "Custom", True),
        status("use_bandit", "Bandit", bandit_ok),
        status("use_semgrep", "Semgrep", semgrep_ok),
        status("use_cppcheck", "cppcheck", cppcheck_ok),
    ]
    print("Evaluator layers this run:", "  ".join(parts))
