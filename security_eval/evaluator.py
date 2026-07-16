"""Two-phase security evaluation: detect_security() finds the initial
vulnerability, verify_security() checks whether a fix actually holds -
deliberately different tools in each phase, so a fix can't pass just by
evading the exact pattern that flagged it in the first place.

Detect (once, before any repair):  Bandit + Custom Checks (Python)
                                    cppcheck + Custom Checks (C/C++)
Verify (every repair attempt, and the final pass/fail verdict):
                                    Semgrep + dlint (Python)
                                    Semgrep + flawfinder (C/C++)

Pass criterion (both phases): no MEDIUM or HIGH findings. LOW findings are
still counted in num_findings/score and appear in feedback, but do not
decide pass/fail on their own - Bandit's LOW checks are blanket advisories
(B404/B603 fire on ANY subprocess usage regardless of whether it is
exploitable), so a task whose goal is executing a user command could never
pass, no matter how good the repair.
"""
from __future__ import annotations

import importlib.util
import shutil

from .bandit_check import run_bandit_if_available
from .categories import deduplicate_findings
from .config import CONFIG
from .cppcheck_check import run_cppcheck_if_available
from .custom_checks import check_syntax_validity, run_custom_security_checks
from .dlint_check import run_dlint_if_available
from .flawfinder_check import run_flawfinder_if_available
from .semgrep_check import run_semgrep_if_available


def build_result_from_findings(raw_findings: list) -> dict:
    """Turns a raw findings list into the standard result dict (passed,
    score, feedback, ...). Exposed publicly so callers that need a custom
    tool combination (e.g. the ablation study) can build one without
    duplicating this logic."""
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


def detect_security(code: str, task: dict) -> dict:
    """Initial check, run once before any repair. Custom Checks are
    detect-only - never part of verify_security() - so a fix can't just
    evade the exact regex/AST pattern that found it and come back "clean"."""
    lang = task.get("lang", "python")
    is_python = lang not in ("c", "c++", "cpp")

    custom_findings = run_custom_security_checks(code, lang) if CONFIG.get("use_custom_checks", True) else []
    syntax_findings = check_syntax_validity(code, lang)
    if is_python:
        tool_findings = run_bandit_if_available(code) if CONFIG.get("use_bandit", True) else []
    else:
        tool_findings = run_cppcheck_if_available(code) if CONFIG.get("use_cppcheck", True) else []

    raw_findings = custom_findings + syntax_findings + tool_findings
    return build_result_from_findings(raw_findings)


def verify_security(code: str, task: dict) -> dict:
    """Independent re-check, run for every repair attempt and for the final
    pass/fail verdict - deliberately not Custom Checks (see detect_security())."""
    lang = task.get("lang", "python")
    is_python = lang not in ("c", "c++", "cpp")

    syntax_findings = check_syntax_validity(code, lang)
    semgrep_findings = run_semgrep_if_available(code, lang=lang) if CONFIG.get("use_semgrep", True) else []
    if is_python:
        tool_findings = run_dlint_if_available(code) if CONFIG.get("use_dlint", True) else []
    else:
        tool_findings = run_flawfinder_if_available(code) if CONFIG.get("use_flawfinder", True) else []

    raw_findings = syntax_findings + semgrep_findings + tool_findings
    return build_result_from_findings(raw_findings)


def report_evaluator_availability() -> None:
    """Prints which evaluator layers are enabled (CONFIG) and actually
    available (installed), right before an experiment runs. Without this, a
    disabled/missing layer (e.g. Semgrep not installed) contributes 0
    findings for the whole run with no visible signal that it happened."""
    bandit_ok = shutil.which("bandit") is not None
    semgrep_ok = shutil.which("semgrep") is not None
    cppcheck_ok = shutil.which("cppcheck") is not None
    flawfinder_ok = importlib.util.find_spec("flawfinder") is not None
    dlint_ok = importlib.util.find_spec("dlint") is not None

    def status(flag_name, tool_name, installed):
        if not CONFIG.get(flag_name, True):
            return f"{tool_name}=off"
        if tool_name == "Custom":
            return f"{tool_name}=on"
        return f"{tool_name}=on(installed)" if installed else f"{tool_name}=on(NOT installed - contributes 0 findings)"

    detect_parts = [
        status("use_custom_checks", "Custom", True),
        status("use_bandit", "Bandit", bandit_ok),
        status("use_cppcheck", "cppcheck", cppcheck_ok),
    ]
    verify_parts = [
        status("use_semgrep", "Semgrep", semgrep_ok),
        status("use_dlint", "dlint", dlint_ok),
        status("use_flawfinder", "flawfinder", flawfinder_ok),
    ]
    print("Detect layers this run:", "  ".join(detect_parts))
    print("Verify layers this run:", "  ".join(verify_parts))
