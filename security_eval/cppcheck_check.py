"""cppcheck wrapper - static analysis for C/C++ memory-safety issues.

A third, independent check for C++ (alongside Custom Checks and Semgrep) -
cppcheck's data-flow analysis catches classes of bugs (out-of-bounds access,
use-after-free, null dereference) that neither a regex nor Semgrep's
pattern-matching rules reliably see. Gracefully returns an empty list if not
installed, or on any error running it - same fallback contract as
bandit_check.py/semgrep_check.py.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

# cppcheck also reports style/performance noise (e.g. "variable could be
# const") - only security-relevant ids are kept here. Matched by substring
# since exact ids (e.g. "arrayIndexOutOfBoundsCond") vary by condition.
SECURITY_RELEVANT_SUBSTRINGS = (
    "OutOfBounds", "outOfBounds", "bufferAccess", "arrayIndex", "negativeIndex",
    "nullPointer", "nullPtr",
    "useAfterFree", "doubleFree", "deallocuse", "deallocDealloc", "memleak", "resourceLeak",
    "uninitvar", "uninitMemberVar", "uninitdata", "uninitStructMember",
    "overflow",  # e.g. integerOverflow, pointerOutOfBounds
)

_SEVERITY_MAP = {"error": "HIGH", "warning": "MEDIUM"}


def _filter_and_map_lines(lines: list) -> list:
    """Parses `--template={id}:{severity}:{message}` lines into findings,
    keeping only security-relevant check ids at error/warning severity -
    split out from run_cppcheck_if_available() so the curation logic is
    testable without a real cppcheck subprocess."""
    findings = []
    for line in lines:
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        check_id, severity, message = parts
        if severity not in _SEVERITY_MAP:
            continue
        if not any(s in check_id for s in SECURITY_RELEVANT_SUBSTRINGS):
            continue
        findings.append({
            "check_id": f"CPPCHECK_{check_id}",
            "severity": _SEVERITY_MAP[severity],
            "message":  message.strip(),
        })
    return findings


def run_cppcheck_if_available(code: str) -> list:
    if shutil.which("cppcheck") is None:
        return []

    with tempfile.NamedTemporaryFile(suffix=".cpp", mode="w", encoding="utf-8", delete=False) as f:
        f.write(code)
        tmp_path = f.name

    try:
        result = subprocess.run(
            ["cppcheck", "--enable=warning", "--template={id}:{severity}:{message}", tmp_path],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        # cppcheck writes findings to stderr, progress/info to stdout.
        return _filter_and_map_lines(result.stderr.splitlines())
    except Exception:
        return []
    finally:
        Path(tmp_path).unlink(missing_ok=True)
