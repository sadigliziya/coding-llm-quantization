"""cppcheck wrapper, static analysis for C/C++ memory-safety issues.

A third, independent check for C++ (alongside Custom Checks and Semgrep)
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

# Only security-relevant ids
SECURITY_RELEVANT_SUBSTRINGS = (
    "OutOfBounds", "outOfBounds", "bufferAccess", "arrayIndex", "negativeIndex",
    "nullPointer", "nullPtr",
    "useAfterFree", "doubleFree", "deallocuse", "deallocDealloc", "memleak", "resourceLeak",
    "uninitvar", "uninitMemberVar", "uninitdata", "uninitStructMember",
    "overflow",
)

_SEVERITY_MAP = {"error": "HIGH", "warning": "MEDIUM"}


def _filter_and_map_lines(lines: list) -> list:
    """Parses `--template={id}:{severity}:{message}` lines into findings.
    Split out from run_cppcheck_if_available() so the filtering logic is testable."""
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
