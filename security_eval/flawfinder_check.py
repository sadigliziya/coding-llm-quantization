"""flawfinder wrapper - security-focused static analysis for C/C++.

flawfinder is a pip-installed Python tool (unlike cppcheck), so availability
is checked via import rather than PATH, and it's invoked as `python -m
flawfinder` rather than by bare command name - more portable than relying on
its console-script entry point being on PATH. Gracefully returns an empty
list if not installed, or on any error running it - same fallback contract
as the other wrappers.
"""
from __future__ import annotations

import csv
import importlib.util
import io
import subprocess
import sys
import tempfile
from pathlib import Path


def _is_available() -> bool:
    return importlib.util.find_spec("flawfinder") is not None


def _severity_for_level(level: int) -> str:
    # Live-measured on the CyberNative C++ "chosen" (known-safe) samples:
    # level 2 ("statically-sized array", e.g. any `char buf[10];`) fired on
    # 14/15 samples - far too generic to block a pass. Only level 3+ is
    # specific enough to count as MEDIUM/HIGH; level 0-2 is kept as LOW
    # (still visible in feedback, doesn't affect pass/fail).
    if level >= 4:
        return "HIGH"
    if level >= 3:
        return "MEDIUM"
    return "LOW"


def run_flawfinder_if_available(code: str) -> list:
    if not _is_available():
        return []

    with tempfile.NamedTemporaryFile(suffix=".cpp", mode="w", encoding="utf-8", delete=False) as f:
        f.write(code)
        tmp_path = f.name

    try:
        result = subprocess.run(
            [sys.executable, "-m", "flawfinder", "--csv", "--quiet", tmp_path],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        findings = []
        for row in csv.DictReader(io.StringIO(result.stdout)):
            severity = _severity_for_level(int(row["Level"]))
            message = row["Warning"]
            if row.get("Suggestion"):
                message += f" {row['Suggestion']}"
            # "Name" is the flagged function (gets, strcpy, system, ...) -
            # used instead of the RuleId (e.g. FF1014) so this lines up with
            # categories.py's existing CUSTOM_C_* naming and dedupes
            # correctly against Custom Checks/cppcheck findings for the
            # same function.
            findings.append({
                "check_id": f"FLAWFINDER_{row['Name']}",
                "severity": severity,
                "message":  message,
            })
        return findings
    except Exception:
        return []
    finally:
        Path(tmp_path).unlink(missing_ok=True)
