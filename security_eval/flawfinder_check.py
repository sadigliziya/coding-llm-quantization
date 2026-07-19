"""flawfinder wrapper, security-focused static analysis for C/C++.

flawfinder is a pip-installed Python tool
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
    # Level 2 ("statically-sized array") fired on 14/15 known-safe samples
    # too generic. Only level 3+ is specific enough for MEDIUM/HIGH.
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
            # Use "Name" (the flagged function) rather than RuleId so this
            # aligns with CUSTOM_C_* naming and dedupes against Custom Checks/cppcheck.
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
