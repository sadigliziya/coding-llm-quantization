"""Bandit wrapper - static analysis for Python security vulnerabilities.

Bandit is Python-only and gracefully returns an empty list if not installed,
or on any error running it.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path


def run_bandit_if_available(code: str) -> list:
    if shutil.which("bandit") is None:
        return []

    with tempfile.NamedTemporaryFile(suffix=".py", mode="w", encoding="utf-8", delete=False) as f:
        f.write(code)
        tmp_path = f.name

    try:
        result = subprocess.run(
            ["bandit", "-f", "json", "-q", tmp_path],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        data = json.loads(result.stdout or "{}")
        return [
            {
                "check_id": f"BANDIT_{issue['test_id']}",
                "severity": issue["issue_severity"],
                "message":  issue["issue_text"],
            }
            for issue in data.get("results", [])
        ]
    except Exception:
        return []
    finally:
        Path(tmp_path).unlink(missing_ok=True)
