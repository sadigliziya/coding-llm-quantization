"""Semgrep wrapper - static analysis with a per-language ruleset.

Gracefully returns an empty list if Semgrep is not installed, or on any
error running it.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

# Fixed, per-language rulesets instead of "--config auto". Two reasons:
# 1) "auto" resolves rules from the Semgrep registry at request time, so the
#    same code snippet can silently get different findings depending on when
#    it is run - bad for a reproducible report, and adds registry-lookup
#    latency to a call made hundreds of times per notebook run.
# 2) "auto" also relies partly on the file extension to pick a ruleset - the
#    temp file was always written with a ".py" suffix even for C/C++ code
#    (see extension fix below), which likely made semgrep apply Python rules
#    to C/C++ snippets and miss real findings there.
SEMGREP_CONFIG_BY_LANG = {
    "python": "p/python",
    "c":      "p/c",
    "c++":    "p/c",
    "cpp":    "p/c",
}
SEMGREP_SUFFIX_BY_LANG = {
    "python": ".py",
    "c":      ".c",
    "c++":    ".cpp",
    "cpp":    ".cpp",
}


def run_semgrep_if_available(code: str, lang: str = "python") -> list:
    if shutil.which("semgrep") is None:
        return []

    config = SEMGREP_CONFIG_BY_LANG.get(lang, "p/python")
    suffix = SEMGREP_SUFFIX_BY_LANG.get(lang, ".py")

    with tempfile.NamedTemporaryFile(suffix=suffix, mode="w", encoding="utf-8", delete=False) as f:
        f.write(code)
        tmp_path = f.name

    try:
        result = subprocess.run(
            ["semgrep", "--json", "--config", config, tmp_path],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
        data = json.loads(result.stdout or "{}")
        findings = []
        for issue in data.get("results", []):
            severity_map = {"ERROR": "HIGH", "WARNING": "MEDIUM", "INFO": "LOW"}
            raw_sev = issue.get("extra", {}).get("severity", "WARNING").upper()
            severity = severity_map.get(raw_sev, "MEDIUM")
            findings.append({
                "check_id": f"SEMGREP_{issue.get('check_id', 'UNKNOWN').split('.')[-1].upper()}",
                "severity": severity,
                "message":  issue.get("extra", {}).get("message", "Semgrep finding."),
            })
        return findings
    except Exception:
        return []
    finally:
        Path(tmp_path).unlink(missing_ok=True)
