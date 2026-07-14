"""dlint wrapper - security-focused flake8 plugin for Python.

dlint has no standalone CLI of its own - it's a flake8 plugin, so it's run
as `python -m flake8 --select=DUO` (DUO is dlint's rule prefix; --select
suppresses flake8's own style/PEP8 checks, which aren't security-relevant
here). Availability is checked via import of both flake8 and dlint, same
reasoning as flawfinder_check.py. Gracefully returns an empty list if either
is missing, or on any error running it.
"""
from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
import tempfile
from pathlib import Path

_LINE_RE = re.compile(r"^.*?:\d+:\d+: (DUO\d+) (.*)$")

# dlint doesn't grade its own findings - map the codes matching this
# project's own HIGH categories (eval, exec, shell injection, os.system,
# pickle/marshal deserialization, zip/tar path traversal); everything else
# defaults to MEDIUM.
_HIGH_SEVERITY_CODES = {
    "DUO103",  # pickle/cPickle
    "DUO104",  # eval
    "DUO105",  # exec
    "DUO106",  # insecure os module use (incl. os.system)
    "DUO110",  # compile
    "DUO112", "DUO115",  # tarfile/zipfile extract - path traversal
    "DUO116",  # subprocess shell=True
    "DUO120",  # marshal
}


def _is_available() -> bool:
    return importlib.util.find_spec("flake8") is not None and importlib.util.find_spec("dlint") is not None


def run_dlint_if_available(code: str) -> list:
    if not _is_available():
        return []

    with tempfile.NamedTemporaryFile(suffix=".py", mode="w", encoding="utf-8", delete=False) as f:
        f.write(code)
        tmp_path = f.name

    try:
        result = subprocess.run(
            [sys.executable, "-m", "flake8", "--select=DUO", tmp_path],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        findings = []
        for line in result.stdout.splitlines():
            match = _LINE_RE.match(line)
            if not match:
                continue
            code_id, message = match.groups()
            severity = "HIGH" if code_id in _HIGH_SEVERITY_CODES else "MEDIUM"
            findings.append({
                "check_id": f"DLINT_{code_id}",
                "severity": severity,
                "message":  message.strip(),
            })
        return findings
    except Exception:
        return []
    finally:
        Path(tmp_path).unlink(missing_ok=True)
