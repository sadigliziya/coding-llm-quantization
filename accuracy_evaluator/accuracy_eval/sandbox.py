"""
Sandbox: run model-generated code + tests in a separate process with a timeout.

This is a FIRST-CUT sandbox (subprocess + timeout). It is intentionally simple
and dependency-free so the pipeline runs anywhere today. For the real grading of
untrusted int4-model output, swap this for EvalPlus's evaluator (or add resource
limits / containerization). The rest of the pipeline does not change when you do
— it only calls `run_code`.
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
import os
from dataclasses import dataclass


@dataclass
class ExecResult:
    ok: bool          # True iff the process exited 0 (all asserts passed)
    status: str       # "passed" | "wrong_answer" | "timeout" | "syntax_error"
                      # | "runtime_error"
    detail: str       # short error text for the results log


def run_code(source: str, timeout: float = 10.0) -> ExecResult:
    """Write `source` to a temp file, run it, classify the outcome."""
    # encoding is pinned everywhere below rather than left to the platform
    # default: real benchmark problems (and model output) contain non-ASCII, and
    # on Windows the default is cp1252, which raises UnicodeEncodeError on write
    # and would crash the whole run instead of grading the sample.
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False,
                                     encoding="utf-8") as f:
        f.write(source)
        path = f.name
    try:
        proc = subprocess.run(
            [sys.executable, path],
            capture_output=True,
            text=True,
            timeout=timeout,
            encoding="utf-8",
            # Never let undecodable child output raise: this is untrusted model
            # code and a mangled traceback should still be gradeable.
            errors="replace",
            # Make the child agree about its own stdio encoding, otherwise a
            # print() of non-ASCII inside the tested code dies on cp1252.
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
    except subprocess.TimeoutExpired:
        return ExecResult(False, "timeout", f"exceeded {timeout}s")
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass

    if proc.returncode == 0:
        return ExecResult(True, "passed", "")

    stderr = proc.stderr.strip()
    last_line = stderr.splitlines()[-1] if stderr else "unknown error"
    if "SyntaxError" in stderr:
        status = "syntax_error"
    elif "AssertionError" in stderr:
        status = "wrong_answer"
    else:
        status = "runtime_error"
    return ExecResult(False, status, last_line[:300])
