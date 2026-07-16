"""
Sandbox: run model-generated code + tests in a separate process with a timeout.

This is a FIRST-CUT sandbox (subprocess + timeout). It is intentionally simple
and dependency-free so the pipeline runs anywhere today. For the real grading of
untrusted int4-model output, swap this for EvalPlus's evaluator (or add resource
limits / containerization). The rest of the pipeline does not change when you do
— it only calls `run_code` / `run_cpp`.

Two runners, one ExecResult vocabulary, so the error taxonomy stays comparable
across languages:
  run_code  — Python: interpret the file.
  run_cpp   — C++ (MultiPL-E): compile with g++, then run the binary. A compile
              error maps to "syntax_error", since it is the same thing the Python
              side means by it: the answer failed statically, before any test ran.
"""
from __future__ import annotations

import shutil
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


# g++ first: MultiPL-E's C++ prompts #include <bits/stdc++.h>, which is a
# libstdc++ (GCC) convenience header. clang++ only works where it is compiling
# against libstdc++, so it is a fallback, not an equal.
_CPP_COMPILERS = ("g++", "clang++")


def find_cpp_compiler() -> str | None:
    """The C++ compiler on PATH, or None. Preinstalled on Kaggle/Colab."""
    for name in _CPP_COMPILERS:
        path = shutil.which(name)
        if path:
            return path
    return None


def run_cpp(source: str, timeout: float = 10.0,
            compile_timeout: float = 60.0) -> ExecResult:
    """Compile `source` with g++ and run it; classify the outcome.

    Raises RuntimeError when no compiler is present rather than returning a
    failure. Without one EVERY C++ sample would grade as syntax_error and the
    run would report pass@1 = 0 — indistinguishable from a model that simply
    cannot write C++. That is a result-invalidating misconfiguration, so it must
    stop the run, not quietly score it.
    """
    compiler = find_cpp_compiler()
    if compiler is None:
        raise RuntimeError(
            "No C++ compiler found on PATH (looked for: "
            f"{', '.join(_CPP_COMPILERS)}). The C++ benchmarks cannot be graded "
            "without one — every sample would otherwise look like a compile "
            "failure and pass@1 would read 0. Install g++ (`apt-get install -y "
            "g++`); it is preinstalled on Kaggle/Colab. To skip C++ instead, "
            "select only the Python datasets (e.g. DATASETS='humaneval mbpp')."
        )

    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "prog.cpp")
        exe = os.path.join(d, "prog")
        with open(src, "w", encoding="utf-8") as f:
            f.write(source)

        try:
            comp = subprocess.run(
                [compiler, "-std=c++17", "-O0", "-o", exe, src],
                capture_output=True, text=True, timeout=compile_timeout,
                encoding="utf-8", errors="replace",
            )
        except subprocess.TimeoutExpired:
            return ExecResult(False, "timeout", f"compile exceeded {compile_timeout}s")

        if comp.returncode != 0:
            # The model's C++ did not build: statically wrong, no test ran.
            err = (comp.stderr or "").strip()
            first = next((ln for ln in err.splitlines() if ": error:" in ln), "")
            return ExecResult(False, "syntax_error", (first or err.splitlines()[-1] if err else "compile failed")[:300])

        if not os.path.exists(exe) and os.path.exists(exe + ".exe"):
            exe += ".exe"  # Windows toolchains append .exe

        try:
            proc = subprocess.run(
                [exe], capture_output=True, text=True, timeout=timeout,
                encoding="utf-8", errors="replace",
            )
        except subprocess.TimeoutExpired:
            return ExecResult(False, "timeout", f"exceeded {timeout}s")

        if proc.returncode == 0:
            return ExecResult(True, "passed", "")

        stderr = (proc.stderr or "").strip()
        # A failed assert() calls abort(), so the harness dies on SIGABRT with
        # "Assertion `...' failed." on stderr — C++'s wrong_answer.
        if "Assertion" in stderr and "failed" in stderr:
            status = "wrong_answer"
        else:
            status = "runtime_error"
        last_line = stderr.splitlines()[-1] if stderr else f"exit {proc.returncode}"
        return ExecResult(False, status, last_line[:300])
