"""
Grader: takes a candidate code string and a Problem, decides pass/fail with a
clear error taxonomy. Grading is the pluggable seam — today it uses the local
subprocess sandbox; later `backend="evalplus"` can route to EvalPlus instead.
"""
from __future__ import annotations

from dataclasses import dataclass

from .contract import Problem
from .extract import defines_entry_point
from .sandbox import run_code


@dataclass
class GradeResult:
    passed: bool
    error_type: str   # "passed" | "no_code" | "wrong_answer" | "timeout"
                      # | "syntax_error" | "runtime_error"
    detail: str


def grade(candidate_code: str, problem: Problem, timeout: float = 10.0) -> GradeResult:
    if not candidate_code or not defines_entry_point(candidate_code, problem.entry_point):
        return GradeResult(False, "no_code",
                           f"entry point '{problem.entry_point}' not defined")

    source = candidate_code + "\n\n" + problem.test_code + "\n"
    res = run_code(source, timeout=timeout)
    return GradeResult(res.ok, res.status, res.detail)
