"""
Grader: takes a candidate code string and a Problem, decides pass/fail with a
clear error taxonomy. Grading is the pluggable seam — today it uses the local
subprocess sandbox; later `backend="evalplus"` can route to EvalPlus instead.

Assembling "candidate + tests" into a runnable program is language-specific:

  Python  — the benchmarks ship a self-contained test block, so the program is
            simply candidate + test_code.
  C++     — MultiPL-E's `prompt` ends with an OPEN function body and its `tests`
            begin with the matching `}` before `int main()`. Its native contract
            is therefore prompt + completion + tests. We prompt instruct-style
            ("return the complete function"), so the model usually returns a
            whole function instead of a body — in which case that leading `}`
            would close a brace nobody opened, and every sample would fail to
            compile. _build_program handles both shapes.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .contract import Problem
from .extract import defines_entry_point
from .sandbox import run_code, run_cpp


@dataclass
class GradeResult:
    passed: bool
    error_type: str   # "passed" | "no_code" | "wrong_answer" | "timeout"
                      # | "syntax_error" | "runtime_error"
    detail: str


# MultiPL-E's C++ prompts open with these; repeated here for the branch that
# drops the prompt. Duplicate includes are harmless (header guards).
_CPP_PREAMBLE = "#include<assert.h>\n#include<bits/stdc++.h>\n"


def _strip_leading_brace(tests: str) -> str:
    """Drop the `}` MultiPL-E's tests use to close the prompt's open function."""
    stripped = tests.lstrip()
    return stripped[1:] if stripped.startswith("}") else tests


# An `int main(...)` / `auto main(...)` definition, capturing from the signature
# through its opening brace. Anchored at line start so a call or a mention
# inside a string is not matched.
_CPP_MAIN_RE = re.compile(
    r"^[^\S\r\n]*(?:int|auto|void)[^\S\r\n]+main[^\S\r\n]*\([^;{}]*\)[^\S\r\n]*\{",
    re.MULTILINE,
)


def _strip_cpp_main(code: str) -> str:
    """Remove a `main()` the model defined for its own testing.

    The graded program always supplies MultiPL-E's own `int main()`, so a second
    one makes the translation unit fail to compile with "redefinition of
    'int main()'" — the answer is then scored `syntax_error` even when the
    function under test is perfectly correct.

    This is routine in AGENTIC runs: to call `execute_cpp` the model must write a
    complete, runnable program including `main()`, and it commonly keeps that
    `main()` in its final answer. Measured on a live agentic run, 117 of 145 C++
    compile failures were exactly this collision.

    Removes the `main` body by brace matching from its opening `{`, so only that
    function is dropped and any helpers around it survive. Code with no `main`
    is returned unchanged, which is the usual direct-mode case.
    """
    match = _CPP_MAIN_RE.search(code)
    if not match:
        return code
    # Walk from the opening brace to its match, ignoring braces inside string and
    # character literals (MultiPL-E problems genuinely contain "{" in test data).
    i = code.index("{", match.start())
    depth, n = 0, len(code)
    while i < n:
        ch = code[i]
        if ch in "\"'":
            quote, i = ch, i + 1
            while i < n and code[i] != quote:
                i += 2 if code[i] == "\\" else 1
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return (code[:match.start()] + code[i + 1:]).strip()
        i += 1
    # Unbalanced (truncated generation): drop from the signature onward.
    return code[:match.start()].strip()


def _build_program(code: str, problem: Problem) -> str:
    """A complete, runnable source file from the model's code plus the tests."""
    if problem.language != "cpp":
        return code + "\n\n" + problem.test_code + "\n"

    # The harness owns main(); a model-supplied one would be a redefinition.
    code = _strip_cpp_main(code)

    if defines_entry_point(code, problem.entry_point, "cpp"):
        # A whole function: ignore the prompt's dangling `{` and the tests' `}`.
        return _CPP_PREAMBLE + code + "\n" + _strip_leading_brace(problem.test_code) + "\n"
    # Only a body: MultiPL-E's native shape, where prompt and tests interlock.
    return problem.prompt + code + "\n" + problem.test_code + "\n"


def _is_no_code(code: str, problem: Problem) -> bool:
    """Whether the model failed to answer with code at all.

    Python demands the entry point by name: the tests call it, so an answer that
    does not define it can never pass.

    C++ deliberately does NOT demand a signature. A bare function body is a legal
    answer under MultiPL-E's completion contract and still compiles once wrapped
    by the prompt, so requiring one would mark correct answers `no_code` — the
    same false-negative that made MBPP score ~0. Prose is still caught: real code
    carries at least one of ; { }.
    """
    if not code or not code.strip():
        return True
    if problem.language == "cpp":
        if defines_entry_point(code, problem.entry_point, "cpp"):
            return False
        return not re.search(r"[;{}]", code)
    return not defines_entry_point(code, problem.entry_point, problem.language)


def grade(candidate_code: str, problem: Problem, timeout: float = 10.0) -> GradeResult:
    if _is_no_code(candidate_code, problem):
        return GradeResult(False, "no_code",
                           f"entry point '{problem.entry_point}' not defined")

    source = _build_program(candidate_code, problem)
    runner = run_cpp if problem.language == "cpp" else run_code
    res = runner(source, timeout=timeout)
    return GradeResult(res.ok, res.status, res.detail)
