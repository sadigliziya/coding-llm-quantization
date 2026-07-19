"""
Grader: runs a candidate against a Problem's tests and classifies the result.

Building the runnable file differs by language. Python is just
candidate + test_code. For C++ MultiPL-E expects prompt + completion + tests,
because its prompt ends with an open function body and its tests start with the
closing brace. Our prompt asks for a whole function though, so _build_program
checks which shape came back and assembles accordingly.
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
    """Remove a main() the model wrote, since the harness supplies its own.

    Two main()s give "redefinition of 'int main()'" and the sample is scored
    syntax_error even if the function is correct. Happens a lot in agentic mode,
    where the model writes a full program to run through execute_cpp and keeps
    it in the answer. Brace-matches the body so helpers around it survive.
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
    """True if the answer contains no usable code.

    Python needs the entry point by name, since that is what the tests call.
    C++ does not: a bare body is valid once the prompt wraps it, so we only
    check for something code-like (a ; { or }) to filter out plain prose.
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
