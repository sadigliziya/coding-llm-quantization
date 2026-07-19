"""
Prompt building. Versioned: wording changes scores, so bump PROMPT_VERSION if
you edit a template, otherwise old and new runs are not comparable.

Two shapes, because the benchmarks carry two shapes of `prompt`:
HumanEval gives a signature + docstring to complete, MBPP only a sentence.
MBPP grading needs one exact function name that the sentence does not give,
so its example asserts are shown too (same as the MBPP/EvalPlus protocol).
"""
from __future__ import annotations

from .contract import Problem
from .extract import defines_entry_point

PROMPT_VERSION = "v3"

# Per-language display name, fence tag, and execution tool.
_LANGUAGES = {
    "python": {"name": "Python", "fence": "python", "tool": "execute_python"},
    "cpp": {"name": "C++", "fence": "cpp", "tool": "execute_cpp"},
}

# Used when `prompt` is already code (HumanEval, and MultiPL-E's C++).
_COMPLETION_INSTRUCTION = (
    "Complete the following {language} function. "
    "Return ONLY the complete function implementation, no explanation.\n\n"
    "{body}\n"
)

# MBPP-shaped: `prompt` is prose, so the tests must carry the required name.
_DESCRIPTION_INSTRUCTION = (
    "You are an expert {language} programmer. Write a {language} function for this task:\n\n"
    "{body}\n\n"
    "Your code must pass these tests, so use exactly the function name and "
    "signature that they call:\n\n"
    "```{fence}\n{tests}\n```\n\n"
    "Return ONLY the complete function implementation, no explanation.\n"
)


# Sent only in agentic mode. The task prompt stays the same as the baseline, so
# this system turn plus the tool is the only difference between the two modes.
# The model tests against the examples it can already see, never a hidden suite.
_AGENTIC_SYSTEM_PROMPT = (
    "You are an expert {language} programmer working as a coding agent. "
    "For the function you are asked to write:\n"
    "1. Write an implementation.\n"
    "2. Before answering, CALL the {tool} tool to actually run it on the examples "
    "given in the problem and check the outputs.\n"
    "3. If any check fails, fix the code and run it again.\n"
    "Only once your own checks pass, give the final function as your answer. "
    "Never claim a result you have not executed with {tool}."
)


def build_system_prompt(problem: Problem) -> str:
    """Agentic system prompt, pointing at this problem's execution tool."""
    lang = _LANGUAGES.get(problem.language, _LANGUAGES["python"])
    return _AGENTIC_SYSTEM_PROMPT.format(language=lang["name"], tool=lang["tool"])


def build_prompt(problem: Problem) -> str:
    """Turn a Problem into the string we put in Request.prompt.

    Which template applies is decided from the Problem itself - whether its
    `prompt` already defines the entry point - rather than from `problem.dataset`,
    so a newly registered benchmark gets the right shape without touching this
    file (the same test `mock_server._materialize` uses).
    """
    lang = _LANGUAGES.get(problem.language, _LANGUAGES["python"])
    if defines_entry_point(problem.prompt, problem.entry_point, problem.language):
        return _COMPLETION_INSTRUCTION.format(language=lang["name"], body=problem.prompt)
    # prompt_tests, NOT test_code: for MBPP+ the graded harness is ~9KB of
    # generated cases with every expected output inlined. Showing that would both
    # bloat the prompt and hand the model the answers.
    tests = (problem.prompt_tests or problem.test_code).strip()
    return _DESCRIPTION_INSTRUCTION.format(
        language=lang["name"], fence=lang["fence"], body=problem.prompt, tests=tests
    )
