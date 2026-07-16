"""
Prompt building. Kept small and *versioned*: the exact wording changes scores,
so we want the model config to be the only thing that varies across runs. If you
change the template, bump PROMPT_VERSION so results stay comparable.

There are two prompt shapes because the benchmarks carry two shapes of `prompt`:

  - HumanEval / HumanEval+ ship a real function signature + docstring. The model
    completes it, and the entry point is right there in the text.
  - MBPP / MBPP+ ship only a natural-language sentence ("Write a python function
    to remove first and last occurrence of a given character from the string"),
    while grading demands one exact function name (`remove_Occ`). That name is
    unguessable from the sentence, so a description-only prompt scores ~0: the
    model writes a sensibly-named function and `defines_entry_point` rejects it
    as `no_code`. The asserts are therefore shown to the model, which is where
    the required name and signature live.

Showing MBPP's tests is not a shortcut we invented — it is the benchmark's own
protocol (the MBPP paper prompts with the description plus its test cases, and
EvalPlus does the same), so the numbers stay comparable to published ones.
"""
from __future__ import annotations

from .contract import Problem
from .extract import defines_entry_point

PROMPT_VERSION = "v3"

# How each language is named to the model, and how its fences are tagged.
_LANGUAGES = {
    "python": {"name": "Python", "fence": "python"},
    "cpp": {"name": "C++", "fence": "cpp"},
}

# HumanEval-shaped: `prompt` is already code, so ask for a completion. Also the
# shape MultiPL-E's C++ takes — its prompt is includes + a doc comment + the
# signature.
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


def build_prompt(problem: Problem) -> str:
    """Turn a Problem into the string we put in Request.prompt.

    Which template applies is decided from the Problem itself — whether its
    `prompt` already defines the entry point — rather than from `problem.dataset`,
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
