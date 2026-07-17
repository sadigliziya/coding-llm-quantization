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

# How each language is named to the model, how its fences are tagged, and which
# execution tool the agentic system prompt points it at.
_LANGUAGES = {
    "python": {"name": "Python", "fence": "python", "tool": "execute_python"},
    "cpp": {"name": "C++", "fence": "cpp", "tool": "execute_cpp"},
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


# The agentic system prompt. Its job is to make the model TEST its code with the
# execution tool before answering, which is the whole intervention being measured
# (direct vs. agentic pass@1). Held identical to the baseline in every other way:
# the user prompt (the actual task) is unchanged, so the ONLY difference between a
# baseline and an agentic run is this system turn plus the tool being available.
#
# Integrity: the model is told to test against the EXAMPLES it can already see
# (the docstring / the shown asserts), never against a hidden suite — there is no
# hidden suite in its context to leak, and the graded tests never enter the prompt.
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
    """The agentic system prompt for this problem's language (see above).

    Kept separate from build_prompt because it is optional and mode-specific: the
    baseline sends no system prompt at all, so its behaviour is untouched.
    """
    lang = _LANGUAGES.get(problem.language, _LANGUAGES["python"])
    return _AGENTIC_SYSTEM_PROMPT.format(language=lang["name"], tool=lang["tool"])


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
