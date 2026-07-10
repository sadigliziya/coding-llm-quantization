"""
Prompt building. Kept small and *versioned*: the exact wording changes scores,
so we want the model config to be the only thing that varies across runs. If you
change the template, bump PROMPT_VERSION so results stay comparable.
"""
from __future__ import annotations

from .contract import Problem

PROMPT_VERSION = "v1"

_INSTRUCTION = (
    "Complete the following Python function. "
    "Return ONLY the complete function implementation, no explanation.\n\n"
    "{body}\n"
)


def build_prompt(problem: Problem) -> str:
    """Turn a Problem into the string we put in Request.prompt.

    HumanEval `prompt` is already a signature + docstring, so we ask the model
    to complete it. MBPP `prompt` is a natural-language description, which the
    same instruction handles fine.
    """
    return _INSTRUCTION.format(body=problem.prompt)
