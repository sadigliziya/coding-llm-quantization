"""
The interface between the evaluator and the inference server.

Everything the evaluator knows about generation is in here, so it never needs
to import anything about the model or its quantization. Whatever implements
InferenceServer can be graded, real server or mock.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, Any


@dataclass
class Problem:
    """One benchmark problem, normalized so the datasets look the same."""
    task_id: str            # e.g. "HumanEval/0", "Mbpp/2"
    dataset: str            # "humaneval" | "mbpp" | ...
    language: str           # "python" or "cpp"
    prompt: str             # signature + docstring, or NL description
    entry_point: str        # the function name the tests call
    test_code: str          # test harness, raises on failure
    canonical_solution: str # reference solution, used by the mock
    # Example asserts to show the model when the prompt does not say what to
    # name the function. Kept apart from test_code because for MBPP+ that is a
    # huge generated harness with the expected outputs in it.
    prompt_tests: str = ""


@dataclass
class Request:
    prompt: str
    # {"temperature": 0.0, "max_tokens": 512, "seed": 0}
    generation_params: dict[str, Any] = field(default_factory=dict)
    # Set only in agentic mode, where it tells the model to run its code with
    # execute_python / execute_cpp before answering.
    system_prompt: str | None = None


@dataclass
class Response:
    conversation: list[dict[str, Any]]  # chat turns, code in the last assistant one
    performance: dict[str, Any]         # latency, tokens/s, memory
    config_id: str                      # which config produced this


class InferenceServer(Protocol):
    def generate(self, request: Request) -> Response: ...


def last_assistant_message(conversation: list[dict[str, Any]]) -> str:
    """The generated text, i.e. the last assistant turn. Empty string if the
    conversation is missing, so it grades as no_code instead of crashing."""
    if not conversation:
        return ""
    for turn in reversed(conversation):
        if turn.get("role") == "assistant":
            return turn.get("content") or ""
    # fall back to the last turn's content if roles are absent
    return conversation[-1].get("content") or ""
