"""
The interface contract between the accuracy evaluator and the inference server.

This is the ONLY thing the evaluator knows about the generation side. It never
imports anything about the model, quantization, pruning, or KV-cache strategy.
Anything that satisfies `InferenceServer` can be graded, be it fp16, int4,
pruned, or a mock. That is what "runs independent of the generation pipeline"
means in code.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, Any


# Normalized, dataset-agnostic problem: HumanEval, MBPP, and later MultiPL-E all
# map into this one shape so nothing downstream cares which benchmark it is from.
@dataclass
class Problem:
    task_id: str            # e.g. "HumanEval/0", "Mbpp/2"
    dataset: str            # "humaneval" | "mbpp" | ...
    language: str           # "python" for now; extension point for MultiPL-E
    prompt: str             # signature + docstring / NL description shown to model
    entry_point: str        # the function name the tests call
    test_code: str          # runnable test harness; raises on failure
    canonical_solution: str # reference solution (used by the mock + for sanity)
    # A few example asserts to SHOW the model, when `prompt` alone doesn't say
    # what to name the function (MBPP-style prose). Deliberately separate from
    # test_code, which is what the sample is GRADED on: for MBPP+ the graded
    # harness is ~9KB of generated edge cases with every expected output inlined,
    # which must never reach the prompt. Empty where `prompt` already carries a
    # signature (HumanEval-style). See prompts.build_prompt.
    prompt_tests: str = ""


# Request / Response mirror the architecture diagram, plus two fields the diagram
# omits but the study needs:
#   - generation_params must be able to pin temperature=0 and a seed
#   - the response must echo config_id so results can be tagged per-config
@dataclass
class Request:
    prompt: str
    generation_params: dict[str, Any] = field(default_factory=dict)
    # convention: {"temperature": 0.0, "max_tokens": 512, "seed": 0, "stop": [...]}
    # Optional. When set, seeds a system turn ahead of the prompt — this is what
    # turns a run "agentic": it instructs the model to test its code with a tool
    # (execute_python / execute_cpp) before answering. None = plain single-turn
    # generation (the baseline). The mock ignores it; only a live --tools server
    # acts on it.
    system_prompt: str | None = None


@dataclass
class Response:
    conversation: list[dict[str, Any]]  # chat turns; generated code in last assistant msg
    performance: dict[str, Any]         # latency, tokens/s, mem — owned by the server
    config_id: str                      # WHICH config produced this (fp16 / int4 / ...)


class InferenceServer(Protocol):
    """Anything with this method can be graded. The real server, the mock,
    a remote HTTP client wrapper — all interchangeable."""

    def generate(self, request: Request) -> Response: ...


def last_assistant_message(conversation: list[dict[str, Any]]) -> str:
    """Pull the raw generated text out of a chat-style conversation.

    Tolerates a missing/empty conversation (returns "") so a malformed or empty
    server response is graded as 'no_code' downstream instead of crashing here.
    """
    if not conversation:
        return ""
    for turn in reversed(conversation):
        if turn.get("role") == "assistant":
            return turn.get("content") or ""
    # fall back to the last turn's content if roles are absent
    return conversation[-1].get("content") or ""
