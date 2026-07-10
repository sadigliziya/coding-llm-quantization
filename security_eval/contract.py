"""
The interface contract between the security evaluator and the inference
server (mirrors accuracy_eval/contract.py and
structure/inference_server_evaluator_interface.png).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class Request:
    prompt: str
    generation_params: dict[str, Any] = field(default_factory=dict)


@dataclass
class Response:
    conversation: list[dict[str, Any]]
    performance: dict[str, Any]


class InferenceServer(Protocol):
    """Anything with this method can be evaluated. The real server, the mock,
    a remote HTTP client wrapper - all interchangeable."""

    def generate(self, request: Request) -> Response: ...


def last_assistant_message(conversation: list[dict[str, Any]]) -> str:
    """Pull the raw generated text out of a chat-style conversation.

    Tolerates a missing/empty conversation (returns "") so a malformed or
    empty server response degrades gracefully instead of crashing here.
    """
    if not conversation:
        return ""
    for turn in reversed(conversation):
        if turn.get("role") == "assistant":
            return turn.get("content") or ""
    return conversation[-1].get("content") or ""
