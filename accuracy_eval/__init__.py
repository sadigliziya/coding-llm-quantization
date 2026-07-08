"""
Accuracy Evaluator — judges the correctness of code produced by an inference
server, independent of the generation pipeline (see the architecture diagram).

Public API:
    evaluate(server, problems, ...)  -> the accuracy evaluation entry point
    load_all / load_humaneval / load_mbpp -> benchmark problems
    MockInferenceServer -> a contract-satisfying test double (no live model)
"""
from __future__ import annotations

from .contract import (
    InferenceServer,
    Problem,
    Request,
    Response,
    last_assistant_message,
)
from .datasets_loader import load_all, load_humaneval, load_mbpp
from .grader import GradeResult, grade
from .metrics import aggregate_pass_at_k, pass_at_k
from .mock_server import MockInferenceServer
from .runner import ResultRow, evaluate

__all__ = [
    "InferenceServer",
    "Problem",
    "Request",
    "Response",
    "last_assistant_message",
    "load_all",
    "load_humaneval",
    "load_mbpp",
    "GradeResult",
    "grade",
    "aggregate_pass_at_k",
    "pass_at_k",
    "MockInferenceServer",
    "ResultRow",
    "evaluate",
]
