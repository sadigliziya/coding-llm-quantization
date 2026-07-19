"""
Accuracy Evaluator - judges the correctness of code produced by an inference
server, independent of the generation pipeline (see the architecture diagram).

Public API:
    evaluate(server, problems, ...)  -> the accuracy evaluation entry point
    load_all / load_<benchmark>      -> benchmark problems (LOADERS is the registry)
    source_policy                    -> where datasets are loaded from ($ACCURACY_DATASET_SOURCE)
    MockInferenceServer -> a contract-satisfying test double (no live model)

`client.LiveInferenceServer` is not re-exported here, because it imports
`requests`, and everything else here stays importable with no third-party
packages so the offline demo and the test suite need no install.
"""
from __future__ import annotations

from .contract import (
    InferenceServer,
    Problem,
    Request,
    Response,
    last_assistant_message,
)
from .datasets_loader import (
    LOADERS,
    PYTHON_LOADERS,
    DatasetSourceError,
    load_all,
    load_humaneval,
    load_humaneval_cpp,
    load_humaneval_plus,
    load_mbpp,
    load_mbpp_cpp,
    load_mbpp_plus,
    source_policy,
)
from .grader import GradeResult, grade
from .metrics import aggregate_pass_at_k, pass_at_k
from .mock_server import MockInferenceServer
from .prompts import PROMPT_VERSION, build_prompt
from .runner import ResultRow, evaluate

__all__ = [
    "InferenceServer",
    "Problem",
    "Request",
    "Response",
    "last_assistant_message",
    "LOADERS",
    "PYTHON_LOADERS",
    "DatasetSourceError",
    "load_all",
    "load_humaneval",
    "load_humaneval_cpp",
    "load_humaneval_plus",
    "load_mbpp",
    "load_mbpp_cpp",
    "load_mbpp_plus",
    "source_policy",
    "GradeResult",
    "grade",
    "aggregate_pass_at_k",
    "pass_at_k",
    "MockInferenceServer",
    "PROMPT_VERSION",
    "build_prompt",
    "ResultRow",
    "evaluate",
]
