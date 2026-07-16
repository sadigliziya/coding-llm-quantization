"""
MockInferenceServer — a test double that satisfies the InferenceServer contract
WITHOUT any model. This is what lets the evaluator be developed and demoed today,
before the real server exists, and is the proof that grading is decoupled from
generation: the day the real server lands, you pass it instead of this and change
nothing else.

It only reads `request.prompt` (contract-respecting). It is seeded with the same
Problems the runner uses, rebuilds each prompt with the same prompt builder, and
returns code keyed on the prompt it receives.

Modes:
  "oracle" — returns the canonical solution (expect pass@1 = 1.0)
  "buggy"  — returns a stub that compiles but fails tests (expect failures)
  "empty"  — returns prose with no code (expect "no_code")

Python-only in practice: every mode replays `canonical_solution`, and the C++
benchmarks (MultiPL-E) ship none — there is no reference implementation to
replay, and the "buggy" stub below is Python syntax. Feed it the Python datasets
(datasets_loader.PYTHON_LOADERS); the C++ path is exercised against a live model,
or in the tests via a hand-written C++ fixture.
"""
from __future__ import annotations

import time

from .contract import Problem, Request, Response
from .extract import defines_entry_point
from .prompts import build_prompt


class MockInferenceServer:
    def __init__(self, problems: list[Problem], mode: str = "oracle",
                 config_id: str = "mock-fp16"):
        self.mode = mode
        self.config_id = config_id
        # map the exact prompt string -> (canonical code, entry_point)
        self._by_prompt = {
            build_prompt(p): (self._materialize(p), p.entry_point)
            for p in problems
        }

    @staticmethod
    def _materialize(p: Problem) -> str:
        """Normalize a canonical solution to a full, runnable function.

        HumanEval-style canonical solutions (HumanEval and HumanEval+) are just a
        body to append under the prompt's signature; MBPP-style ones are already a
        complete function. Detect which by checking whether the canonical already
        defines the entry point, so this stays correct as new datasets are added.

        NOTE: MultiPL-E (the C++ benchmarks) ships no canonical solution, so
        oracle mode is meaningless there — see MockInferenceServer's docstring."""
        if defines_entry_point(p.canonical_solution, p.entry_point, p.language):
            return p.canonical_solution
        return p.prompt + p.canonical_solution

    def generate(self, request: Request) -> Response:
        t0 = time.perf_counter()
        code, entry = self._by_prompt.get(request.prompt, ("", "unknown"))

        if self.mode == "oracle":
            out = f"```python\n{code}\n```"
        elif self.mode == "buggy":
            out = f"```python\ndef {entry}(*args, **kwargs):\n    return None\n```"
        elif self.mode == "empty":
            out = "Sure! Here is how you might approach this problem in general terms."
        else:
            raise ValueError(f"unknown mock mode: {self.mode}")

        latency = time.perf_counter() - t0
        return Response(
            conversation=[
                {"role": "user", "content": request.prompt},
                {"role": "assistant", "content": out},
            ],
            performance={"latency_s": latency, "tokens_per_s": None, "mem_mb": None},
            config_id=self.config_id,
        )
