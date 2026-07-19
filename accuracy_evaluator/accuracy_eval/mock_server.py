"""
A fake InferenceServer for testing and for the offline demo, so the pipeline
can run with no model at all. It looks up the answer by prompt.

Modes:
  "oracle" - the canonical solution, so pass@1 should be 1.0
  "buggy"  - a stub that runs but fails the tests
  "empty"  - prose with no code, so no_code

Python only, since every mode replays canonical_solution and MultiPL-E does not
ship one (see PYTHON_LOADERS).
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
        """Turn a canonical solution into a runnable function.

        HumanEval solutions are only a body to put under the prompt's signature,
        MBPP ones are already whole functions, so check which we have."""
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
