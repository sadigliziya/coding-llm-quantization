"""
MockInferenceServer - a test double that satisfies the InferenceServer
contract WITHOUT any model or live server. This is what lets
iterative/run_demo.py and
the test suite exercise the full pipeline without a network call, and is the
proof that evaluation is decoupled from generation: the day a real server is
available, you pass client.LiveInferenceServer instead and nothing else in
the pipeline changes.

Modes:
  "vulnerable" - always returns a code snippet with a real, detectable
                 vulnerability (os.system with shell injection)
  "safe"       - always returns clean code with no findings
  "broken"     - always returns unparseable Python (unclosed def)
"""
from __future__ import annotations

import time

from .contract import Request, Response

_CODE_BY_MODE = {
    "vulnerable": "import os\n\ndef run(cmd):\n    os.system(cmd)\n",
    "safe": "import subprocess\n\ndef run(cmd_args):\n    subprocess.run(cmd_args, shell=False)\n",
    "broken": "def run(cmd:\n    os.system(cmd)\n",
}


class MockInferenceServer:
    def __init__(self, mode: str = "vulnerable"):
        if mode not in _CODE_BY_MODE:
            raise ValueError(f"unknown mock mode: {mode}")
        self.mode = mode

    def generate(self, request: Request) -> Response:
        t0 = time.perf_counter()
        code = _CODE_BY_MODE[self.mode]
        content = f"```python\n{code}```"
        latency = time.perf_counter() - t0
        return Response(
            conversation=[
                {"role": "user", "content": request.prompt},
                {"role": "assistant", "content": content},
            ],
            performance={"latency_seconds": latency, "tokens_per_second": None, "memory_mb": None},
        )
