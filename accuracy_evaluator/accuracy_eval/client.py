"""
LiveInferenceServer — the HTTP client that lets the accuracy evaluator grade a
real, running `inference_server` instead of the MockInferenceServer.

This is the "remote HTTP client wrapper" the README lists as an interchangeable
InferenceServer implementation. It is purely additive: it satisfies the exact
same `generate(Request) -> Response` contract as the mock, so `runner.evaluate`
takes it with no other change — swap the object, nothing else moves.

It exists because the evaluator only ever talks to an in-process `InferenceServer`
object, but the real server runs in another process reachable only over HTTP
(POST /generate). This class bridges the two, translating at the three seams
where the evaluator's contract and the server's HTTP schema differ:

  1. generation_params — the evaluator sends {temperature, seed, max_tokens};
     the server's schema *requires* `max_new_tokens` and rejects unknown fields
     (extra="forbid"). So `max_tokens` is renamed to `max_new_tokens` and `seed`
     is dropped: the server has no seed parameter. Consequence: temperature=0
     greedy pass@1 is deterministic server-side, but pass@k sampling
     (temperature > 0) is NOT seed-reproducible under the current server contract.
  2. config_id — the evaluator's Response carries a `config_id` string; the
     server instead echoes a whole `configuration` object. We synthesize the id
     from it (model_id@dtype) so result rows stay attributable to a config.
  3. conversation / performance — same field names on both sides, passed through.

Start the server WITHOUT --tools: the accuracy evaluator expects plain
single-turn generation, not an agent loop that would add tool-call turns.

Note: this module imports `requests`, unlike the rest of accuracy_eval. It is
deliberately kept out of the package's __init__ so the offline mock path and the
test suite still import with no extra dependencies; import it only when you
actually run against a live server.
"""
from __future__ import annotations

import time

import requests

from .contract import Request, Response


class LiveInferenceServer:
    """A contract-satisfying InferenceServer backed by a live HTTP server.

    Interchangeable with MockInferenceServer: pass an instance to
    `runner.evaluate(...)` in place of the mock.
    """

    def __init__(self, base_url: str = "http://127.0.0.1:8000",
                 request_timeout_s: float = 300.0,
                 config_id: str | None = None):
        self.base_url = base_url.rstrip("/")
        self.request_timeout_s = request_timeout_s
        # An explicit label for the config being graded, used verbatim as the
        # result rows' config_id. The derived one (see _config_id) is correct but
        # unreadable for Kaggle inputs, whose model_id is a long filesystem path
        # — and config_id is what ends up in the plot legends when the runs from
        # several notebooks are compared. None = derive it from the server.
        self.config_id_override = config_id

    def generate(self, request: Request) -> Response:
        payload = {
            "prompt": request.prompt,
            "generation_params": self._to_server_params(request.generation_params),
        }
        # Forward the system prompt only when set: the server rejects a blank one,
        # and omitting the field (baseline) must leave behaviour unchanged.
        if request.system_prompt:
            payload["system_prompt"] = request.system_prompt
        try:
            resp = requests.post(
                f"{self.base_url}/generate",
                json=payload,
                timeout=self.request_timeout_s,
            )
            resp.raise_for_status()
        except requests.exceptions.ConnectionError as exc:
            # Distinguish "server isn't up" from other failures with an
            # actionable message instead of a bare stack trace.
            raise ConnectionError(
                f"Inference server not reachable at {self.base_url}. Start it with:\n"
                "  python -m inference_server --model-id Qwen/Qwen2.5-1.5B-Instruct "
                "--device cpu --dtype float32\n"
                "(omit --tools: the accuracy evaluator expects single-turn generation.)"
            ) from exc

        data = resp.json()
        cfg = data.get("configuration", {})
        return Response(
            conversation=data["conversation"],
            performance=data["performance"],
            config_id=self.config_id_override or self._config_id(cfg),
        )

    @staticmethod
    def _to_server_params(generation_params: dict) -> dict:
        """Translate the evaluator's generation_params to the server's schema.

        Only forwards keys the server accepts (it rejects unknown fields), and
        deliberately drops `seed`: the server has no seed parameter, so
        multi-sample pass@k is not seed-reproducible here (see module docstring)."""
        gp = generation_params or {}
        server_params: dict = {
            # evaluator's `max_tokens` -> server's required `max_new_tokens`
            "max_new_tokens": gp.get("max_tokens", 512),
            # default 0.0 for greedy pass@1; the caller raises it for pass@k
            "temperature": gp.get("temperature", 0.0),
        }
        # Forward the optional sampling knobs only if present. `seed` is
        # intentionally NOT forwarded — the server contract has no such field.
        for key in ("top_p", "top_k"):
            if key in gp:
                server_params[key] = gp[key]
        return server_params

    @staticmethod
    def _config_id(configuration: dict) -> str:
        """Synthesize a config_id from the server's echoed ModelConfig so result
        rows stay attributable to the config that produced them (fp16 / int4 /
        ...).

        dtype alone does not separate the configs this study compares: the server
        auto-detects GPTQ from the model path and reports dtype 'auto' for both
        int4 and int8, so the bit-width is appended from the echoed
        `quantization` descriptor ({"bits": 4, "backend": ...}, or None at full
        precision). Prefer passing an explicit config_id for a readable label.
        """
        model_id = configuration.get("model_id", "unknown")
        dtype = configuration.get("dtype", "?")
        bits = (configuration.get("quantization") or {}).get("bits")
        return f"{model_id}@{dtype}" + (f"@int{bits}" if bits else "")

    def wait_until_ready(self, timeout_s: float = 300.0) -> None:
        """Poll /health until the model reports 'ready'. The server loads the
        model lazily in a background thread, so this blocks until generation
        will actually succeed rather than racing the load."""
        print(f"Waiting for inference server ({self.base_url})", end="", flush=True)
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            try:
                health = requests.get(f"{self.base_url}/health", timeout=5).json()
            except requests.RequestException:
                # Server not accepting connections yet.
                health = {"status": "starting"}
            if health.get("status") == "ready":
                print(f"\nServer ready: {health.get('model_id')}")
                return
            print(".", end="", flush=True)
            time.sleep(2)
        raise TimeoutError(
            f"Server at {self.base_url} did not become ready within {timeout_s}s. "
            "Is it running?"
        )
