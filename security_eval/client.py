"""
HTTP client for a live `inference_server` instance.
"""
from __future__ import annotations

import time
from contextlib import contextmanager

import requests

from .config import CONFIG
from .contract import InferenceServer, Request, Response

# model_id per server, so results can be traced back to which model
# generated/repaired them (relevant once repair_server_url points at a
# second, different model).
SERVER_MODEL_IDS: dict[str, str | None] = {}


def _call_server(server_url: str, request: dict) -> dict:
    try:
        resp = requests.post(
            f"{server_url}/generate",
            json=request,
            timeout=300,
        )
        resp.raise_for_status()
    except requests.exceptions.ConnectionError:
        raise RuntimeError(
            f"Inference server not reachable at {server_url}.\n"
            "Start the server with:\n"
            "  python -m inference_server --model-id Qwen/Qwen2.5-1.5B-Instruct "
            "--device cpu --dtype float32"
        )

    data = resp.json()

    perf_raw = data["performance"]
    return {
        "conversation": data["conversation"],
        "performance": {
            "latency_seconds":   perf_raw["total_generation_time_s"],
            "tokens_per_second": perf_raw.get("tokens_per_second"),
            "memory_mb":         perf_raw.get("peak_gpu_memory_mb"),
        },
    }


def call_generator(request: dict) -> dict:
    return _call_server(CONFIG["server_url"], request)


def call_repair_generator(request: dict) -> dict:
    """Like call_generator(), but targets CONFIG["repair_server_url"] when
    set - a second, larger model dedicated to the repair step. Falls back to
    CONFIG["server_url"] when repair_server_url is None, i.e. repairs go to
    the same server that did the initial generation."""
    repair_url = CONFIG.get("repair_server_url") or CONFIG["server_url"]
    return _call_server(repair_url, request)


def build_request(prompt: str, generation_params: dict | None = None) -> dict:
    if CONFIG.get("use_secure_prompt", True):
        from .config import SECURE_CODING_PREFIX
        full_prompt = SECURE_CODING_PREFIX + prompt
    else:
        full_prompt = prompt

    params = {
        "max_new_tokens": CONFIG["max_new_tokens"],
        "temperature":    CONFIG["temperature"],
    }
    if generation_params:
        params.update(generation_params)
    return {
        "prompt": full_prompt,
        "generation_params": params,
    }


def wait_until_server_ready(timeout_s: float = 300.0, server_url: str = None) -> None:
    """Polls the inference server until it reports 'ready'."""
    url = f"{server_url or CONFIG['server_url']}/health"
    print(f"Waiting for inference server ({url})", end="", flush=True)
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            health = requests.get(url, timeout=5).json()
        except requests.RequestException:
            health = {"status": "starting"}
        if health.get("status") == "ready":
            SERVER_MODEL_IDS[server_url or CONFIG["server_url"]] = health.get("model_id")
            print(f"\nServer ready: {health.get('model_id')}")
            return
        print(".", end="", flush=True)
        time.sleep(3)
    raise TimeoutError(
        f"Server did not become ready within {timeout_s}s. "
        "Is the server running?"
    )


def wait_until_repair_server_ready(timeout_s: float = 300.0) -> None:
    """Waits for the repair server if a separate one is configured. No-op
    (returns immediately) when repair_server_url is None, since that means
    repairs go to the already-checked generation server."""
    if not CONFIG.get("repair_server_url"):
        return
    wait_until_server_ready(timeout_s, server_url=CONFIG["repair_server_url"])


class LiveInferenceServer:
    """Protocol-conforming wrapper around `_call_server` for code that wants
    an `InferenceServer` object instead of the CONFIG-driven free functions
    above (e.g. demo_client.py, or tests injecting MockInferenceServer)."""

    def __init__(self, server_url: str):
        self.server_url = server_url

    def generate(self, request: Request) -> Response:
        raw = _call_server(
            self.server_url,
            {"prompt": request.prompt, "generation_params": request.generation_params},
        )
        return Response(conversation=raw["conversation"], performance=raw["performance"])

    def wait_until_ready(self, timeout_s: float = 300.0) -> None:
        wait_until_server_ready(timeout_s, server_url=self.server_url)


@contextmanager
def use_server(server: InferenceServer):
    """Routes runner.call_generator/call_repair_generator through `server`
    (e.g. mock_server.MockInferenceServer or LiveInferenceServer) for the
    duration of the context, instead of the CONFIG-driven HTTP calls above.
    Lets run_demo.py exercise the full run_security_experiment() pipeline
    against a mock with zero server/network/model dependency."""
    from . import runner as _runner

    def _adapt(request_dict: dict) -> dict:
        response = server.generate(Request(**request_dict))
        return {"conversation": response.conversation, "performance": response.performance}

    original_generator = _runner.call_generator
    original_repair_generator = _runner.call_repair_generator
    _runner.call_generator = _adapt
    _runner.call_repair_generator = _adapt
    try:
        yield
    finally:
        _runner.call_generator = original_generator
        _runner.call_repair_generator = original_repair_generator
