"""
HTTP client for a live `inference_server` instance.
"""
from __future__ import annotations

import time
from contextlib import contextmanager

import requests

from .config import CONFIG
from .contract import InferenceServer, Request, Response


class ServerUnreachableError(RuntimeError):
    """Raised when the inference server can't be reached"""

# model_id per server
SERVER_MODEL_IDS: dict[str, str | None] = {}

# max_tool_iterations per server
SERVER_MAX_TOOL_ITERATIONS: dict[str, int | None] = {}

# Caches combos that already passed the --tools check
_VERIFIED_SERVER_TOOLS: dict[tuple[str, tuple], list] = {}


def _tools_cache_key(server_url: str, expected_tools: list) -> tuple:
    return (server_url, tuple(sorted(expected_tools)))


def _call_server(server_url: str, request: dict, expected_tools: list | None = None) -> dict:
    try:
        resp = requests.post(
            f"{server_url}/generate",
            json=request,
            timeout=CONFIG.get("request_timeout_seconds", 300),
        )
        resp.raise_for_status()
    except requests.exceptions.ConnectionError:
        raise ServerUnreachableError(
            f"Inference server not reachable at {server_url}.\n"
            "Start the server with:\n"
            "  python -m inference_server --model-id Qwen/Qwen2.5-1.5B-Instruct "
            "--device cpu --dtype float32"
        )

    data = resp.json()

     # Fail fast if the server's --tools don't match expectations
    if expected_tools is not None:
        cache_key = _tools_cache_key(server_url, expected_tools)
        if cache_key not in _VERIFIED_SERVER_TOOLS:
            actual_tools = data.get("configuration", {}).get("tools", [])
            if set(actual_tools) != set(expected_tools):
                raise RuntimeError(
                    f"Server at {server_url} has tools={actual_tools} configured, "
                    f"but this code expects tools={expected_tools}. Restart the "
                    "server with the correct --tools flag before running this "
                    "experiment - see security/README.md."
                )
            _VERIFIED_SERVER_TOOLS[cache_key] = actual_tools

    perf_raw = data["performance"]
    return {
        "conversation": data["conversation"],
        "performance": {
            "latency_seconds":   perf_raw["total_generation_time_s"],
            "tokens_per_second": perf_raw.get("tokens_per_second"),
            "memory_mb":         perf_raw.get("peak_gpu_memory_mb"),
            # Only present on servers with tool-calling enabled; None otherwise.
            "model_calls":       perf_raw.get("model_calls"),
            "tool_calls":        perf_raw.get("tool_calls"),
        },
    }


def call_generator(request: dict, expected_tools: list | None = None) -> dict:
    return _call_server(CONFIG["server_url"], request, expected_tools=expected_tools)


def call_repair_generator(request: dict, expected_tools: list | None = None) -> dict:
    """Targets CONFIG["repair_server_url"] when set; falls back to CONFIG["server_url"]."""
    repair_url = CONFIG.get("repair_server_url") or CONFIG["server_url"]
    return _call_server(repair_url, request, expected_tools=expected_tools)


def build_request(prompt: str, generation_params: dict | None = None) -> dict:
    if CONFIG.get("use_secure_prompt", False):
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
            SERVER_MAX_TOOL_ITERATIONS[server_url or CONFIG["server_url"]] = health.get("max_tool_iterations")
            print(f"\nServer ready: {health.get('model_id')}")
            return
        print(".", end="", flush=True)
        time.sleep(3)
    raise TimeoutError(
        f"Server did not become ready within {timeout_s}s. "
        "Is the server running?"
    )


def wait_until_repair_server_ready(timeout_s: float = 300.0) -> None:
    """Waits for the repair server if configured; no-op otherwise."""
    if not CONFIG.get("repair_server_url"):
        return
    wait_until_server_ready(timeout_s, server_url=CONFIG["repair_server_url"])


class LiveInferenceServer:
    """Protocol-conforming wrapper around _call_server for code that wants an
    InferenceServer object"""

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
    """Swaps in `server` for real HTTP calls"""
    from .agent import runner as _agent_runner
    from .iterative import runner as _iterative_runner

    def _adapt(request_dict: dict, expected_tools: list | None = None) -> dict:
        # expected_tools is a live-server-only concern 
        response = server.generate(Request(**request_dict))
        return {"conversation": response.conversation, "performance": response.performance}

    original_iterative_generator = _iterative_runner.call_generator
    original_iterative_repair_generator = _iterative_runner.call_repair_generator
    original_agent_generator = _agent_runner.call_generator
    _iterative_runner.call_generator = _adapt
    _iterative_runner.call_repair_generator = _adapt
    _agent_runner.call_generator = _adapt
    try:
        yield
    finally:
        _iterative_runner.call_generator = original_iterative_generator
        _iterative_runner.call_repair_generator = original_iterative_repair_generator
        _agent_runner.call_generator = original_agent_generator