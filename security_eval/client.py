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
    """Raised when the inference server can't be reached at all - distinct
    from other RuntimeErrors _call_server() can raise (e.g. a --tools
    mismatch), so callers can tell "transient, worth skipping this task"
    apart from "misconfigured, worth failing the whole run"."""

# model_id per server, so results can be traced back to which model
# generated/repaired them (relevant once repair_server_url points at a
# second, different model).
SERVER_MODEL_IDS: dict[str, str | None] = {}

# max_tool_iterations per server, from /health - lets a caller verify its
# own repair/tool-call budget assumption actually matches what the server
# was started with (see security/improvement_tickets_phase20.md's I12).
SERVER_MAX_TOOL_ITERATIONS: dict[str, int | None] = {}

# Caches which (server URL, expected tools) combos already passed the
# --tools check, so each combo is verified only once. Keyed on both, not
# just server_url, so calling the same URL with a different expected tool
# set (e.g. iterative loop, then agent) re-checks instead of reusing a
# stale result from the other pipeline.
_VERIFIED_SERVER_TOOLS: dict[tuple[str, tuple], list] = {}


def _tools_cache_key(server_url: str, expected_tools: list) -> tuple:
    return (server_url, tuple(sorted(expected_tools)))


def _call_server(server_url: str, request: dict, expected_tools: list | None = None) -> dict:
    try:
        resp = requests.post(
            f"{server_url}/generate",
            json=request,
            # Configurable rather than a bare 300 - lets a slow task set
            # (e.g. long C++ prompts) get more headroom without a code change.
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

    # Fail fast if the server's actual --tools configuration doesn't match
    # what this code expects, instead of silently feeding whatever the model
    # produced (e.g. a raw, unparsed <tool_call>{...}</tool_call> block) into
    # code meant for plain text.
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
            # Agent-loop metrics (only present on a server with tool-calling
            # enabled, see inference_server's Performance schema) - .get()
            # rather than [...] so a server without the agent loop still
            # works, just without these two fields (None).
            "model_calls":       perf_raw.get("model_calls"),
            "tool_calls":        perf_raw.get("tool_calls"),
        },
    }


def call_generator(request: dict, expected_tools: list | None = None) -> dict:
    return _call_server(CONFIG["server_url"], request, expected_tools=expected_tools)


def call_repair_generator(request: dict, expected_tools: list | None = None) -> dict:
    """Like call_generator(), but targets CONFIG["repair_server_url"] when
    set - a second, larger model dedicated to the repair step. Falls back to
    CONFIG["server_url"] when repair_server_url is None, i.e. repairs go to
    the same server that did the initial generation."""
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
    """Swaps in `server` (e.g. MockInferenceServer) in place of the real
    HTTP calls, so tests and demos can run the full pipelines with no
    server/network/model. Patches both iterative.runner and agent.runner,
    since each has its own call_generator; only iterative.runner also gets
    call_repair_generator patched (the agent never makes a separate repair
    call)."""
    from .agent import runner as _agent_runner
    from .iterative import runner as _iterative_runner

    def _adapt(request_dict: dict, expected_tools: list | None = None) -> dict:
        # expected_tools is a live-server-only concern (checked against the
        # real /generate response's echoed configuration) - a mock server
        # has no such configuration to mismatch, so it's accepted and
        # ignored here.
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