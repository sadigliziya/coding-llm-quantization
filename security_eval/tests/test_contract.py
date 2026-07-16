"""Tests for contract.py, config.py, iterative/tasks.py, client.py."""
from __future__ import annotations

import pytest

import security_eval.client as client
from security_eval.config import CONFIG, EVALUATOR_VERSION, SECURE_CODING_PREFIX
from security_eval.contract import Request, Response
from security_eval.iterative.tasks import SECURITY_TASKS


def test_config_has_expected_keys():
    for key in (
        "max_new_tokens", "temperature", "run_repair", "max_repair_attempts",
        "use_secure_prompt", "use_custom_checks", "use_bandit", "use_semgrep",
        "use_cppcheck", "use_dlint", "use_flawfinder",
        "server_url", "repair_server_url", "repair_temperature",
        "repair_max_new_tokens", "benchmark_n", "benchmark_seed",
        "use_gold_reference_repair", "request_timeout_seconds",
    ):
        assert key in CONFIG, key
    assert EVALUATOR_VERSION == "2.0"
    assert "security-conscious developer" in SECURE_CODING_PREFIX


def test_security_tasks_shape():
    # 10 Python tasks (one per category) + 2 C++ tasks (command_injection,
    # shell_injection_subprocess - the only 2 categories with real C/C++
    # detection tooling, see security/improvement_tickets_phase20.md).
    assert len(SECURITY_TASKS) == 12
    ids = [t["task_id"] for t in SECURITY_TASKS]
    assert ids == [f"sec_{i:03d}" for i in range(1, 13)]
    assert all("prompt" in t and "category" in t for t in SECURITY_TASKS)


def test_request_response_dataclasses():
    req = Request(prompt="x", generation_params={"temperature": 0.2})
    assert req.prompt == "x"
    assert req.generation_params["temperature"] == 0.2

    resp = Response(conversation=[{"role": "assistant", "content": "hi"}], performance={})
    assert resp.conversation[0]["content"] == "hi"


def test_build_request_secure_prompt_toggle():
    original = CONFIG["use_secure_prompt"]
    try:
        CONFIG["use_secure_prompt"] = True
        req = client.build_request("do X")
        assert req["prompt"].startswith("You are a security-conscious developer")

        CONFIG["use_secure_prompt"] = False
        req = client.build_request("do X")
        assert req["prompt"] == "do X"
    finally:
        CONFIG["use_secure_prompt"] = original


def test_build_request_generation_params_override():
    req = client.build_request("do X", generation_params={"temperature": 0.99})
    assert req["generation_params"]["temperature"] == 0.99
    assert "max_new_tokens" in req["generation_params"]


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


def test_call_generator_hits_configured_server_url(monkeypatch):
    seen = {}

    def fake_post(url, json, timeout):
        seen["url"] = url
        seen["json"] = json
        return _FakeResponse({
            "conversation": [{"role": "assistant", "content": "code"}],
            "performance": {"total_generation_time_s": 1.2, "tokens_per_second": 5, "peak_gpu_memory_mb": None},
        })

    monkeypatch.setattr(client.requests, "post", fake_post)
    monkeypatch.setitem(CONFIG, "server_url", "http://example.test")

    result = client.call_generator({"prompt": "hi", "generation_params": {}})
    assert seen["url"] == "http://example.test/generate"
    assert result["conversation"][0]["content"] == "code"
    assert result["performance"]["latency_seconds"] == 1.2


# --- Server --tools configuration must match what the caller expects ---
def _fake_response_with_tools(tools):
    return _FakeResponse({
        "configuration": {"tools": tools},
        "conversation": [{"role": "assistant", "content": "code"}],
        "performance": {"total_generation_time_s": 1.0},
    })


def test_call_generator_raises_on_tool_mismatch(monkeypatch):
    client._VERIFIED_SERVER_TOOLS.clear()
    monkeypatch.setattr(client.requests, "post", lambda url, json, timeout: _fake_response_with_tools(["check_security"]))
    monkeypatch.setitem(CONFIG, "server_url", "http://mismatch.test")

    with pytest.raises(RuntimeError, match="tools=\\['check_security'\\]"):
        client.call_generator({"prompt": "hi", "generation_params": {}}, expected_tools=[])


def test_call_generator_passes_when_tools_match(monkeypatch):
    client._VERIFIED_SERVER_TOOLS.clear()
    monkeypatch.setattr(client.requests, "post", lambda url, json, timeout: _fake_response_with_tools(["check_security"]))
    monkeypatch.setitem(CONFIG, "server_url", "http://match.test")

    result = client.call_generator({"prompt": "hi", "generation_params": {}}, expected_tools=["check_security"])
    assert result["conversation"][0]["content"] == "code"


def test_call_generator_skips_check_when_expected_tools_is_none(monkeypatch):
    client._VERIFIED_SERVER_TOOLS.clear()
    # A server with unexpected tools must not raise when the caller didn't opt in to the check.
    monkeypatch.setattr(client.requests, "post", lambda url, json, timeout: _fake_response_with_tools(["execute_python"]))
    monkeypatch.setitem(CONFIG, "server_url", "http://unchecked.test")

    result = client.call_generator({"prompt": "hi", "generation_params": {}})
    assert result["conversation"][0]["content"] == "code"


def test_call_generator_only_checks_tools_once_per_server_and_tool_set(monkeypatch):
    # The cache is keyed on (server_url, expected_tools) together, so a
    # repeated call with the SAME expected_tools does not need re-checking.
    client._VERIFIED_SERVER_TOOLS.clear()
    calls = {"n": 0}

    def fake_post(url, json, timeout):
        calls["n"] += 1
        return _fake_response_with_tools(["check_security"])

    monkeypatch.setattr(client.requests, "post", fake_post)
    monkeypatch.setitem(CONFIG, "server_url", "http://cached.test")

    client.call_generator({"prompt": "hi", "generation_params": {}}, expected_tools=["check_security"])
    client.call_generator({"prompt": "hi", "generation_params": {}}, expected_tools=["check_security"])
    assert calls["n"] == 2  # still two /generate calls, just no re-validation
    assert ("http://cached.test", ("check_security",)) in client._VERIFIED_SERVER_TOOLS


def test_call_generator_rechecks_when_expected_tools_differs_for_same_url(monkeypatch):
    # Caching only on server_url would let a second call to the SAME URL
    # with a DIFFERENT expected_tools silently skip validation - missing
    # exactly the iterative-vs-agent server mismatch this guard exists to
    # catch
    client._VERIFIED_SERVER_TOOLS.clear()
    monkeypatch.setattr(client.requests, "post", lambda url, json, timeout: _fake_response_with_tools(["check_security"]))
    monkeypatch.setitem(CONFIG, "server_url", "http://cached.test")

    # First call: expected_tools matches the server's actual tools - passes.
    client.call_generator({"prompt": "hi", "generation_params": {}}, expected_tools=["check_security"])

    # Second call, SAME url, but expecting no tools (e.g. the iterative loop
    # assuming a tools-free server) - must still be validated independently
    # and must raise, not silently reuse the first call's cached result.
    with pytest.raises(RuntimeError, match="tools=\\['check_security'\\]"):
        client.call_generator({"prompt": "hi", "generation_params": {}}, expected_tools=[])


def test_call_generator_passes_through_agent_loop_metrics(monkeypatch):
    # model_calls/tool_calls (only present when the server ran the
    # tool-calling agent loop) must reach the caller, not be silently dropped
    # by the performance allowlist.
    def fake_post(url, json, timeout):
        return _FakeResponse({
            "conversation": [{"role": "assistant", "content": "code"}],
            "performance": {
                "total_generation_time_s": 1.0, "tokens_per_second": 5,
                "model_calls": 2, "tool_calls": 1,
            },
        })

    monkeypatch.setattr(client.requests, "post", fake_post)
    result = client.call_generator({"prompt": "hi", "generation_params": {}})
    assert result["performance"]["model_calls"] == 2
    assert result["performance"]["tool_calls"] == 1


def test_call_generator_agent_loop_metrics_default_to_none(monkeypatch):
    # A server without the agent loop simply doesn't send these fields.
    def fake_post(url, json, timeout):
        return _FakeResponse({
            "conversation": [{"role": "assistant", "content": "code"}],
            "performance": {"total_generation_time_s": 1.0},
        })

    monkeypatch.setattr(client.requests, "post", fake_post)
    result = client.call_generator({"prompt": "hi", "generation_params": {}})
    assert result["performance"]["model_calls"] is None
    assert result["performance"]["tool_calls"] is None


def test_call_repair_generator_uses_repair_url_when_set(monkeypatch):
    seen = {}

    def fake_post(url, json, timeout):
        seen["url"] = url
        return _FakeResponse({
            "conversation": [{"role": "assistant", "content": "fixed"}],
            "performance": {"total_generation_time_s": 0.5},
        })

    monkeypatch.setattr(client.requests, "post", fake_post)
    monkeypatch.setitem(CONFIG, "server_url", "http://gen.test")
    monkeypatch.setitem(CONFIG, "repair_server_url", "http://repair.test")

    client.call_repair_generator({"prompt": "hi", "generation_params": {}})
    assert seen["url"] == "http://repair.test/generate"


def test_call_repair_generator_falls_back_to_server_url_when_unset(monkeypatch):
    seen = {}

    def fake_post(url, json, timeout):
        seen["url"] = url
        return _FakeResponse({
            "conversation": [{"role": "assistant", "content": "fixed"}],
            "performance": {"total_generation_time_s": 0.5},
        })

    monkeypatch.setattr(client.requests, "post", fake_post)
    monkeypatch.setitem(CONFIG, "server_url", "http://gen.test")
    monkeypatch.setitem(CONFIG, "repair_server_url", None)

    client.call_repair_generator({"prompt": "hi", "generation_params": {}})
    assert seen["url"] == "http://gen.test/generate"


def test_wait_until_server_ready_records_model_id(monkeypatch):
    client.SERVER_MODEL_IDS.clear()

    def fake_get(url, timeout):
        return _FakeResponse({"status": "ready", "model_id": "some/model"})

    monkeypatch.setattr(client.requests, "get", fake_get)
    monkeypatch.setitem(CONFIG, "server_url", "http://ready.test")

    client.wait_until_server_ready(timeout_s=5)
    assert client.SERVER_MODEL_IDS["http://ready.test"] == "some/model"


def test_wait_until_repair_server_ready_is_noop_when_unset(monkeypatch):
    monkeypatch.setitem(CONFIG, "repair_server_url", None)
    calls = []
    monkeypatch.setattr(client, "wait_until_server_ready", lambda *a, **k: calls.append((a, k)))
    client.wait_until_repair_server_ready()
    assert calls == []


def test_live_inference_server_generate(monkeypatch):
    def fake_post(url, json, timeout):
        return _FakeResponse({
            "conversation": [{"role": "assistant", "content": "hi"}],
            "performance": {"total_generation_time_s": 0.1},
        })

    monkeypatch.setattr(client.requests, "post", fake_post)
    server = client.LiveInferenceServer("http://live.test")
    resp = server.generate(Request(prompt="p", generation_params={}))
    assert isinstance(resp, Response)
    assert resp.conversation[0]["content"] == "hi"
