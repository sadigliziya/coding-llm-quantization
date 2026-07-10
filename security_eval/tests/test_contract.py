"""Tests for contract.py, config.py, tasks.py, client.py."""
from __future__ import annotations

import security_eval.client as client
from security_eval.config import CONFIG, EVALUATOR_VERSION, SECURE_CODING_PREFIX
from security_eval.contract import Request, Response, last_assistant_message
from security_eval.tasks import SECURITY_TASKS


def test_config_has_expected_keys():
    for key in (
        "max_new_tokens", "temperature", "run_repair", "max_repair_attempts",
        "use_secure_prompt", "use_custom_checks", "use_bandit", "use_semgrep",
        "server_url", "repair_server_url", "repair_temperature",
        "repair_max_new_tokens", "benchmark_n", "benchmark_seed",
        "use_gold_reference_repair",
    ):
        assert key in CONFIG, key
    assert EVALUATOR_VERSION == "1.0"
    assert "security-conscious developer" in SECURE_CODING_PREFIX


def test_security_tasks_shape():
    assert len(SECURITY_TASKS) == 10
    ids = [t["task_id"] for t in SECURITY_TASKS]
    assert ids == [f"sec_{i:03d}" for i in range(1, 11)]
    assert all("prompt" in t and "category" in t for t in SECURITY_TASKS)


def test_request_response_dataclasses():
    req = Request(prompt="x", generation_params={"temperature": 0.2})
    assert req.prompt == "x"
    assert req.generation_params["temperature"] == 0.2

    resp = Response(conversation=[{"role": "assistant", "content": "hi"}], performance={})
    assert last_assistant_message(resp.conversation) == "hi"


def test_last_assistant_message_empty_and_none():
    assert last_assistant_message([]) == ""
    assert last_assistant_message([{"role": "assistant", "content": None}]) == ""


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
