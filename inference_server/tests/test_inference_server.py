"""End-to-end tests for the inference server over HTTP.

Grouped into:
  * health / readiness,
  * valid /generate requests and the shape + sanity of their responses,
  * invalid requests that must be rejected with a 4xx before touching the model.

All tests share one session-scoped server (see conftest.py).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest
import requests

from .conftest import DEVICE, DTYPE, MODEL_ID, REQUEST_TIMEOUT_S


def _generate(server_url: str, body: dict) -> requests.Response:
    return requests.post(
        f"{server_url}/generate", json=body, timeout=REQUEST_TIMEOUT_S
    )


# ---------------------------------------------------------------------------
# Health / readiness
# ---------------------------------------------------------------------------


def test_health_reports_ready(server_url: str) -> None:
    resp = requests.get(f"{server_url}/health", timeout=10)
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ready"
    assert body["model_loaded"] is True
    assert body["model_id"] == MODEL_ID


# ---------------------------------------------------------------------------
# Valid /generate requests
# ---------------------------------------------------------------------------


def test_generate_minimal_valid_request(server_url: str) -> None:
    """A minimal valid request returns a well-formed conversation + metrics."""
    resp = _generate(
        server_url,
        {"prompt": "Write a Python function that adds two numbers.",
         "generation_params": {"max_new_tokens": 16}},
    )
    assert resp.status_code == 200
    body = resp.json()

    # configuration is echoed back and matches how we launched the server.
    assert body["configuration"]["model_id"] == MODEL_ID
    assert body["configuration"]["device"] == DEVICE
    assert body["configuration"]["dtype"] == DTYPE

    # conversation: user turn preserved, assistant turn appended.
    conversation = body["conversation"]
    assert [turn["role"] for turn in conversation] == ["user", "assistant"]
    assert conversation[0]["content"] == "Write a Python function that adds two numbers."
    assert isinstance(conversation[-1]["content"], str)

    # performance metrics present and internally consistent.
    perf = body["performance"]
    assert perf["output_tokens"] >= 0
    assert perf["total_generation_time_s"] >= 0
    assert perf["tokens_per_second"] >= 0


def test_generate_respects_token_budget(server_url: str) -> None:
    """The model must not emit more than max_new_tokens new tokens."""
    max_new_tokens = 8
    resp = _generate(
        server_url,
        {"prompt": "Count from one to one hundred.",
         "generation_params": {"max_new_tokens": max_new_tokens}},
    )
    assert resp.status_code == 200
    assert resp.json()["performance"]["output_tokens"] <= max_new_tokens


def test_generate_greedy_is_deterministic(server_url: str) -> None:
    """temperature=0 disables sampling, so identical requests match exactly."""
    body = {"prompt": "Name a primary color.",
            "generation_params": {"max_new_tokens": 16, "temperature": 0}}
    first = _generate(server_url, body)
    second = _generate(server_url, body)
    assert first.status_code == second.status_code == 200
    assert (
        first.json()["conversation"][-1]["content"]
        == second.json()["conversation"][-1]["content"]
    )


def test_generate_accepts_sampling_params(server_url: str) -> None:
    """Optional sampling knobs (temperature/top_p/top_k) are accepted."""
    resp = _generate(
        server_url,
        {"prompt": "Suggest a name for a pet cat.",
         "generation_params": {
             "max_new_tokens": 16,
             "temperature": 0.7,
             "top_p": 0.9,
             "top_k": 50,
         }},
    )
    assert resp.status_code == 200


def test_generate_single_token_budget(server_url: str) -> None:
    """max_new_tokens=1 is a boundary for the "decode only new tokens" slicing.

    Guards against an off-by-one that would decode the prompt or an empty slice.
    """
    resp = _generate(
        server_url,
        {"prompt": "Reply with a single word.",
         "generation_params": {"max_new_tokens": 1}},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["performance"]["output_tokens"] <= 1
    # The user turn must survive untouched and an assistant turn must be appended.
    assert [turn["role"] for turn in body["conversation"]] == ["user", "assistant"]
    assert isinstance(body["conversation"][-1]["content"], str)


def test_concurrent_requests_all_succeed(server_url: str) -> None:
    """Several simultaneous requests are serialized by the lock and all return 200.

    Exercises the generation lock: callers queue rather than contend for the
    model. Each response must still be individually well-formed.
    """
    body = {"prompt": "Say hi.", "generation_params": {"max_new_tokens": 8}}
    n = 4
    with ThreadPoolExecutor(max_workers=n) as pool:
        responses = list(pool.map(lambda _: _generate(server_url, body), range(n)))

    assert [r.status_code for r in responses] == [200] * n
    for r in responses:
        conversation = r.json()["conversation"]
        assert [turn["role"] for turn in conversation] == ["user", "assistant"]


def test_server_survives_a_bad_request(server_url: str) -> None:
    """A rejected request must not take the server down: a valid one still works."""
    bad = _generate(server_url, {"generation_params": {"max_new_tokens": 8}})
    assert bad.status_code == 400
    good = _generate(
        server_url,
        {"prompt": "Say hello.", "generation_params": {"max_new_tokens": 8}},
    )
    assert good.status_code == 200


# ---------------------------------------------------------------------------
# Readiness window: server up but model still loading
# ---------------------------------------------------------------------------


def test_generate_returns_503_while_loading(loading_server_url: str) -> None:
    """Before the model is ready, /health says "loading" and /generate is 503.

    Best-effort: the 135M model can finish loading before the first request
    lands (especially with a warm cache), in which case the window is gone and
    we skip rather than flake. When we do catch it, the contract must hold: the
    request is refused with 503 and never reaches the model.
    """
    health = requests.get(f"{loading_server_url}/health", timeout=10).json()
    if health["status"] != "loading":
        pytest.skip("model became ready before we could observe the loading window")

    assert health["model_loaded"] is False

    resp = _generate(
        loading_server_url,
        {"prompt": "hi", "generation_params": {"max_new_tokens": 8}},
    )
    assert resp.status_code == 503
    assert resp.json()["error"] == "unavailable"


# ---------------------------------------------------------------------------
# Invalid /generate requests -> 400 before the model is touched
# ---------------------------------------------------------------------------
INVALID_BODIES = {
    "missing_generation_params": {"prompt": "hi"},
    "missing_prompt": {"generation_params": {"max_new_tokens": 8}},
    "empty_prompt": {"prompt": "", "generation_params": {"max_new_tokens": 8}},
    "whitespace_prompt": {"prompt": "   ", "generation_params": {"max_new_tokens": 8}},
    "missing_max_new_tokens": {"prompt": "hi", "generation_params": {"temperature": 0.5}},
    "zero_max_new_tokens": {"prompt": "hi", "generation_params": {"max_new_tokens": 0}},
    "negative_max_new_tokens": {"prompt": "hi", "generation_params": {"max_new_tokens": -5}},
    "negative_temperature": {
        "prompt": "hi", "generation_params": {"max_new_tokens": 8, "temperature": -1}},
    "top_p_above_one": {
        "prompt": "hi", "generation_params": {"max_new_tokens": 8, "top_p": 1.5}},
    "top_k_zero": {
        "prompt": "hi", "generation_params": {"max_new_tokens": 8, "top_k": 0}},
    "unknown_top_level_field": {
        "prompt": "hi", "generation_params": {"max_new_tokens": 8}, "bogus": 1},
    "unknown_param_field": {
        "prompt": "hi", "generation_params": {"max_new_tokens": 8, "bogus": 1}},
    "wrong_type_max_new_tokens": {
        "prompt": "hi", "generation_params": {"max_new_tokens": "eight"}},
}


@pytest.mark.parametrize("body", INVALID_BODIES.values(), ids=list(INVALID_BODIES))
def test_generate_rejects_invalid_request(server_url: str, body: dict) -> None:
    resp = _generate(server_url, body)
    assert resp.status_code == 400
    payload = resp.json()
    # The app maps validation failures to a stable, machine-readable body.
    assert payload["error"] == "invalid_request"
    assert isinstance(payload.get("detail"), str) and payload["detail"]


def test_generate_rejects_malformed_json(server_url: str) -> None:
    """A body that isn't valid JSON is rejected with a 4xx, not a crash."""
    resp = requests.post(
        f"{server_url}/generate",
        data="{not valid json",
        headers={"Content-Type": "application/json"},
        timeout=REQUEST_TIMEOUT_S,
    )
    assert 400 <= resp.status_code < 500


def test_unknown_route_is_404(server_url: str) -> None:
    resp = requests.get(f"{server_url}/does-not-exist", timeout=10)
    assert resp.status_code == 404


def test_generate_wrong_method_is_405(server_url: str) -> None:
    resp = requests.get(f"{server_url}/generate", timeout=10)
    assert resp.status_code == 405
