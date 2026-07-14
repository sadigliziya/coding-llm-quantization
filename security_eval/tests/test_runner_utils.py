"""Tests for runner_utils.py's run_task_guarded()."""
from __future__ import annotations

import pytest
import requests

from security_eval import client
from security_eval.runner_utils import run_task_guarded


def test_survives_a_request_exception():
    def task_fn(task):
        raise requests.exceptions.ReadTimeout("timed out")

    result = run_task_guarded(task_fn, {"task_id": "t1", "category": "x"}, {"passed": None})
    assert result["task_id"] == "t1"
    assert result["passed"] is None
    assert "timed out" in result["error"]


def test_survives_a_real_connection_error_through_the_live_client(monkeypatch):
    # Goes through the actual call_generator() -> _call_server() path (not a
    # mocked call_generator), so this exercises client.py's real
    # ConnectionError -> ServerUnreachableError conversion.
    monkeypatch.setattr(
        client.requests, "post",
        lambda *a, **k: (_ for _ in ()).throw(requests.exceptions.ConnectionError("refused")),
    )
    monkeypatch.setitem(client.CONFIG, "server_url", "http://down.test")

    def task_fn(task):
        return client.call_generator({"prompt": "x", "generation_params": {}})

    result = run_task_guarded(task_fn, {"task_id": "t1", "category": "x"}, {"passed": None})
    assert result["task_id"] == "t1"
    assert result["passed"] is None
    assert "not reachable" in result["error"]


def test_does_not_swallow_a_tools_mismatch_runtime_error(monkeypatch):
    # A --tools misconfiguration must abort loudly, not get silently
    # absorbed into a per-task error row like a transient failure would.
    client._VERIFIED_SERVER_TOOLS.clear()

    class _FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "configuration": {"tools": []},
                "conversation": [{"role": "assistant", "content": "code"}],
                "performance": {"total_generation_time_s": 1.0},
            }

    monkeypatch.setattr(client.requests, "post", lambda *a, **k: _FakeResponse())
    monkeypatch.setitem(client.CONFIG, "server_url", "http://mismatch.test")

    def task_fn(task):
        return client.call_generator({"prompt": "x", "generation_params": {}}, expected_tools=["check_security"])

    with pytest.raises(RuntimeError, match="tools=\\[\\]"):
        run_task_guarded(task_fn, {"task_id": "t1", "category": "x"}, {"passed": None})
