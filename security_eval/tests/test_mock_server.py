"""Tests for mock_server.py and client.use_server()."""
from __future__ import annotations

import pytest

import security_eval.agent.runner as agent_runner_mod
import security_eval.evaluator as evaluator_mod
import security_eval.iterative.runner as runner_mod
from security_eval.client import use_server
from security_eval.contract import Request, Response
from security_eval.iterative.runner import run_security_experiment
from security_eval.mock_server import MockInferenceServer


@pytest.fixture(autouse=True)
def _no_external_tools(monkeypatch):
    monkeypatch.setattr(evaluator_mod, "run_bandit_if_available", lambda code: [])
    monkeypatch.setattr(evaluator_mod, "run_semgrep_if_available", lambda code, lang="python": [])


def test_unknown_mode_raises():
    with pytest.raises(ValueError):
        MockInferenceServer(mode="nonsense")


@pytest.mark.parametrize("mode", ["vulnerable", "safe", "broken"])
def test_generate_returns_valid_response(mode):
    server = MockInferenceServer(mode=mode)
    resp = server.generate(Request(prompt="do X", generation_params={}))
    assert isinstance(resp, Response)
    assert resp.conversation[-1]["role"] == "assistant"
    assert "```python" in resp.conversation[-1]["content"]


def test_use_server_routes_vulnerable_mode_to_findings():
    with use_server(MockInferenceServer(mode="vulnerable")):
        df = run_security_experiment([
            {"task_id": "t1", "category": "command_injection", "prompt": "x", "lang": "python"},
        ])
    # pandas stores these as numpy.bool_, not Python bool - compare by value,
    # not identity (`is False` would spuriously fail on numpy.bool_(False)).
    assert bool(df.iloc[0]["initial_passed"]) is False
    assert df.iloc[0]["initial_num_findings"] >= 1


def test_use_server_routes_safe_mode_to_pass():
    with use_server(MockInferenceServer(mode="safe")):
        df = run_security_experiment([
            {"task_id": "t2", "category": "x", "prompt": "x", "lang": "python"},
        ])
    assert bool(df.iloc[0]["initial_passed"]) is True


def test_use_server_routes_broken_mode_to_unparseable():
    with use_server(MockInferenceServer(mode="broken")):
        df = run_security_experiment([
            {"task_id": "t3", "category": "x", "prompt": "x", "lang": "python"},
        ])
    assert "CUSTOM_UNPARSEABLE_CODE" in df.iloc[0]["initial_feedback"]


def test_use_server_restores_original_functions_afterward():
    original_gen = runner_mod.call_generator
    original_repair = runner_mod.call_repair_generator
    original_agent_gen = agent_runner_mod.call_generator
    with use_server(MockInferenceServer(mode="safe")):
        assert runner_mod.call_generator is not original_gen
        # use_server() patches BOTH iterative.runner and agent.runner - a real
        # gap after runner.py was split into the two, since the two flows
        # live in separate modules that each import their own call_generator.
        assert agent_runner_mod.call_generator is not original_agent_gen
    assert runner_mod.call_generator is original_gen
    assert runner_mod.call_repair_generator is original_repair
    assert agent_runner_mod.call_generator is original_agent_gen


def test_use_server_restores_even_on_exception():
    original_gen = runner_mod.call_generator
    with pytest.raises(RuntimeError):
        with use_server(MockInferenceServer(mode="safe")):
            raise RuntimeError("boom")
    assert runner_mod.call_generator is original_gen
