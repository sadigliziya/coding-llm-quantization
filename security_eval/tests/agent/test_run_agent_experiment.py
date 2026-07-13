"""Tests for agent/run_agent_experiment.py's pure helper logic (warn on a
model mismatch between the iterative-loop and tool-calling-agent runs being
compared). The rest of the script is a live-server-dependent orchestration
script, like iterative/demo_client.py/iterative/run_all_experiments.py - not
unit tested."""
from __future__ import annotations

import pandas as pd
import pytest

import security_eval.agent.run_agent_experiment as ragent
from security_eval.config import CONFIG


def _iterative_df(model_id: str) -> pd.DataFrame:
    return pd.DataFrame([{"task_id": "sec_001", "final_passed": True, "model_id": model_id}])


def test_warns_on_model_mismatch(monkeypatch, capsys):
    ragent.SERVER_MODEL_IDS.clear()
    ragent.SERVER_MODEL_IDS[CONFIG["server_url"]] = "Qwen/Qwen2.5-1.5B-Instruct"

    ragent._warn_if_model_mismatch(_iterative_df("HuggingFaceTB/SmolLM2-135M-Instruct"))

    out = capsys.readouterr().out
    assert "WARNING" in out
    assert "SmolLM2-135M-Instruct" in out
    assert "Qwen2.5-1.5B-Instruct" in out


def test_strict_mode_raises_on_model_mismatch():
    ragent.SERVER_MODEL_IDS.clear()
    ragent.SERVER_MODEL_IDS[CONFIG["server_url"]] = "Qwen/Qwen2.5-1.5B-Instruct"

    with pytest.raises(RuntimeError, match="SmolLM2-135M-Instruct"):
        ragent._warn_if_model_mismatch(
            _iterative_df("HuggingFaceTB/SmolLM2-135M-Instruct"), strict=True,
        )


def test_strict_mode_is_silent_when_models_match():
    ragent.SERVER_MODEL_IDS.clear()
    ragent.SERVER_MODEL_IDS[CONFIG["server_url"]] = "Qwen/Qwen2.5-1.5B-Instruct"

    # Must not raise.
    ragent._warn_if_model_mismatch(_iterative_df("Qwen/Qwen2.5-1.5B-Instruct"), strict=True)


def test_non_strict_mode_still_only_warns_by_default(capsys):
    ragent.SERVER_MODEL_IDS.clear()
    ragent.SERVER_MODEL_IDS[CONFIG["server_url"]] = "Qwen/Qwen2.5-1.5B-Instruct"

    ragent._warn_if_model_mismatch(_iterative_df("HuggingFaceTB/SmolLM2-135M-Instruct"))  # strict not passed

    assert "WARNING" in capsys.readouterr().out


def test_silent_when_models_match(capsys):
    ragent.SERVER_MODEL_IDS.clear()
    ragent.SERVER_MODEL_IDS[CONFIG["server_url"]] = "Qwen/Qwen2.5-1.5B-Instruct"

    ragent._warn_if_model_mismatch(_iterative_df("Qwen/Qwen2.5-1.5B-Instruct"))

    assert capsys.readouterr().out == ""


def test_silent_when_iterative_df_empty(capsys):
    ragent.SERVER_MODEL_IDS.clear()
    ragent.SERVER_MODEL_IDS[CONFIG["server_url"]] = "Qwen/Qwen2.5-1.5B-Instruct"

    ragent._warn_if_model_mismatch(pd.DataFrame())

    assert capsys.readouterr().out == ""


def test_silent_when_agent_model_unknown(capsys):
    # SERVER_MODEL_IDS not populated (e.g. wait_until_server_ready() mocked
    # away in a test) - nothing to compare against, so stay silent rather
    # than false-alarming.
    ragent.SERVER_MODEL_IDS.clear()

    ragent._warn_if_model_mismatch(_iterative_df("Qwen/Qwen2.5-1.5B-Instruct"))

    assert capsys.readouterr().out == ""


# --- main(): dataset-derived agent tasks section ---
class _FakeDataset:
    def __init__(self, rows):
        self._rows = list(rows)

    def __len__(self):
        return len(self._rows)

    def __getitem__(self, i):
        return self._rows[i]

    def filter(self, fn):
        return _FakeDataset([r for r in self._rows if fn(r)])


# rejected triggers CUSTOM_EVAL (-> "eval_usage", one of the 6
# check_security-detectable categories); chosen triggers nothing - eligible
# under the Custom-Checks-only calibration gate.
_ELIGIBLE_SAMPLE = {
    "lang": "python", "vulnerability": "eval injection",
    "question": "evaluate an expression",
    "chosen": "import ast\nast.literal_eval(s)\n",
    "rejected": "eval(s)\n",
}


def test_main_runs_dataset_derived_section_without_a_live_server(monkeypatch, tmp_path):
    monkeypatch.setattr(ragent, "wait_until_server_ready", lambda *a, **k: None)
    monkeypatch.setattr(ragent, "load_benchmark_dataset", lambda: _FakeDataset([_ELIGIBLE_SAMPLE] * 3))
    monkeypatch.setattr(ragent, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(ragent, "PLOTS_DIR", tmp_path / "plots")
    # ITERATIVE_RESULTS_DIR is a separate constant from RESULTS_DIR, since
    # iterative/agent results live in separate directories - must be mocked
    # too (to a dir with no results_security.csv in it) so this test
    # deterministically hits the "no results found" early return, instead of
    # accidentally reading the real, committed iterative CSV.
    monkeypatch.setattr(ragent, "ITERATIVE_RESULTS_DIR", tmp_path / "iterative_results")

    import security_eval.agent.runner as runner_mod

    def fake_call_generator(request, expected_tools=None):
        return {
            "conversation": [{"role": "assistant", "content": "def f(s):\n    import ast\n    return ast.literal_eval(s)\n"}],
            "performance": {"latency_seconds": 0.1, "model_calls": 1, "tool_calls": 0},
        }

    monkeypatch.setattr(runner_mod, "call_generator", fake_call_generator)

    ragent.main()

    agent_benchmark_csv = tmp_path / "results" / "results_security_agent_benchmark.csv"
    assert agent_benchmark_csv.exists()
    saved = pd.read_csv(agent_benchmark_csv)
    assert len(saved) > 0
    assert "final_passed" in saved.columns


def test_dataset_section_scans_the_full_pool_not_just_a_small_default(monkeypatch, tmp_path):
    # select_calibrated_benchmark_samples()'s default max_scan (a small
    # multiple of n) is too small once allowed_categories restricts the pool
    # to one category out of many rows. Verifies main() passes an explicit,
    # full-pool max_scan rather than relying on the default.
    monkeypatch.setattr(ragent, "wait_until_server_ready", lambda *a, **k: None)
    dataset = _FakeDataset([_ELIGIBLE_SAMPLE] * 50)
    monkeypatch.setattr(ragent, "load_benchmark_dataset", lambda: dataset)
    monkeypatch.setattr(ragent, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(ragent, "PLOTS_DIR", tmp_path / "plots")
    monkeypatch.setattr(ragent, "ITERATIVE_RESULTS_DIR", tmp_path / "iterative_results")

    import security_eval.agent.runner as runner_mod

    monkeypatch.setattr(runner_mod, "call_generator", lambda request, expected_tools=None: {
        "conversation": [{"role": "assistant", "content": "def f(s):\n    import ast\n    return ast.literal_eval(s)\n"}],
        "performance": {"latency_seconds": 0.1, "model_calls": 1, "tool_calls": 0},
    })

    seen = {}
    original = ragent.select_calibrated_benchmark_samples

    def spy(dataset_arg, n, seed, **kwargs):
        seen["max_scan"] = kwargs.get("max_scan")
        return original(dataset_arg, n, seed, **kwargs)

    monkeypatch.setattr(ragent, "select_calibrated_benchmark_samples", spy)

    ragent.main()

    assert seen["max_scan"] == len(dataset.filter(lambda x: x["lang"] == "python"))


def test_reads_iterative_results_from_sibling_iterative_directory(monkeypatch, tmp_path):
    # The iterative loop's results live under security_eval/iterative/
    # results/, not this script's own RESULTS_DIR - confirms main() actually
    # looks there instead of silently skipping the comparison plot.
    monkeypatch.setattr(ragent, "wait_until_server_ready", lambda *a, **k: None)
    monkeypatch.setattr(ragent, "load_benchmark_dataset", lambda: _FakeDataset([_ELIGIBLE_SAMPLE] * 3))
    monkeypatch.setattr(ragent, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(ragent, "PLOTS_DIR", tmp_path / "plots")

    iterative_dir = tmp_path / "iterative_results"
    iterative_dir.mkdir()
    pd.DataFrame([{"task_id": "sec_001", "final_passed": True, "repair_attempts": 0, "model_id": "m"}]).to_csv(
        iterative_dir / "results_security.csv", index=False,
    )
    monkeypatch.setattr(ragent, "ITERATIVE_RESULTS_DIR", iterative_dir)

    import security_eval.agent.runner as runner_mod

    monkeypatch.setattr(runner_mod, "call_generator", lambda request, expected_tools=None: {
        "conversation": [{"role": "assistant", "content": "def f(s):\n    import ast\n    return ast.literal_eval(s)\n"}],
        "performance": {"latency_seconds": 0.1, "model_calls": 1, "tool_calls": 0},
    })

    ragent.main()

    assert (tmp_path / "plots" / "security_agent_comparison_plot.png").exists()
