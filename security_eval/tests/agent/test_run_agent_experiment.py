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


# --- _warn_if_tool_budget_mismatch (I12) ---
def test_warn_if_tool_budget_mismatch_warns_on_mismatch(capsys, monkeypatch):
    ragent.SERVER_MAX_TOOL_ITERATIONS.clear()
    ragent.SERVER_MAX_TOOL_ITERATIONS[CONFIG["server_url"]] = 5
    monkeypatch.setitem(CONFIG, "max_repair_attempts", 3)

    ragent._warn_if_tool_budget_mismatch()

    out = capsys.readouterr().out
    assert "WARNING" in out
    assert "--max-tool-iterations=5" in out
    assert "max_repair_attempts']=3" in out


def test_warn_if_tool_budget_silent_when_matching(capsys, monkeypatch):
    ragent.SERVER_MAX_TOOL_ITERATIONS.clear()
    ragent.SERVER_MAX_TOOL_ITERATIONS[CONFIG["server_url"]] = 3
    monkeypatch.setitem(CONFIG, "max_repair_attempts", 3)

    ragent._warn_if_tool_budget_mismatch()

    assert capsys.readouterr().out == ""


def test_warn_if_tool_budget_silent_when_server_budget_unknown(capsys, monkeypatch):
    # SERVER_MAX_TOOL_ITERATIONS not populated (e.g. wait_until_server_ready()
    # mocked away, or an older server without max_tool_iterations in /health)
    # - nothing to compare against, stay silent rather than false-alarming.
    ragent.SERVER_MAX_TOOL_ITERATIONS.clear()
    monkeypatch.setitem(CONFIG, "max_repair_attempts", 3)

    ragent._warn_if_tool_budget_mismatch()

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

    ragent.main(argv=[])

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

    # main() now calls select_calibrated_benchmark_samples() three times
    # (check-category Python, verify-category Python, C++) - every one of
    # them must pass the full pool as max_scan, not just the first.
    seen_calls = []
    original = ragent.select_calibrated_benchmark_samples

    def spy(dataset_arg, n, seed, **kwargs):
        seen_calls.append((len(dataset_arg), kwargs.get("max_scan")))
        return original(dataset_arg, n, seed, **kwargs)

    monkeypatch.setattr(ragent, "select_calibrated_benchmark_samples", spy)

    ragent.main(argv=[])

    assert len(seen_calls) == 3
    assert all(dataset_len == max_scan for dataset_len, max_scan in seen_calls)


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
    pd.DataFrame([{"task_id": "sec_001", "final_passed": True, "model_calls_total": 1, "model_id": "m"}]).to_csv(
        iterative_dir / "results_security.csv", index=False,
    )
    monkeypatch.setattr(ragent, "ITERATIVE_RESULTS_DIR", iterative_dir)

    import security_eval.agent.runner as runner_mod

    monkeypatch.setattr(runner_mod, "call_generator", lambda request, expected_tools=None: {
        "conversation": [{"role": "assistant", "content": "def f(s):\n    import ast\n    return ast.literal_eval(s)\n"}],
        "performance": {"latency_seconds": 0.1, "model_calls": 1, "tool_calls": 0},
    })

    ragent.main(argv=[])

    # Mode A plot always runs once results_security.csv exists. Mode B's
    # plot is skipped here (no results_security_dataset_repair.csv in this
    # iterative_dir) - covered separately below.
    assert (tmp_path / "plots" / "agent_manual_comparison_plot.png").exists()
    assert not (tmp_path / "plots" / "agent_dataset_repair_comparison_plot.png").exists()


# --- _read_results_csv / empty-CSV crash regression ---
def test_read_results_csv_returns_empty_df_for_a_file_with_no_header():
    # Reproduces the real crash: run_tool_calling_experiment([]) on 0
    # eligible tasks -> pd.DataFrame([]) has 0 rows AND 0 columns ->
    # to_csv() writes a file with no header line at all -> plain
    # pd.read_csv() raises pandas.errors.EmptyDataError. Must not raise.
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as d:
        empty_path = Path(d) / "empty.csv"
        pd.DataFrame([]).to_csv(empty_path, index=False)
        assert empty_path.stat().st_size <= 2  # confirms the file really is header-less
        df = ragent._read_results_csv(empty_path)
        assert df.empty


def test_read_results_csv_reads_a_normal_file_unchanged():
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "data.csv"
        pd.DataFrame([{"task_id": "t1", "final_passed": True}]).to_csv(path, index=False)
        df = ragent._read_results_csv(path)
        assert list(df["task_id"]) == ["t1"]


def test_main_does_not_crash_on_empty_dataset_repair_cpp_csv(monkeypatch, tmp_path):
    # End-to-end regression for the crash observed in a real run: the C++
    # Mode-B track can legitimately select 0 samples (the CyberNative
    # dataset's C++ split has no shell_command_exec/shell_true-labelled rows
    # - see security/improvement_tickets_phase20.md), producing a header-less
    # results_security_dataset_repair_cpp.csv on the iterative side. main()
    # must skip that plot, not crash the whole run.
    monkeypatch.setattr(ragent, "wait_until_server_ready", lambda *a, **k: None)
    monkeypatch.setattr(ragent, "load_benchmark_dataset", lambda: _FakeDataset([_ELIGIBLE_SAMPLE] * 3))
    monkeypatch.setattr(ragent, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(ragent, "PLOTS_DIR", tmp_path / "plots")

    iterative_dir = tmp_path / "iterative_results"
    iterative_dir.mkdir()
    pd.DataFrame([{"task_id": "sec_001", "final_passed": True, "model_calls_total": 1, "model_id": "m"}]).to_csv(
        iterative_dir / "results_security.csv", index=False,
    )
    pd.DataFrame([]).to_csv(iterative_dir / "results_security_dataset_repair_cpp.csv", index=False)
    monkeypatch.setattr(ragent, "ITERATIVE_RESULTS_DIR", iterative_dir)

    import security_eval.agent.runner as runner_mod

    monkeypatch.setattr(runner_mod, "call_generator", lambda request, expected_tools=None: {
        "conversation": [{"role": "assistant", "content": "def f(s):\n    import ast\n    return ast.literal_eval(s)\n"}],
        "performance": {"latency_seconds": 0.1, "model_calls": 1, "tool_calls": 0},
    })

    ragent.main(argv=[])  # must not raise

    assert (tmp_path / "plots" / "agent_manual_comparison_plot.png").exists()
    assert not (tmp_path / "plots" / "agent_dataset_repair_comparison_cpp_plot.png").exists()
