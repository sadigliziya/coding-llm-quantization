"""Tests for plotting.py - pure functions over already-computed DataFrames,
no server/model dependency."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")  # headless test environment, no display needed

import json

import pandas as pd
import pytest

from security_eval.plotting import (
    _match_by_source_index,
    plot_agent_dataset_repair_comparison,
    plot_agent_manual_comparison,
    plot_comparison,
    plot_cross_model_no_tools_ablation,
    plot_cross_model_pass_rate,
    plot_cross_model_tool_use,
    plot_findings_by_category,
    plot_findings_by_tool,
)


def _manual_df():
    return pd.DataFrame([
        {"category": "eval", "initial_num_findings": 2, "final_num_findings": 0,
         "initial_passed": False, "final_passed": True},
        {"category": "shell", "initial_num_findings": 1, "final_num_findings": 1,
         "initial_passed": False, "final_passed": False},
    ])


def _benchmark_df():
    return pd.DataFrame([
        {"category": "sql", "initial_num_findings": 3, "final_num_findings": 2,
         "initial_passed": False, "final_passed": False},
    ])


def test_plot_findings_by_category_returns_figure():
    fig = plot_findings_by_category(_manual_df())
    assert fig is not None
    assert len(fig.axes) == 1


def test_plot_findings_by_category_handles_empty_dataframe():
    empty = pd.DataFrame(columns=["category", "initial_num_findings", "final_num_findings"])
    fig = plot_findings_by_category(empty)
    assert fig is not None


def test_plot_findings_by_category_saves_file(tmp_path):
    out = tmp_path / "plot.png"
    plot_findings_by_category(_manual_df(), save_path=str(out))
    assert out.exists()
    assert out.stat().st_size > 0


def test_plot_findings_by_category_custom_colors_do_not_error():
    fig = plot_findings_by_category(_manual_df(), colors={"initial": "red", "final": "green"})
    assert fig is not None


def test_plot_findings_by_category_label_appears_in_title():
    fig = plot_findings_by_category(_benchmark_df(), label="Benchmark")
    assert "Benchmark" in fig.axes[0].get_title()


def test_plot_findings_by_category_no_label_omits_parentheses():
    fig = plot_findings_by_category(_manual_df())
    assert "(" not in fig.axes[0].get_title()


def test_plot_findings_by_category_groups_repeated_categories():
    # Regression test: most CyberNative C++ samples normalize to the same
    # "buffer_overflow" category. Before the fix, plot_findings_by_category()
    # plotted one bar per ROW, so a category repeated 9 times drew the same
    # x-axis label 9 times instead of one aggregated bar.
    df = pd.DataFrame([
        {"category": "buffer_overflow", "initial_num_findings": 1, "final_num_findings": 1},
        {"category": "buffer_overflow", "initial_num_findings": 3, "final_num_findings": 1},
        {"category": "buffer_overflow", "initial_num_findings": 2, "final_num_findings": 1},
        {"category": "other", "initial_num_findings": 5, "final_num_findings": 5},
    ])
    fig = plot_findings_by_category(df)
    ax = fig.axes[0]
    tick_labels = [t.get_text() for t in ax.get_xticklabels()]
    assert tick_labels == ["buffer_overflow", "other"]


def test_plot_findings_by_category_bar_height_is_mean_of_duplicates():
    df = pd.DataFrame([
        {"category": "buffer_overflow", "initial_num_findings": 1, "final_num_findings": 0},
        {"category": "buffer_overflow", "initial_num_findings": 3, "final_num_findings": 2},
    ])
    fig = plot_findings_by_category(df)
    ax = fig.axes[0]
    # Two bar containers (initial, after repair), one bar each (one category).
    initial_bar, after_bar = ax.containers
    assert initial_bar[0].get_height() == 2.0  # mean(1, 3)
    assert after_bar[0].get_height() == 1.0    # mean(0, 2)


def _tool_df():
    def findings(*check_ids):
        return json.dumps([{"check_id": cid, "severity": "HIGH", "message": "x"} for cid in check_ids])

    return pd.DataFrame([
        {
            "initial_raw_findings_json": findings("CUSTOM_EVAL", "BANDIT_B307", "SEMGREP_EVAL-DETECTED"),
            "final_raw_findings_json": findings("CUSTOM_EVAL"),
        },
        {
            "initial_raw_findings_json": findings("BANDIT_B602"),
            "final_raw_findings_json": findings(),
        },
    ])


def test_plot_findings_by_tool_counts_raw_findings_per_tool():
    fig = plot_findings_by_tool(_tool_df())
    ax = fig.axes[0]
    tools = [t.get_text() for t in ax.get_xticklabels()]
    assert tools == ["Custom Checks", "Bandit", "Semgrep", "cppcheck", "dlint", "flawfinder"]

    initial_bar, after_bar = ax.containers
    heights = dict(zip(tools, (b.get_height() for b in initial_bar)))
    assert heights == {"Custom Checks": 1, "Bandit": 2, "Semgrep": 1, "cppcheck": 0, "dlint": 0, "flawfinder": 0}

    after_heights = dict(zip(tools, (b.get_height() for b in after_bar)))
    assert after_heights == {"Custom Checks": 1, "Bandit": 0, "Semgrep": 0, "cppcheck": 0, "dlint": 0, "flawfinder": 0}


def test_plot_findings_by_tool_counts_cppcheck_dlint_flawfinder():
    # Regression test for the CPPCHECK/DLINT/FLAWFINDER prefixes silently
    # falling through _count_findings_by_tool()'s "if tool:" check.
    def findings(*check_ids):
        return json.dumps([{"check_id": cid, "severity": "HIGH", "message": "x"} for cid in check_ids])

    df = pd.DataFrame([{
        "initial_raw_findings_json": findings("CPPCHECK_nullPointer", "DLINT_DUO104", "FLAWFINDER_gets"),
        "final_raw_findings_json": findings(),
    }])
    fig = plot_findings_by_tool(df)
    ax = fig.axes[0]
    tools = [t.get_text() for t in ax.get_xticklabels()]
    initial_bar = ax.containers[0]
    heights = dict(zip(tools, (b.get_height() for b in initial_bar)))
    assert heights["cppcheck"] == 1
    assert heights["dlint"] == 1
    assert heights["flawfinder"] == 1


def test_plot_findings_by_tool_counts_multiple_tools_on_the_same_vulnerability():
    # A single eval() call flagged by all three layers at once must count
    # once per tool here, unlike the deduplicated category plot.
    df = _tool_df()
    fig = plot_findings_by_tool(df)
    ax = fig.axes[0]
    initial_bar = ax.containers[0]
    assert sum(b.get_height() for b in initial_bar) == 4  # 3 (row 1) + 1 (row 2)


def test_plot_findings_by_tool_handles_missing_json_gracefully():
    df = pd.DataFrame([{"initial_raw_findings_json": None, "final_raw_findings_json": None}])
    fig = plot_findings_by_tool(df)
    assert fig is not None


def test_plot_findings_by_tool_label_in_title():
    fig = plot_findings_by_tool(_tool_df(), label="Benchmark (C++)")
    assert "Benchmark (C++)" in fig.axes[0].get_title()


def test_plot_findings_by_tool_saves_file(tmp_path):
    out = tmp_path / "tool_plot.png"
    plot_findings_by_tool(_tool_df(), save_path=str(out))
    assert out.exists()
    assert out.stat().st_size > 0


def test_plot_comparison_returns_figure_with_two_panels():
    fig = plot_comparison(_manual_df(), _benchmark_df())
    assert len(fig.axes) == 2


def test_plot_comparison_saves_file(tmp_path):
    out = tmp_path / "comparison.png"
    plot_comparison(_manual_df(), _benchmark_df(), save_path=str(out))
    assert out.exists()
    assert out.stat().st_size > 0


# --- plot_agent_manual_comparison / plot_agent_dataset_repair_comparison:
# iterative repair loop vs. tool-calling agent, Mode A and Mode B ---
def _iterative_loop_df():
    return pd.DataFrame([
        {"final_passed": True, "model_calls_total": 2},
        {"final_passed": False, "model_calls_total": 4},
    ])


def _tool_calling_agent_df():
    return pd.DataFrame([
        {"final_passed": True, "model_calls_total": 2},
        {"final_passed": True, "model_calls_total": 1},
    ])


def test_plot_agent_manual_comparison_returns_figure_with_two_panels():
    fig = plot_agent_manual_comparison(_iterative_loop_df(), _tool_calling_agent_df())
    assert len(fig.axes) == 2


def test_plot_agent_manual_comparison_has_regression_protection_caption():
    fig = plot_agent_manual_comparison(_iterative_loop_df(), _tool_calling_agent_df())
    caption_texts = [t.get_text() for t in fig.texts]
    assert any("regression protection" in t for t in caption_texts)


def test_plot_agent_manual_comparison_pass_rate_bars_match_means():
    fig = plot_agent_manual_comparison(_iterative_loop_df(), _tool_calling_agent_df())
    pass_rate_ax = fig.axes[0]
    heights = [bar.get_height() for bar in pass_rate_ax.patches]
    assert heights == pytest.approx([0.5, 1.0])


def test_plot_agent_manual_comparison_generation_cost_bars_match_means():
    fig = plot_agent_manual_comparison(_iterative_loop_df(), _tool_calling_agent_df())
    cost_ax = fig.axes[1]
    heights = [bar.get_height() for bar in cost_ax.patches]
    # Iterative: mean(2, 4) = 3.0; Agent: mean(2, 1) = 1.5 - both read from
    # the shared model_calls_total column now (see I10).
    assert heights == pytest.approx([3.0, 1.5])


def test_plot_agent_manual_comparison_saves_file(tmp_path):
    out = tmp_path / "agent_manual_comparison.png"
    plot_agent_manual_comparison(_iterative_loop_df(), _tool_calling_agent_df(), save_path=str(out))
    assert out.exists()
    assert out.stat().st_size > 0


# --- Mode B: dataset-repair comparison (sample-matched via source_index) ---
def _iterative_repair_df():
    return pd.DataFrame([
        {"final_passed": True, "model_calls_total": 1},
        {"final_passed": False, "model_calls_total": 3},
        {"final_passed": True, "model_calls_total": 0},
    ])


def _agent_repair_df():
    return pd.DataFrame([
        {"final_passed": True, "model_calls_total": 2},
        {"final_passed": False, "model_calls_total": 3},
        {"final_passed": False, "model_calls_total": 1},
    ])


def test_plot_agent_dataset_repair_comparison_returns_figure_with_two_panels():
    fig = plot_agent_dataset_repair_comparison(_iterative_repair_df(), _agent_repair_df())
    assert len(fig.axes) == 2


def test_plot_agent_dataset_repair_comparison_pass_rate_bars_match_means():
    fig = plot_agent_dataset_repair_comparison(_iterative_repair_df(), _agent_repair_df())
    heights = [bar.get_height() for bar in fig.axes[0].patches]
    # iterative mean(True, False, True) = 2/3; agent mean(True, False, False) = 1/3
    assert heights == pytest.approx([2 / 3, 1 / 3])


def test_plot_agent_dataset_repair_comparison_handles_empty_df():
    fig = plot_agent_dataset_repair_comparison(_iterative_repair_df(), pd.DataFrame())
    heights = [bar.get_height() for bar in fig.axes[0].patches]
    assert heights == pytest.approx([2 / 3, 0.0])


def test_plot_agent_dataset_repair_comparison_saves_file(tmp_path):
    out = tmp_path / "agent_dataset_repair_comparison.png"
    plot_agent_dataset_repair_comparison(_iterative_repair_df(), _agent_repair_df(), save_path=str(out))
    assert out.exists()
    assert out.stat().st_size > 0


# --- _match_by_source_index: matched-N pairing when the agent timed out on some samples ---
def _iterative_with_source_index():
    # 4 samples: source_index 10 (pass), 20 (fail), 30 (pass), 40 (pass).
    return pd.DataFrame([
        {"source_index": 10, "final_passed": True, "model_calls_total": 1},
        {"source_index": 20, "final_passed": False, "model_calls_total": 3},
        {"source_index": 30, "final_passed": True, "model_calls_total": 2},
        {"source_index": 40, "final_passed": True, "model_calls_total": 1},
    ])


def _agent_with_timeout_row():
    # Only completed 10 and 20 (both pass); 30 timed out (NaN source_index,
    # matching run_task_guarded()'s fallback row shape); 40 never attempted.
    return pd.DataFrame([
        {"source_index": 10.0, "final_passed": True, "model_calls_total": 2},
        {"source_index": 20.0, "final_passed": True, "model_calls_total": 1},
        {"source_index": float("nan"), "final_passed": None, "model_calls_total": None},
    ])


def test_match_by_source_index_restricts_iterative_to_agents_completed_samples():
    matched = _match_by_source_index(_iterative_with_source_index(), _agent_with_timeout_row())
    assert sorted(matched["source_index"].tolist()) == [10, 20]


def test_match_by_source_index_handles_float_vs_int_dtype():
    # agent_df's source_index is float64 (NaN forces the column to float);
    # iterative_df's is a clean int column - must still match correctly.
    matched = _match_by_source_index(_iterative_with_source_index(), _agent_with_timeout_row())
    assert len(matched) == 2


def test_match_by_source_index_falls_back_when_column_missing():
    # No source_index column at all (e.g. Mode A, or an older CSV) - return
    # iterative_df unchanged rather than dropping everything.
    it = _iterative_repair_df()
    matched = _match_by_source_index(it, _agent_repair_df())
    pd.testing.assert_frame_equal(matched, it)


def test_match_by_source_index_falls_back_when_agent_has_no_valid_indices():
    it = _iterative_with_source_index()
    all_nan_agent = pd.DataFrame([{"source_index": float("nan"), "final_passed": None}])
    matched = _match_by_source_index(it, all_nan_agent)
    pd.testing.assert_frame_equal(matched, it)


def test_plot_agent_dataset_repair_comparison_uses_matched_n_not_full_iterative_sample():
    # Without matching, iterative's pass rate would be mean(True, False,
    # True, True) = 3/4 over all 4 samples. Matched to the agent's 2
    # completed samples (10, 20: True, False on the iterative side), it must
    # be mean(True, False) = 1/2 instead - proves the fix actually changes
    # the plotted number, not just filters silently to the same result.
    fig = plot_agent_dataset_repair_comparison(_iterative_with_source_index(), _agent_with_timeout_row())
    heights = [bar.get_height() for bar in fig.axes[0].patches]
    # iterative (matched to source_index 10,20): mean(True, False) = 0.5
    # agent (its own 2 completed rows, both True; NaN row excluded from mean): 1.0
    assert heights == pytest.approx([0.5, 1.0])


# --- Cross-model plots ---

def _pass_rate_df():
    return pd.DataFrame([
        {"model": "7B int4",  "pipeline": "Iterative", "track": "Mode A", "pass_rate": 0.83, "n": 12},
        {"model": "7B int4",  "pipeline": "Agent",      "track": "Mode A", "pass_rate": 0.58, "n": 12},
        {"model": "32B int4", "pipeline": "Iterative",  "track": "Mode A", "pass_rate": 0.83, "n": 12},
        {"model": "32B int4", "pipeline": "Agent",       "track": "Mode A", "pass_rate": 0.58, "n": 12},
    ])


def test_plot_cross_model_pass_rate_returns_figure_with_one_axis_per_pipeline():
    fig = plot_cross_model_pass_rate(_pass_rate_df())
    assert len(fig.axes) == 2


def test_plot_cross_model_pass_rate_saves_file(tmp_path):
    out = tmp_path / "plot.png"
    plot_cross_model_pass_rate(_pass_rate_df(), save_path=str(out))
    assert out.exists()
    assert out.stat().st_size > 0


def test_plot_cross_model_pass_rate_handles_single_pipeline():
    only_iterative = _pass_rate_df()[lambda d: d["pipeline"] == "Iterative"]
    fig = plot_cross_model_pass_rate(only_iterative)
    assert len(fig.axes) == 1


def _tool_use_df():
    return pd.DataFrame([
        {"model": "7B int4",  "track": "Mode B-py",  "tool_calls_mean": 0.69, "called_required_tool_rate": 0.69},
        {"model": "7B int4",  "track": "Mode B-cpp", "tool_calls_mean": 0.90, "called_required_tool_rate": 0.90},
        {"model": "32B int4", "track": "Mode B-py",  "tool_calls_mean": 1.00, "called_required_tool_rate": 1.00},
        {"model": "32B int4", "track": "Mode B-cpp", "tool_calls_mean": 1.00, "called_required_tool_rate": 1.00},
    ])


def test_plot_cross_model_tool_use_returns_two_panel_figure():
    fig = plot_cross_model_tool_use(_tool_use_df())
    assert len(fig.axes) == 2


def test_plot_cross_model_tool_use_saves_file(tmp_path):
    out = tmp_path / "plot.png"
    plot_cross_model_tool_use(_tool_use_df(), save_path=str(out))
    assert out.exists()
    assert out.stat().st_size > 0


def _no_tools_ablation_df():
    return pd.DataFrame([
        {"model": "7B int4",  "track": "Mode B-py", "condition": "With tools", "pass_rate": 0.15},
        {"model": "7B int4",  "track": "Mode B-py", "condition": "No tools",   "pass_rate": 0.23},
        {"model": "32B int4", "track": "Mode B-py", "condition": "With tools", "pass_rate": 1.00},
        {"model": "32B int4", "track": "Mode B-py", "condition": "No tools",   "pass_rate": 0.69},
    ])


def test_plot_cross_model_no_tools_ablation_returns_one_axis_per_track():
    fig = plot_cross_model_no_tools_ablation(_no_tools_ablation_df())
    assert len(fig.axes) == 1  # only "Mode B-py" present in the fixture


def test_plot_cross_model_no_tools_ablation_bar_heights_match_input():
    fig = plot_cross_model_no_tools_ablation(_no_tools_ablation_df())
    heights = sorted(bar.get_height() for bar in fig.axes[0].patches)
    assert heights == pytest.approx(sorted([0.15, 0.23, 1.00, 0.69]))


def test_plot_cross_model_no_tools_ablation_saves_file(tmp_path):
    out = tmp_path / "plot.png"
    plot_cross_model_no_tools_ablation(_no_tools_ablation_df(), save_path=str(out))
    assert out.exists()
    assert out.stat().st_size > 0
