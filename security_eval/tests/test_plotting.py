"""Tests for plotting.py - pure functions over already-computed DataFrames,
no server/model dependency."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")  # headless test environment, no display needed

import json

import pandas as pd
import pytest

from security_eval.plotting import (
    plot_agent_comparison,
    plot_comparison,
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


# --- plot_agent_comparison: iterative repair loop vs. tool-calling agent ---
def _iterative_loop_df():
    return pd.DataFrame([
        {"final_passed": True, "repair_attempts": 1},
        {"final_passed": False, "repair_attempts": 3},
    ])


def _tool_calling_agent_df():
    return pd.DataFrame([
        {"final_passed": True, "model_calls": 2},
        {"final_passed": True, "model_calls": 1},
    ])


def test_plot_agent_comparison_returns_figure_with_two_panels():
    fig = plot_agent_comparison(_iterative_loop_df(), _tool_calling_agent_df())
    assert len(fig.axes) == 2


def test_plot_agent_comparison_has_regression_protection_caption():
    fig = plot_agent_comparison(_iterative_loop_df(), _tool_calling_agent_df())
    caption_texts = [t.get_text() for t in fig.texts]
    assert any("regression protection" in t for t in caption_texts)


def test_plot_agent_comparison_pass_rate_bars_match_means():
    fig = plot_agent_comparison(_iterative_loop_df(), _tool_calling_agent_df())
    pass_rate_ax = fig.axes[0]
    heights = [bar.get_height() for bar in pass_rate_ax.patches]
    assert heights == pytest.approx([0.5, 1.0])


def test_plot_agent_comparison_generation_cost_bars_match_means():
    fig = plot_agent_comparison(_iterative_loop_df(), _tool_calling_agent_df())
    cost_ax = fig.axes[1]
    heights = [bar.get_height() for bar in cost_ax.patches]
    # Iterative: mean(1 + repair_attempts) = mean(2, 4) = 3.0; Agent: mean(2, 1) = 1.5.
    assert heights == pytest.approx([3.0, 1.5])


def test_plot_agent_comparison_saves_file(tmp_path):
    out = tmp_path / "agent_comparison.png"
    plot_agent_comparison(_iterative_loop_df(), _tool_calling_agent_df(), save_path=str(out))
    assert out.exists()
    assert out.stat().st_size > 0


# --- Optional third bar group for the dataset-derived agent benchmark ---
def _tool_calling_agent_benchmark_df():
    return pd.DataFrame([
        {"final_passed": True, "model_calls": 2},
        {"final_passed": False, "model_calls": 3},
        {"final_passed": False, "model_calls": 1},
    ])


def test_plot_agent_comparison_without_benchmark_df_still_has_two_bars():
    fig = plot_agent_comparison(_iterative_loop_df(), _tool_calling_agent_df())
    assert len(fig.axes[0].patches) == 2


def test_plot_agent_comparison_with_benchmark_df_adds_a_third_bar():
    fig = plot_agent_comparison(
        _iterative_loop_df(), _tool_calling_agent_df(), _tool_calling_agent_benchmark_df(),
    )
    pass_rate_ax = fig.axes[0]
    assert len(pass_rate_ax.patches) == 3
    heights = [bar.get_height() for bar in pass_rate_ax.patches]
    # benchmark mean(True, False, False) = 1/3
    assert heights == pytest.approx([0.5, 1.0, 1 / 3])


def test_plot_agent_comparison_ignores_empty_benchmark_df():
    fig = plot_agent_comparison(
        _iterative_loop_df(), _tool_calling_agent_df(), pd.DataFrame(),
    )
    assert len(fig.axes[0].patches) == 2
