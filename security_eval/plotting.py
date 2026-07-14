"""
Plotting, decoupled from the experiment run. Pure functions that take an
already-computed DataFrame (e.g. loaded back from a saved results_*.csv) and
optional style parameters, and return a Figure. Changing colors/style is then
just a matter of re-running security/make_plots.py against the saved CSVs -
no server, no model, no re-running the experiment.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import pandas as pd

# check_id prefixes match each wrapper module's own naming (custom_checks.py,
# bandit_check.py, semgrep_check.py, cppcheck_check.py, dlint_check.py,
# flawfinder_check.py), so the tool that produced a finding can be read
# straight off its check_id.
_TOOL_PREFIXES = {
    "CUSTOM": "Custom Checks", "BANDIT": "Bandit", "SEMGREP": "Semgrep",
    "CPPCHECK": "cppcheck", "DLINT": "dlint", "FLAWFINDER": "flawfinder",
}


def _count_findings_by_tool(raw_findings_json_column: pd.Series) -> dict[str, int]:
    counts = {name: 0 for name in _TOOL_PREFIXES.values()}
    for raw in raw_findings_json_column.dropna():
        for finding in json.loads(raw):
            prefix = finding["check_id"].split("_", 1)[0]
            tool = _TOOL_PREFIXES.get(prefix)
            if tool:
                counts[tool] += 1
    return counts


def plot_findings_by_category(df: pd.DataFrame, label: str = "",
                               colors: dict | None = None, save_path: str | None = None):
    """Findings per task category, before vs. after repair."""
    colors = colors or {}
    grouped = df.groupby("category")[["initial_num_findings", "final_num_findings"]].mean()
    categories = grouped.index.tolist()
    x = list(range(len(categories)))

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar([i - 0.2 for i in x], grouped["initial_num_findings"], width=0.4,
           label="Initial findings", color=colors.get("initial"))
    ax.bar([i + 0.2 for i in x], grouped["final_num_findings"], width=0.4,
           label="After repair", color=colors.get("final"))
    ax.set_xticks(x)
    ax.set_xticklabels(categories, rotation=40, ha="right")
    ax.set_ylabel("Number of findings")
    title = "Security Findings Before and After Repair"
    if label:
        title += f" ({label})"
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_findings_by_tool(df: pd.DataFrame, label: str = "",
                           colors: dict | None = None, save_path: str | None = None):
    """How many findings each detection layer contributed, before vs. after repair."""
    colors = colors or {}
    initial_counts = _count_findings_by_tool(df["initial_raw_findings_json"])
    final_counts = _count_findings_by_tool(df["final_raw_findings_json"])
    tools = list(initial_counts.keys())
    x = list(range(len(tools)))

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar([i - 0.2 for i in x], [initial_counts[t] for t in tools], width=0.4,
           label="Initial findings", color=colors.get("initial"))
    ax.bar([i + 0.2 for i in x], [final_counts[t] for t in tools], width=0.4,
           label="After repair", color=colors.get("final"))
    ax.set_xticks(x)
    ax.set_xticklabels(tools)
    ax.set_ylabel("Number of findings (raw, before deduplication)")
    title = "Security Findings by Detection Tool"
    if label:
        title += f" ({label})"
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_comparison(df_manual: pd.DataFrame, df_benchmark: pd.DataFrame,
                     colors: dict | None = None, save_path: str | None = None):
    """Two-panel pass-rate + avg-findings comparison, manual vs. benchmark tasks."""
    colors = colors or {}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    task_sets  = ["Manual (Python)", "Benchmark (Python)"]
    initial_pr = [df_manual["initial_passed"].mean(), df_benchmark["initial_passed"].mean()]
    final_pr   = [df_manual["final_passed"].mean(),   df_benchmark["final_passed"].mean()]
    x = range(len(task_sets))

    axes[0].bar([i - 0.2 for i in x], initial_pr, width=0.4, label="Initial", color=colors.get("initial"))
    axes[0].bar([i + 0.2 for i in x], final_pr,   width=0.4, label="After Repair", color=colors.get("final"))
    axes[0].set_xticks(list(x))
    axes[0].set_xticklabels(task_sets)
    axes[0].set_ylabel("Pass Rate")
    axes[0].set_ylim(0, 1.1)
    axes[0].set_title("Secure Pass Rate: Manual vs. Benchmark")
    axes[0].legend()
    axes[0].set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    for i, (ini, fin) in enumerate(zip(initial_pr, final_pr)):
        axes[0].text(i - 0.2, ini + 0.02, f"{ini:.0%}", ha="center", fontsize=9)
        axes[0].text(i + 0.2, fin + 0.02, f"{fin:.0%}", ha="center", fontsize=9)

    initial_avg = [df_manual["initial_num_findings"].mean(), df_benchmark["initial_num_findings"].mean()]
    final_avg   = [df_manual["final_num_findings"].mean(),   df_benchmark["final_num_findings"].mean()]

    axes[1].bar([i - 0.2 for i in x], initial_avg, width=0.4, label="Initial", color=colors.get("initial"))
    axes[1].bar([i + 0.2 for i in x], final_avg,   width=0.4, label="After Repair", color=colors.get("final"))
    axes[1].set_xticks(list(x))
    axes[1].set_xticklabels(task_sets)
    axes[1].set_ylabel("Avg Number of Findings")
    axes[1].set_title("Avg Security Findings: Manual vs. Benchmark")
    axes[1].legend()
    for i, (ini, fin) in enumerate(zip(initial_avg, final_avg)):
        axes[1].text(i - 0.2, ini + 0.02, f"{ini:.1f}", ha="center", fontsize=9)
        axes[1].text(i + 0.2, fin + 0.02, f"{fin:.1f}", ha="center", fontsize=9)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_agent_comparison(iterative_df: pd.DataFrame, agent_df: pd.DataFrame,
                           agent_benchmark_df: pd.DataFrame | None = None,
                           colors: dict | None = None, save_path: str | None = None):
    """Compares the iterative generate->check->repair loop vs. the tool-calling
    agent. Both start from the same task prompt; the iterative pipeline calls
    detect_security()/verify_security() from outside and builds a repair
    prompt, while the agent calls check_security/verify_security_fix itself
    during generation.

    Left panel: secure pass rate. Right panel: average model generations per
    task (iterative: 1 initial + repair_attempts; agent: model_calls)."""
    colors = colors or {}
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    styles = ["Iterative\nrepair loop", "Tool-calling agent\n(manual tasks)"]
    pass_rates = [iterative_df["final_passed"].mean(), agent_df["final_passed"].mean()]
    iterative_calls = (1 + iterative_df["repair_attempts"]).mean()
    model_calls = [iterative_calls, agent_df["model_calls"].mean()]
    color_keys = ["initial", "final"]

    if agent_benchmark_df is not None and not agent_benchmark_df.empty:
        styles.append("Tool-calling agent\n(dataset tasks)")
        pass_rates.append(agent_benchmark_df["final_passed"].mean())
        model_calls.append(agent_benchmark_df["model_calls"].mean())
        color_keys.append("benchmark")

    positions = range(len(styles))
    for i, pr, key in zip(positions, pass_rates, color_keys):
        axes[0].bar([i], [pr], width=0.5, label=styles[i], color=colors.get(key))
        axes[0].text(i, pr + 0.02, f"{pr:.0%}", ha="center", fontsize=9)
    axes[0].set_xticks(list(positions))
    axes[0].set_xticklabels(styles)
    axes[0].set_ylabel("Pass Rate")
    axes[0].set_ylim(0, 1.1)
    axes[0].set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axes[0].set_title("Secure Pass Rate")

    for i, c, key in zip(positions, model_calls, color_keys):
        axes[1].bar([i], [c], width=0.5, color=colors.get(key))
        axes[1].text(i, c + 0.02, f"{c:.1f}", ha="center", fontsize=9)
    axes[1].set_xticks(list(positions))
    axes[1].set_xticklabels(styles)
    axes[1].set_ylabel("Avg Model Generations per Task")
    axes[1].set_title("Generation Cost")

    fig.suptitle(
        "Agent Style Comparison: Iterative Repair Loop vs. Tool-Calling Agent\n"
        "(Both pipelines receive the same task prompt - "
        "difference is orchestration only: iterative pipeline checks from outside, "
        "agent calls tools itself during generation)"
    )
    # The iterative loop's pass rate benefits from a safety net the agent
    # structurally cannot have - make that visible on the plot itself.
    fig.text(
        0.5, -0.04,
        "Note: the iterative loop discards worse repair attempts (regression protection);\n"
        "the agent currently cannot - see security/README.md, \"What's still structurally open\".",
        ha="center", fontsize=8, style="italic",
    )
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
