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


def _place_caption(fig: plt.Figure, caption: str) -> None:
    """Grows fig vertically and draws an italic caption in the new strip
    below the axes. Must run AFTER fig.tight_layout() (which sizes the
    original bottom margin just wide enough for the x-tick labels) -
    fig.subplotpars.bottom * original_height is that already-reserved,
    tick-label-sized margin, so this ADDS the caption's own height on top of
    it rather than replacing it (replacing it - e.g. a bare fig.text() at a
    fixed negative y-fraction - collides with multi-line x-tick labels like
    "Iterative\\nrepair loop", since tight_layout() no longer knows about the
    caption)."""
    width_in, base_height_in = fig.get_size_inches()
    base_bottom_in = fig.subplotpars.bottom * base_height_in
    extra_in = 0.20 * (caption.count("\n") + 1) + 0.15
    new_height_in = base_height_in + extra_in
    fig.set_size_inches(width_in, new_height_in, forward=True)
    fig.subplots_adjust(bottom=(base_bottom_in + extra_in) / new_height_in)
    # The caption's own dedicated band is the newly added [0, extra_in]
    # strip at the very bottom - base_bottom_in (the ORIGINAL tick-label
    # margin) still sits directly below the axes, unchanged in absolute
    # inches, so the caption must start below THAT, not at its boundary.
    fig.text(0.5, extra_in / new_height_in - 0.01, caption,
              ha="center", va="top", fontsize=8, style="italic")


def _count_findings_by_tool(raw_findings_json_column: pd.Series) -> dict[str, int]:
    counts = {name: 0 for name in _TOOL_PREFIXES.values()}
    for raw in raw_findings_json_column.dropna():
        for finding in json.loads(raw):
            prefix = finding["check_id"].split("_", 1)[0]
            tool = _TOOL_PREFIXES.get(prefix)
            if tool:
                counts[tool] += 1
    return counts


_FINDINGS_BY_CATEGORY_CAPTION = (
    "What this shows: average number of security findings per task category, before the\n"
    "iterative loop's first repair attempt (\"Initial\") vs. after its last one (\"After repair\").\n"
    "Lower \"After repair\" bars = the loop fixed more of what it found. This is a single-pipeline\n"
    "view (iterative loop only) - it does not compare against the agent."
)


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
    _place_caption(fig, _FINDINGS_BY_CATEGORY_CAPTION)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


_FINDINGS_BY_TOOL_CAPTION = (
    "What this shows: which scanner (Custom Checks, Bandit, Semgrep, cppcheck, dlint,\n"
    "flawfinder) actually reported the findings counted in the category plot above, before vs.\n"
    "after repair - i.e. which tools are doing the detection work for this task set."
)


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
    _place_caption(fig, _FINDINGS_BY_TOOL_CAPTION)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


_MANUAL_VS_BENCHMARK_CAPTION = (
    "What this shows: the iterative loop's own performance on two different task sources -\n"
    "the 10 hand-written tasks (\"Manual\") vs. tasks built from the CyberNative dataset\n"
    "(\"Benchmark\"). Both sets have the model generate fresh code from a prompt (no repair of\n"
    "pre-existing vulnerable code) - this is a single-pipeline view, not an iterative-vs-agent\n"
    "comparison. \"Pass rate\" = share of tasks with no security findings left; left panel before\n"
    "vs. after repair, right panel average number of findings before vs. after repair."
)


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
    _place_caption(fig, _MANUAL_VS_BENCHMARK_CAPTION)
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def _agent_style_comparison_figure(dfs: list, styles: list, title: str, cost_label: str,
                                    colors: dict | None, caption: str | None) -> plt.Figure:
    """Shared 2-panel (pass rate + avg model calls) bar-chart builder for
    plot_agent_manual_comparison()/plot_agent_dataset_repair_comparison() -
    both compare the same two things (Iterative repair loop vs. Tool-calling
    agent), just on different task sets (Mode A vs. Mode B), so the drawing
    code is identical. Both dfs must have final_passed and model_calls_total
    (a shared column across both pipelines' result rows - see
    security/improvement_tickets_phase20.md's I10)."""
    colors = colors or {}
    color_keys = ["initial", "final", "benchmark"][:len(dfs)]
    fig, axes = plt.subplots(1, 2, figsize=(8, 5))

    pass_rates   = [df["final_passed"].mean() if not df.empty else 0.0 for df in dfs]
    model_calls  = [df["model_calls_total"].mean() if not df.empty else 0.0 for df in dfs]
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
    axes[1].set_title(cost_label)

    fig.suptitle(title)
    fig.tight_layout()
    if caption:
        _place_caption(fig, caption)
    return fig


_REGRESSION_PROTECTION_CAPTION = (
    "Note: the iterative loop discards worse repair attempts (regression protection);\n"
    "the agent currently cannot - see security/README.md, \"What's still structurally open\"."
)


def plot_agent_manual_comparison(iterative_df: pd.DataFrame, agent_df: pd.DataFrame,
                                  colors: dict | None = None, save_path: str | None = None):
    """Mode A (manual_generation_comparison): both pipelines generate their
    own code from the same SECURITY_TASKS/AGENT_ALL_TASKS prompt - the
    iterative pipeline calls detect_security()/verify_security() from
    outside and builds a repair prompt, the agent calls
    check_security/verify_security_fix itself during generation."""
    caption = (
        "What this shows: both pipelines write their own code from the same 10 hand-written\n"
        "prompts - the only difference is orchestration (code-driven check->repair loop vs. the\n"
        "model deciding itself, mid-generation, when to call a security tool). Left panel: share\n"
        "of tasks with no findings in the final code. Right panel: average number of model\n"
        "generations spent per task (repair cost).\n"
    ) + _REGRESSION_PROTECTION_CAPTION
    fig = _agent_style_comparison_figure(
        [iterative_df, agent_df],
        ["Iterative\nrepair loop", "Tool-calling agent"],
        "Mode A: Manual-Task Comparison\n"
        "(Both pipelines receive the same task prompt and write their own code - "
        "difference is orchestration only)",
        "Generation Cost", colors, caption,
    )
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def _match_by_source_index(iterative_df: pd.DataFrame, agent_df: pd.DataFrame) -> pd.DataFrame:
    """Restricts iterative_df to only the rows whose source_index also
    appears (non-null) in agent_df - so a mean computed over both sides
    covers the EXACT same underlying dataset samples, not just "however many
    each side happened to complete". Without this, agent-side timeouts
    (run_task_guarded()'s fallback rows have no source_index) silently
    shrink the agent's sample relative to the iterative side's full one -
    the pass-rate bars would still be individually correct, but not computed
    over identical n, weakening the "sample-matched" comparison's point.
    Falls back to iterative_df unchanged if either side has no source_index
    column (e.g. an older CSV) or agent_df has no valid source_index at all."""
    if "source_index" not in iterative_df.columns or "source_index" not in agent_df.columns:
        return iterative_df
    agent_indices = set(agent_df["source_index"].dropna().astype(int))
    if not agent_indices:
        return iterative_df
    iter_source_index = pd.to_numeric(iterative_df["source_index"], errors="coerce")
    return iterative_df[iter_source_index.isin(agent_indices)]


def plot_agent_dataset_repair_comparison(iterative_df: pd.DataFrame, agent_df: pd.DataFrame,
                                          colors: dict | None = None, save_path: str | None = None):
    """Mode B (dataset_repair_comparison): both pipelines start from the SAME
    already-vulnerable dataset code (matching source_index - see I6-I8/I10 in
    security/improvement_tickets_phase20.md) and repair it. Unlike Mode A,
    this is a genuinely sample-matched comparison, not just the same task
    category - previously the iterative "benchmark" generated fresh code
    from the dataset's question while the agent "benchmark" repaired the
    dataset's rejected code directly, so the two were never comparable.

    iterative_df is filtered down to agent_df's matched source_index set
    (_match_by_source_index()) before averaging, so a run where the agent
    timed out on some samples doesn't compare the iterative side's FULL
    sample against the agent's SHRUNKEN one - both bars are computed over
    the identical, exact sample set."""
    matched_iterative_df = _match_by_source_index(iterative_df, agent_df)
    caption = (
        "What this shows: both pipelines start from the IDENTICAL already-vulnerable code\n"
        "taken from the CyberNative dataset (same source_index on both sides) and try to repair\n"
        "it - this isolates repair skill from code-generation skill. Bars are averaged over the\n"
        "exact same sample set on both sides (agent-side timeouts drop that sample from the\n"
        "iterative side too). Left panel: share of repaired tasks with no findings left. Right\n"
        "panel: average number of model generations spent per task (repair cost).\n"
    ) + _REGRESSION_PROTECTION_CAPTION
    fig = _agent_style_comparison_figure(
        [matched_iterative_df, agent_df],
        ["Iterative\nrepair loop", "Tool-calling agent"],
        "Mode B: Dataset-Repair Comparison\n"
        "(Both pipelines repair the IDENTICAL already-vulnerable dataset code, "
        "matched by source_index)",
        "Repair Cost", colors, caption,
    )
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# --- Cross-model plots (security_eval/plot_cross_model_results.py) ---
# Unlike the plots above, these compare all 4 model variants side by side on
# one figure, so they take a tidy long-format DataFrame already aggregated
# across the per-model CSVs under security_eval/Result_LLM/, rather than a
# single model's raw results_*.csv.

_CROSS_MODEL_PASS_RATE_CAPTION = (
    "What this shows: security pass rate per model and track, for the iterative pipeline\n"
    "(left) and the ReAct agent (right). Mode A = generate from scratch; Mode B-py/cpp =\n"
    "repair known-vulnerable dataset code. Agent numbers reflect the shipped configuration\n"
    "(regression protection active)."
)


def plot_cross_model_pass_rate(df: pd.DataFrame, colors: dict | None = None,
                                save_path: str | None = None,
                                caption: str | None = _CROSS_MODEL_PASS_RATE_CAPTION):
    """4-model pass-rate comparison, one panel per pipeline. df must have
    columns model/pipeline/track/pass_rate - pipeline is "Iterative" or
    "Agent", track is e.g. "Mode A"/"Mode B-py"/"Mode B-cpp" (see
    plot_cross_model_results.py's _pass_rate_row() for how this is built).
    caption defaults to the report caption (which names Mode A/B); pass a
    different string (e.g. for a presentation using relabeled tracks) or
    None to omit it."""
    pipelines = [p for p in ["Iterative", "Agent"] if p in df["pipeline"].unique()]
    fig, axes = plt.subplots(1, len(pipelines), figsize=(6 * len(pipelines), 5), squeeze=False)
    axes = axes[0]

    for ax, pipeline in zip(axes, pipelines):
        sub = df[df["pipeline"] == pipeline]
        models = list(sub["model"].unique())
        tracks = list(sub["track"].unique())
        n_tracks = len(tracks)
        width = 0.8 / max(n_tracks, 1)
        x = range(len(models))

        for i, track in enumerate(tracks):
            track_df = sub[sub["track"] == track].set_index("model")
            values = [track_df["pass_rate"].get(m, 0.0) for m in models]
            offset = (i - (n_tracks - 1) / 2) * width
            positions = [xi + offset for xi in x]
            ax.bar(positions, values, width=width, label=track, color=(colors or {}).get(track))
            for xi, v in zip(positions, values):
                ax.text(xi, v + 0.02, f"{v:.0%}", ha="center", fontsize=8, rotation=90)

        ax.set_xticks(list(x))
        ax.set_xticklabels(models, rotation=20, ha="right")
        ax.set_ylabel("Pass Rate")
        ax.set_ylim(0, 1.15)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_title(pipeline)
        ax.legend(fontsize=8)

    fig.suptitle("Security Pass Rate by Model and Track")
    fig.tight_layout()
    if caption:
        _place_caption(fig, caption)
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


_CROSS_MODEL_TOOL_USE_CAPTION = (
    "What this shows: how often the ReAct agent actually used its security tools on the\n"
    "dataset-derived Mode-B tasks. Left: average tool calls per task. Right: share of tasks\n"
    "where the tool required for that task's vulnerability category was called at least once."
)


def plot_cross_model_tool_use(df: pd.DataFrame, colors: dict | None = None,
                               save_path: str | None = None,
                               title: str = "Agent Tool-Use Behavior by Model (Mode B)",
                               caption: str | None = _CROSS_MODEL_TOOL_USE_CAPTION):
    """4-model agent tool-use comparison. df must have columns
    model/track/tool_calls_mean/called_required_tool_rate (Mode B tracks
    only - Mode A never involves a tool call, see agent/tasks.py).
    title/caption default to the report versions (which name Mode B); pass
    overrides (e.g. for a presentation using relabeled tracks) or
    caption=None to omit it."""
    models = list(df["model"].unique())
    tracks = list(df["track"].unique())
    n_tracks = len(tracks)
    width = 0.8 / max(n_tracks, 1)
    x = range(len(models))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for i, track in enumerate(tracks):
        track_df = df[df["track"] == track].set_index("model")
        offset = (i - (n_tracks - 1) / 2) * width
        positions = [xi + offset for xi in x]

        calls = [track_df["tool_calls_mean"].get(m, 0.0) for m in models]
        axes[0].bar(positions, calls, width=width, label=track, color=(colors or {}).get(track))
        for xi, v in zip(positions, calls):
            axes[0].text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)

        rate = [track_df["called_required_tool_rate"].get(m, 0.0) for m in models]
        axes[1].bar(positions, rate, width=width, label=track, color=(colors or {}).get(track))
        for xi, v in zip(positions, rate):
            axes[1].text(xi, v + 0.02, f"{v:.0%}", ha="center", fontsize=8)

    axes[0].set_xticks(list(x)); axes[0].set_xticklabels(models, rotation=20, ha="right")
    axes[0].set_ylabel("Avg Tool Calls per Task")
    axes[0].set_title("Tool-Call Volume")
    axes[0].legend(fontsize=8)

    axes[1].set_xticks(list(x)); axes[1].set_xticklabels(models, rotation=20, ha="right")
    axes[1].set_ylabel("Called Required Tool")
    axes[1].set_ylim(0, 1.15)
    axes[1].set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axes[1].set_title("Tool-Call Correctness")
    axes[1].legend(fontsize=8)

    fig.suptitle(title)
    fig.tight_layout()
    if caption:
        _place_caption(fig, caption)
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


_CROSS_MODEL_NO_TOOLS_CAPTION = (
    "What this shows: ReAct-agent pass rate with vs. without access to the security tools,\n"
    "same model/task/seed otherwise (see security/README.md's no-tools ablation). One panel\n"
    "per track; positive gap = tool access helped that model on that track."
)


def plot_cross_model_no_tools_ablation(df: pd.DataFrame, colors: dict | None = None,
                                        save_path: str | None = None,
                                        caption: str | None = _CROSS_MODEL_NO_TOOLS_CAPTION):
    """4-model with-tools-vs-no-tools ablation, one panel per track. df must
    have columns model/track/condition/pass_rate - condition is "With tools"
    or "No tools". Panel titles come directly from the track column values,
    so relabel df["track"] before calling this for a presentation version.
    caption defaults to the report caption; pass None to omit it."""
    tracks = list(df["track"].unique())
    fig, axes = plt.subplots(1, len(tracks), figsize=(6 * len(tracks), 5), squeeze=False)
    axes = axes[0]
    conditions = ["With tools", "No tools"]
    color_keys = ["final", "initial"]

    for ax, track in zip(axes, tracks):
        sub = df[df["track"] == track]
        models = list(sub["model"].unique())
        x = range(len(models))
        for i, (condition, key) in enumerate(zip(conditions, color_keys)):
            cond_df = sub[sub["condition"] == condition].set_index("model")
            values = [cond_df["pass_rate"].get(m, 0.0) for m in models]
            offset = (i - 0.5) * 0.4
            positions = [xi + offset for xi in x]
            ax.bar(positions, values, width=0.4, label=condition, color=(colors or {}).get(key))
            for xi, v in zip(positions, values):
                ax.text(xi, v + 0.02, f"{v:.0%}", ha="center", fontsize=8)

        ax.set_xticks(list(x))
        ax.set_xticklabels(models, rotation=20, ha="right")
        ax.set_ylabel("Pass Rate")
        ax.set_ylim(0, 1.15)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_title(track)
        ax.legend(fontsize=8)

    fig.suptitle("Tool-Access Ablation by Model")
    fig.tight_layout()
    if caption:
        _place_caption(fig, caption)
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
