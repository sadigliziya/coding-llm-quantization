"""
Cross-model security plots: pass rate, agent tool-use behavior, and the
no-tools ablation, compared across all 4 evaluated model variants side by
side. Unlike security_eval/iterative/make_plots.py (one model's own
results/plots dir), this reads the already-downloaded per-model CSVs under
security_eval/Result_LLM/ directly - no server, no model, no Kaggle GPU
needed, since all raw data is already on disk.

    python security_eval/plot_cross_model_results.py

Writes PNGs into security_eval/plots_cross_model/.
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd  # noqa: E402

from security_eval.plotting import (  # noqa: E402
    plot_cross_model_no_tools_ablation,
    plot_cross_model_pass_rate,
    plot_cross_model_tool_use,
)

RESULT_LLM_DIR = THIS_DIR / "Result_LLM"
PLOTS_DIR = THIS_DIR / "plots_cross_model"

# Folder name (under Result_LLM/) -> short display label. Order here is the
# order models appear on every plot's x-axis.
MODELS = [
    ("qwen2.5 coder 7B instruct",          "7B unquantized"),
    ("qwen 2.5 coder 7B instruct int8",    "7B int8"),
    ("qwen 2.5 coder 7B instruct int4",    "7B int4"),
    ("qwen 2.5 coder 32B instruct int4",   "32B int4"),
]

# Pastel blue/purple palette. Edit these to restyle without touching
# plotting.py - keys match what each plot_cross_model_*() function looks up
# (track name for pass-rate/tool-use, "final"/"initial" for the with/without-
# tools ablation, mirroring the existing colors={"initial":..., "final":...}
# convention used by plot_comparison()/make_plots.py).
PASTEL_BLUE      = "#AEC6E8"
PASTEL_PURPLE    = "#C3AEDD"
PASTEL_GREEN     = "#B8E0C8"

TRACK_COLORS = {
    "Mode A":     PASTEL_BLUE,
    "Mode B-py":  PASTEL_PURPLE,
    "Mode B-cpp": PASTEL_GREEN,
}
# Separate mapping for the tool-use plot: it only ever shows Mode B-py/-cpp
# (Mode A never involves a tool call), so reusing TRACK_COLORS put both bars
# in purple/lavender - too close to tell apart. Blue vs. purple here instead.
TOOL_USE_COLORS = {
    "Mode B-py":  PASTEL_BLUE,
    "Mode B-cpp": PASTEL_PURPLE,
}
ABLATION_COLORS = {
    "final":   PASTEL_BLUE,    # "With tools"
    "initial": PASTEL_PURPLE,  # "No tools"
}

# Presentation-only relabeling of the pass-rate plot's track names - the
# report chapters use "Mode A"/"Mode B-py"/"Mode B-cpp" throughout, but the
# slides skip that terminology to save explanation time. Kept separate from
# TRACK_COLORS/the report PNG so security_eval/experiments_results.md's
# figure reference isn't affected.
PRESENTATION_TRACK_LABELS = {
    "Mode A":     "Code Generation",
    "Mode B-py":  "Python Repair",
    "Mode B-cpp": "C++ Repair",
}
PRESENTATION_TRACK_COLORS = {
    PRESENTATION_TRACK_LABELS["Mode A"]:     PASTEL_BLUE,
    PRESENTATION_TRACK_LABELS["Mode B-py"]:  PASTEL_PURPLE,
    PRESENTATION_TRACK_LABELS["Mode B-cpp"]: PASTEL_GREEN,
}
# Same relabeling, but matched to TOOL_USE_COLORS's 2-color (blue/purple)
# scheme instead of the 3-color pass-rate one - the tool-use plot never
# shows "Code Generation" (Mode A never involves a tool call).
PRESENTATION_TOOL_USE_COLORS = {
    PRESENTATION_TRACK_LABELS["Mode B-py"]:  PASTEL_BLUE,
    PRESENTATION_TRACK_LABELS["Mode B-cpp"]: PASTEL_PURPLE,
}


def _glob_one(pattern: str) -> Path:
    """Resolves a glob pattern to exactly one file - the agent/protection_function
    and *_no_tools CSVs carry a per-download numeric suffix (e.g. "(15)")
    that varies by model, so the exact filename can't be hardcoded."""
    matches = glob.glob(pattern)
    if not matches:
        raise FileNotFoundError(f"No file matches: {pattern}")
    if len(matches) > 1:
        raise FileNotFoundError(f"Ambiguous, {len(matches)} files match: {pattern} -> {matches}")
    return Path(matches[0])


def _pass_rate(csv_path: Path) -> tuple[float, int]:
    df = pd.read_csv(csv_path)
    return df["final_passed"].mean(), len(df)


def _build_pass_rate_df() -> pd.DataFrame:
    """One row per (model, pipeline, track) - final_passed mean for each of
    the 3 primary tracks, both pipelines. Agent numbers come from
    agent/protection_function/ - the shipped configuration (regression
    protection active), not the older agent/ baseline (see
    security/security_report_and_presentation_plan.md Section 4.6)."""
    rows = []
    for folder, label in MODELS:
        base = RESULT_LLM_DIR / folder
        iterative = base / "iterative"
        agent_final = base / "agent" / "protection_function"

        tracks = [
            ("Mode A",     iterative / "results_security.csv",
                            _glob_one(str(agent_final / "results_security_agent(*.csv"))),
            ("Mode B-py",  iterative / "results_security_dataset_repair.csv",
                            _glob_one(str(agent_final / "results_security_agent_benchmark(*.csv"))),
            ("Mode B-cpp", iterative / "results_security_dataset_repair_cpp.csv",
                            _glob_one(str(agent_final / "results_security_agent_cpp(*.csv"))),
        ]
        for track, iter_path, agent_path in tracks:
            pr, n = _pass_rate(iter_path)
            rows.append({"model": label, "pipeline": "Iterative", "track": track, "pass_rate": pr, "n": n})
            pr, n = _pass_rate(agent_path)
            rows.append({"model": label, "pipeline": "Agent", "track": track, "pass_rate": pr, "n": n})
    return pd.DataFrame(rows)


def _build_tool_use_df() -> pd.DataFrame:
    """One row per (model, track) - Mode B only, since Mode A never involves
    a tool call (see security/README.md's "Task design" section: the
    hand-written Mode-A agent tasks ask the model to write code AND call a
    tool in one generation, but every model under test always skips the
    call there - tool_calls is 0 on every Mode-A row for every model)."""
    rows = []
    for folder, label in MODELS:
        agent_final = RESULT_LLM_DIR / folder / "agent" / "protection_function"
        tracks = [
            ("Mode B-py",  _glob_one(str(agent_final / "results_security_agent_benchmark(*.csv"))),
            ("Mode B-cpp", _glob_one(str(agent_final / "results_security_agent_cpp(*.csv"))),
        ]
        for track, path in tracks:
            df = pd.read_csv(path)
            rows.append({
                "model": label,
                "track": track,
                "tool_calls_mean": df["tool_calls"].mean(),
                "called_required_tool_rate": df["called_required_tool"].mean(),
            })
    return pd.DataFrame(rows)


def _build_no_tools_ablation_df() -> pd.DataFrame:
    """One row per (model, track, condition). "With tools" uses the agent/
    BASELINE csvs (agent/results_security_agent*.csv), not the
    protection_function/ ones - the no-tools runs were generated and
    compared against that baseline (see security/security_report_and_
    presentation_plan.md Section 8), so pairing the no-tools condition with
    protection_function's later numbers would compare across two different
    code/environment versions instead of an isolated tools-vs-no-tools A/B."""
    rows = []
    for folder, label in MODELS:
        agent = RESULT_LLM_DIR / folder / "agent"
        tracks = [
            ("Mode A",     agent / "results_security_agent.csv",
                            _glob_one(str(agent / "results_security_agent_no_tools*.csv"))),
            ("Mode B-py",  agent / "results_security_agent_benchmark.csv",
                            _glob_one(str(agent / "results_security_agent_benchmark_no_tools*.csv"))),
            ("Mode B-cpp", agent / "results_security_agent_cpp.csv",
                            _glob_one(str(agent / "results_security_agent_cpp_no_tools*.csv"))),
        ]
        for track, with_path, no_path in tracks:
            pr, _ = _pass_rate(with_path)
            rows.append({"model": label, "track": track, "condition": "With tools", "pass_rate": pr})
            pr, _ = _pass_rate(no_path)
            rows.append({"model": label, "track": track, "condition": "No tools", "pass_rate": pr})
    return pd.DataFrame(rows)


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    pass_rate_df = _build_pass_rate_df()
    pass_rate_df.to_csv(PLOTS_DIR / "cross_model_pass_rate.csv", index=False)
    plot_cross_model_pass_rate(pass_rate_df, colors=TRACK_COLORS,
                                save_path=str(PLOTS_DIR / "cross_model_pass_rate.png"))
    print(f"Plot saved: {PLOTS_DIR / 'cross_model_pass_rate.png'}")

    presentation_df = pass_rate_df.copy()
    presentation_df["track"] = presentation_df["track"].map(PRESENTATION_TRACK_LABELS)
    plot_cross_model_pass_rate(presentation_df, colors=PRESENTATION_TRACK_COLORS, caption=None,
                                save_path=str(PLOTS_DIR / "cross_model_pass_rate_presentation.png"))
    print(f"Plot saved: {PLOTS_DIR / 'cross_model_pass_rate_presentation.png'}")

    tool_use_df = _build_tool_use_df()
    tool_use_df.to_csv(PLOTS_DIR / "cross_model_tool_use.csv", index=False)
    plot_cross_model_tool_use(tool_use_df, colors=TOOL_USE_COLORS,
                               save_path=str(PLOTS_DIR / "cross_model_tool_use.png"))
    print(f"Plot saved: {PLOTS_DIR / 'cross_model_tool_use.png'}")

    tool_use_presentation_df = tool_use_df.copy()
    tool_use_presentation_df["track"] = tool_use_presentation_df["track"].map(PRESENTATION_TRACK_LABELS)
    plot_cross_model_tool_use(tool_use_presentation_df, colors=PRESENTATION_TOOL_USE_COLORS, caption=None,
                               title="Agent Tool-Use Behavior by Model",
                               save_path=str(PLOTS_DIR / "cross_model_tool_use_presentation.png"))
    print(f"Plot saved: {PLOTS_DIR / 'cross_model_tool_use_presentation.png'}")

    no_tools_df = _build_no_tools_ablation_df()
    no_tools_df.to_csv(PLOTS_DIR / "cross_model_no_tools_ablation.csv", index=False)
    plot_cross_model_no_tools_ablation(no_tools_df, colors=ABLATION_COLORS,
                                        save_path=str(PLOTS_DIR / "cross_model_no_tools_ablation.png"))
    print(f"Plot saved: {PLOTS_DIR / 'cross_model_no_tools_ablation.png'}")

    # Presentation drops "Code Generation" (Mode A): tool_calls is 0 there for
    # every model (Mode A never involves a tool call, see agent/tasks.py), so
    # that panel never illustrates a tools-vs-no-tools effect and only spends
    # slide space on a track that raises "why is this flat?" questions.
    no_tools_presentation_df = no_tools_df[no_tools_df["track"] != "Mode A"].copy()
    no_tools_presentation_df["track"] = no_tools_presentation_df["track"].map(PRESENTATION_TRACK_LABELS)
    plot_cross_model_no_tools_ablation(no_tools_presentation_df, colors=ABLATION_COLORS, caption=None,
                                        save_path=str(PLOTS_DIR / "cross_model_no_tools_ablation_presentation.png"))
    print(f"Plot saved: {PLOTS_DIR / 'cross_model_no_tools_ablation_presentation.png'}")


if __name__ == "__main__":
    main()
