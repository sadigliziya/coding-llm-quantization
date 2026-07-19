"""
Security evaluation axis: runs the ReAct-style tool-calling agent
(run_tool_calling_experiment()) in two modes and compares it with the
existing iterative generate -> check -> repair loop's results.

Mode A (manual_generation_comparison): AGENT_ALL_TASKS - all 12 hand-written
tasks from SECURITY_TASKS (10 Python + 2 C++), split by which tool can
detect them (AGENT_CHECK_TASKS/AGENT_VERIFY_TASKS). Both pipelines generate
their own code from the same prompt; final code judged by verify_security().

Mode B (dataset_repair_comparison): dataset-derived tasks built from the
CyberNative dataset's already-vulnerable ("rejected") code, covering all 10
categories (not just the 6 check-detectable ones - see
dataset_sample_to_agent_task()), plus a separate C++ track for the 2
categories with real C/C++ detection tooling. Written to
results_security_agent_benchmark.csv / results_security_agent_cpp.csv.

Requires a DIFFERENT server configuration than
iterative/run_all_experiments.py: the server must be started with both
tools in AGENT_TOOLS_EXPECTED (agent/runner.py) enabled, e.g.

    python -m inference_server --model-id Qwen/Qwen2.5-1.5B-Instruct \
        --device cpu --dtype bfloat16 --max-tool-iterations 3 \
        --tools check_security verify_security_fix

--max-tool-iterations is set explicitly here to roughly match the iterative
loop's CONFIG["max_repair_attempts"] (3), so the tool-call budget is a
deliberate comparison choice rather than whatever the server default is.

Then, in a second terminal:

    python security_eval/agent/run_agent_experiment.py

Pass --no-tools to instead run the SAME tasks against a server started
WITHOUT --tools - a no-tools ablation that isolates whether a pass-rate
difference vs. the iterative loop comes from tool access itself or just from
the agent pipeline's different task framing. That mode writes
*_no_tools.csv files (so they don't overwrite a with-tools run in the same
results/ folder) and skips the iterative-loop comparison plots.

Reads the iterative loop's results from security_eval/iterative/results/
(results_security.csv for Mode A, results_security_dataset_repair(_cpp).csv
for Mode B - all written by a prior iterative/run_all_experiments.py run
against a server WITHOUT --tools) for the comparison. Writes
results_security_agent.csv, results_security_agent_benchmark.csv,
results_security_agent_cpp.csv into security_eval/agent/results/, and
agent_manual_comparison_plot.png, agent_dataset_repair_comparison_plot.png,
agent_dataset_repair_comparison_cpp_plot.png into security_eval/agent/plots/.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd  # noqa: E402

from security_eval.paths import scoped_dir  # noqa: E402

# scoped_dir() nests these under $SECURITY_RUN_TAG if set, so different
# models' runs (e.g. security.sh on Kaggle, once per model) don't overwrite
# each other - unset (the default) keeps the plain results/plots dirs.
# ITERATIVE_RESULTS_DIR gets the SAME tag, so the Mode A/B comparison plots
# automatically read the iterative results from THIS model's run, not
# whatever happens to be sitting in the untagged folder.
RESULTS_DIR = scoped_dir(THIS_DIR / "results")
PLOTS_DIR = scoped_dir(THIS_DIR / "plots")
ITERATIVE_RESULTS_DIR = scoped_dir(THIS_DIR.parent / "iterative" / "results")

from security_eval import (  # noqa: E402
    AGENT_ALL_TASKS,
    AGENT_CHECK_SUPPORTED_CATEGORIES,
    AGENT_CHECK_SUPPORTED_CATEGORIES_CPP,
    AGENT_VERIFY_SUPPORTED_CATEGORIES,
    CONFIG,
    _detect_only_findings,
    _verify_only_findings,
    dataset_sample_to_agent_task,
    load_benchmark_dataset,
    run_tool_calling_experiment,
    select_calibrated_benchmark_samples,
    wait_until_server_ready,
)
from security_eval.client import SERVER_MAX_TOOL_ITERATIONS, SERVER_MODEL_IDS  # noqa: E402
from security_eval.plotting import (  # noqa: E402
    plot_agent_dataset_repair_comparison,
    plot_agent_manual_comparison,
)

# AGENT_ALL_TASKS (security_eval/agent/tasks.py): all 10 hand-written agent
# tasks, in the same order as SECURITY_TASKS - check_security tasks for the 6
# Custom-Checks-detectable categories, verify_security_fix tasks for the 4
# Bandit/Semgrep-only categories. Matches SECURITY_TASKS's full 10-category
# coverage (same order) for a fair apples-to-apples comparison with the
# iterative loop.


def _warn_if_model_mismatch(iterative_df: pd.DataFrame, strict: bool = False) -> None:
    """The comparison is only meaningful if both runs used the same model.
    strict=True (main()'s default) raises on a mismatch instead of just
    warning, since a silent mismatch would mix model choice into the
    agent-style comparison. strict=False allows deliberately comparing two
    different models."""
    if iterative_df.empty or "model_id" not in iterative_df.columns:
        return
    iterative_model = iterative_df["model_id"].iloc[0]
    agent_model = SERVER_MODEL_IDS.get(CONFIG["server_url"])
    if iterative_model and agent_model and iterative_model != agent_model:
        message = (
            f"results_security.csv was generated with model '{iterative_model}', "
            f"but this agent run used '{agent_model}'. The comparison plot would "
            "mix model choice with agent style."
        )
        if strict:
            raise RuntimeError(
                message + " Re-run iterative/run_all_experiments.py against the "
                "same model, or call _warn_if_model_mismatch(..., strict=False) "
                "to proceed anyway."
            )
        print(f"\nWARNING: {message} Re-run iterative/run_all_experiments.py "
              "against the same model for a fair comparison.")


def _read_results_csv(path: Path) -> pd.DataFrame:
    """pd.read_csv(), but tolerant of a CSV written from a genuinely empty
    result set (0 eligible tasks -> pd.DataFrame([]) has 0 rows AND 0
    columns -> to_csv() writes a file with no header line at all -> plain
    pd.read_csv() raises EmptyDataError instead of returning an empty
    frame). Returns pd.DataFrame() (also empty, but readable/inspectable)
    in that case instead of crashing the whole run."""
    import pandas as pd

    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _warn_if_tool_budget_mismatch() -> None:
    """The repair-attempt budget must roughly match between pipelines for a
    fair comparison: iterative's CONFIG["max_repair_attempts"] vs. this
    server's actual --max-tool-iterations (read from /health by
    wait_until_server_ready(), see security_eval/client.py's
    SERVER_MAX_TOOL_ITERATIONS). Previously this was only enforced by the
    module docstring telling whoever starts the server to pass a matching
    --max-tool-iterations value by hand - nothing verified it actually
    happened, so CONFIG changes could silently drift out of sync with
    whatever the server was started with."""
    server_budget = SERVER_MAX_TOOL_ITERATIONS.get(CONFIG["server_url"])
    iterative_budget = CONFIG["max_repair_attempts"]
    if server_budget is not None and server_budget != iterative_budget:
        print(
            f"\nWARNING: this server's --max-tool-iterations={server_budget} does not "
            f"match CONFIG['max_repair_attempts']={iterative_budget} - the tool-call "
            "budget comparison between pipelines would not be apples to apples. "
            "Restart the server with --max-tool-iterations "
            f"{iterative_budget} for a fair comparison."
        )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--no-tools",
        action="store_true",
        help=(
            "Run the SAME agent tasks/prompts against a server started WITHOUT "
            "--tools, instead of the normal tool-calling condition. A no-tools "
            "ablation: isolates whether a pass-rate difference vs. the iterative "
            "loop comes from tool access itself, or just from the agent "
            "pipeline's different task framing. The server must actually be "
            "started without --tools to match - client.py's expected_tools "
            "check aborts the run otherwise. Output files get a '_no_tools' "
            "suffix so they don't overwrite a with-tools run in the same "
            "results/plots folder, and the iterative-loop comparison plots "
            "(which assume the tool-calling condition) are skipped."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """argv defaults to None, which argparse resolves to sys.argv[1:] - fine
    for the __main__ entry point below, but tests that call main() directly
    in-process must pass argv=[] explicitly, since sys.argv at pytest-time
    holds pytest's own CLI args (test paths, -q, ...), not this script's."""
    args = build_arg_parser().parse_args(argv)
    expected_tools = [] if args.no_tools else None
    suffix = "_no_tools" if args.no_tools else ""

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    wait_until_server_ready()
    if not args.no_tools:
        _warn_if_tool_budget_mismatch()

    print("\n=== Tool-Calling Agent (all 10 categories) ===")
    agent_df = run_tool_calling_experiment(AGENT_ALL_TASKS, expected_tools=expected_tools)
    agent_df.to_csv(RESULTS_DIR / f"results_security_agent{suffix}.csv", index=False)
    print(f"Saved: {RESULTS_DIR / f'results_security_agent{suffix}.csv'}")

    # --- Dataset-derived agent tasks (Mode B): unlike the old version, this
    # now covers ALL 10 categories (not just the 6 check-detectable ones) -
    # two separate selections, each gated by the eligibility check that
    # matches the tool dataset_sample_to_agent_task() will actually route
    # that category to (detect-only for check categories, verify-only for
    # verify categories), then combined. Mirrors iterative/run_all_experiments.py's
    # benchmark_n-per-condition pattern rather than splitting one n in half. ---
    print("\n=== Tool-Calling Agent (dataset-derived tasks) ===")
    benchmark_dataset = load_benchmark_dataset()
    benchmark_dataset_py = benchmark_dataset.filter(lambda x: x["lang"] == "python")

    selected_check, excluded_check = select_calibrated_benchmark_samples(
        benchmark_dataset_py, CONFIG["agent_benchmark_n"], CONFIG["benchmark_seed"],
        max_scan=len(benchmark_dataset_py),
        check_fn=_detect_only_findings,
        allowed_categories=AGENT_CHECK_SUPPORTED_CATEGORIES,
    )
    selected_verify, excluded_verify = select_calibrated_benchmark_samples(
        benchmark_dataset_py, CONFIG["agent_benchmark_n"], CONFIG["benchmark_seed"],
        max_scan=len(benchmark_dataset_py),
        check_fn=_verify_only_findings,
        allowed_categories=AGENT_VERIFY_SUPPORTED_CATEGORIES,
    )
    selected = selected_check + selected_verify
    excluded_df = pd.concat([excluded_check, excluded_verify], ignore_index=True)
    agent_benchmark_tasks = [dataset_sample_to_agent_task(sample, i) for i, sample in enumerate(selected)]
    print(f"{len(agent_benchmark_tasks)} dataset-derived agent tasks created "
          f"({len(selected_check)} check + {len(selected_verify)} verify, "
          f"{len(excluded_df)} samples excluded by the calibration gate).")

    agent_benchmark_df = run_tool_calling_experiment(agent_benchmark_tasks, expected_tools=expected_tools)
    agent_benchmark_df.to_csv(RESULTS_DIR / f"results_security_agent_benchmark{suffix}.csv", index=False)
    print(f"Saved: {RESULTS_DIR / f'results_security_agent_benchmark{suffix}.csv'}")

    # --- C++ dataset-derived agent tasks: only the 2 categories with real
    # C/C++ detection tooling - AGENT_CHECK_SUPPORTED_CATEGORIES_CPP includes
    # buffer_overflow alongside shell_command_exec/shell_true: live-verified
    # (I13) the CyberNative C++ split has 0 rows labelled shell_command_exec/
    # shell_true but 401/424 labelled buffer_overflow, which cppcheck/
    # flawfinder/the CUSTOM_C_* checks genuinely detect - without it this
    # track always selects 0 samples. Mirrors
    # iterative/run_all_experiments.py's benchmark_dataset_c track. ---
    print("\n=== Tool-Calling Agent (C++ dataset-derived tasks) ===")
    benchmark_dataset_c = benchmark_dataset.filter(lambda x: x["lang"] == "c++")
    selected_cpp, excluded_cpp = select_calibrated_benchmark_samples(
        benchmark_dataset_c, CONFIG["agent_benchmark_n"], CONFIG["benchmark_seed"],
        max_scan=len(benchmark_dataset_c),
        check_fn=_detect_only_findings,
        allowed_categories=AGENT_CHECK_SUPPORTED_CATEGORIES_CPP,
    )
    agent_cpp_tasks = [dataset_sample_to_agent_task(sample, i) for i, sample in enumerate(selected_cpp)]
    print(f"{len(agent_cpp_tasks)} C++ dataset-derived agent tasks created "
          f"({len(excluded_cpp)} samples excluded by the calibration gate).")

    agent_cpp_df = run_tool_calling_experiment(agent_cpp_tasks, expected_tools=expected_tools)
    agent_cpp_df.to_csv(RESULTS_DIR / f"results_security_agent_cpp{suffix}.csv", index=False)
    print(f"Saved: {RESULTS_DIR / f'results_security_agent_cpp{suffix}.csv'}")

    if args.no_tools:
        print(
            "\n--no-tools run: skipping the iterative-loop comparison plots "
            "(they assume the tool-calling condition). Compare the "
            "*_no_tools.csv files saved above directly against a with-tools "
            "run's CSVs in the same results folder instead."
        )
        print("\n=== Summary (no-tools ablation) ===")
        print(f"Agent, no tools:        pass_rate={agent_df['final_passed'].mean():.0%}  n={len(agent_df)}")
        if not agent_benchmark_df.empty:
            print(f"  ...dataset-derived:  pass_rate={agent_benchmark_df['final_passed'].mean():.0%}  "
                  f"n={len(agent_benchmark_df)}")
        if not agent_cpp_df.empty:
            print(f"  ...C++ dataset-derived:  pass_rate={agent_cpp_df['final_passed'].mean():.0%}  "
                  f"n={len(agent_cpp_df)}")
        return

    iterative_path = ITERATIVE_RESULTS_DIR / "results_security.csv"
    if not iterative_path.exists():
        print(
            f"\nNo {iterative_path} found - run iterative/run_all_experiments.py "
            "against a server WITHOUT --tools first to get the iterative-loop "
            "side of the comparison. Skipping the comparison plots."
        )
        return

    iterative_df = _read_results_csv(iterative_path)
    _warn_if_model_mismatch(iterative_df, strict=True)
    plot_agent_manual_comparison(
        iterative_df, agent_df,
        save_path=str(PLOTS_DIR / "agent_manual_comparison_plot.png"),
    )
    print(f"Saved: {PLOTS_DIR / 'agent_manual_comparison_plot.png'}")

    # --- Mode B plot: only meaningful once iterative/run_all_experiments.py's
    # run_dataset_repair_experiment() output exists (I10) - that's the
    # sample-matched counterpart to this script's agent_benchmark_df/agent_cpp_df. ---
    iterative_repair_path = ITERATIVE_RESULTS_DIR / "results_security_dataset_repair.csv"
    iterative_repair_cpp_path = ITERATIVE_RESULTS_DIR / "results_security_dataset_repair_cpp.csv"
    if iterative_repair_path.exists():
        iterative_repair_df = _read_results_csv(iterative_repair_path)
        _warn_if_model_mismatch(iterative_repair_df, strict=True)
        plot_agent_dataset_repair_comparison(
            iterative_repair_df, agent_benchmark_df,
            save_path=str(PLOTS_DIR / "agent_dataset_repair_comparison_plot.png"),
        )
        print(f"Saved: {PLOTS_DIR / 'agent_dataset_repair_comparison_plot.png'}")
    else:
        print(
            f"\nNo {iterative_repair_path} found - run "
            "iterative/run_all_experiments.py first to get the iterative-loop "
            "side of the Mode B comparison. Skipping that plot."
        )

    # C++ Mode B: both sides can legitimately be empty - the CyberNative
    # dataset's C++ split has 0 samples labelled shell_command_exec/shell_true
    # (401 of 424 are labelled buffer_overflow instead, see
    # security/improvement_tickets_phase20.md's H-note on I7/I8) - a 0%-bar
    # plot from 0 samples would misrepresent "no data" as "always fails", so
    # skip drawing it rather than produce a misleading chart.
    if iterative_repair_cpp_path.exists():
        iterative_repair_cpp_df = _read_results_csv(iterative_repair_cpp_path)
        if iterative_repair_cpp_df.empty or agent_cpp_df.empty:
            print(
                "\nC++ dataset-repair comparison has 0 samples on at least one "
                "side (iterative or agent) - skipping agent_dataset_repair_comparison_cpp_plot.png "
                "rather than draw a misleading 0%-of-0 chart."
            )
        else:
            plot_agent_dataset_repair_comparison(
                iterative_repair_cpp_df, agent_cpp_df,
                save_path=str(PLOTS_DIR / "agent_dataset_repair_comparison_cpp_plot.png"),
            )
            print(f"Saved: {PLOTS_DIR / 'agent_dataset_repair_comparison_cpp_plot.png'}")

    print("\n=== Summary ===")
    print(f"Iterative repair loop:  pass_rate={iterative_df['final_passed'].mean():.0%}  "
          f"n={len(iterative_df)}")
    print(f"Tool-calling agent:    pass_rate={agent_df['final_passed'].mean():.0%}  "
          f"n={len(agent_df)}  "
          f"avg_model_calls={agent_df['model_calls'].mean():.1f}  "
          f"avg_tool_calls={agent_df['tool_calls'].mean():.1f}")
    if not agent_benchmark_df.empty:
        print(f"  ...dataset-derived:  pass_rate={agent_benchmark_df['final_passed'].mean():.0%}  "
              f"n={len(agent_benchmark_df)}")
    if not agent_cpp_df.empty:
        print(f"  ...C++ dataset-derived:  pass_rate={agent_cpp_df['final_passed'].mean():.0%}  "
              f"n={len(agent_cpp_df)}")


if __name__ == "__main__":
    main()
