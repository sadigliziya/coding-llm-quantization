"""
Runs the ReAct-style tool-calling agent in two modes and compares it against
the iterative generate → check → repair loop.

Mode A: all 12 hand-written tasks (AGENT_ALL_TASKS), same prompts as
SECURITY_TASKS — both pipelines write code from scratch, verify_security()
judges the final result.

Mode B: dataset-derived tasks from CyberNative's already-vulnerable
("rejected") code, covering all 10 categories, plus a separate C++ track.

Needs a server started WITH --tools (unlike iterative/run_all_experiments.py):

    python -m inference_server --model-id Qwen/Qwen2.5-1.5B-Instruct \
        --device cpu --dtype bfloat16 --max-tool-iterations 3 \
        --tools check_security verify_security_fix

--max-tool-iterations 3 matches CONFIG["max_repair_attempts"] so both
pipelines have the same budget.

    python security_eval/agent/run_agent_experiment.py

Pass --no-tools to run the same tasks against a server started WITHOUT
--tools — isolates whether a pass-rate gap comes from tool access itself or
just different task framing. Writes *_no_tools.csv files and skips the
comparison plots.

Reads iterative results from security_eval/iterative/results/ for comparison.
Writes CSVs to security_eval/agent/results/ and plots to security_eval/agent/plots/.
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

# Nested under $SECURITY_RUN_TAG if set, so different models' runs don't overwrite each other.
# ITERATIVE_RESULTS_DIR gets the same tag so comparison plots read the right model's iterative results.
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


def _warn_if_model_mismatch(iterative_df: pd.DataFrame, strict: bool = False) -> None:
    """Warns when the iterative and agent runs used different models."""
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
    """Like pd.read_csv(), but returns an empty DataFrame instead of crashing."""
    import pandas as pd

    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _warn_if_tool_budget_mismatch() -> None:
    """Warns if the server's --max-tool-iterations doesn't match CONFIG["max_repair_attempts"],
    which would make the pipeline comparison unfair."""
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
            "Run against a server started WITHOUT --tools — a no-tools ablation. "
            "The server must actually be started without --tools or the run aborts. "
            "Output files get a '_no_tools' suffix; comparison plots are skipped."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> None:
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

    # Mode B: two separate calibrated selections (check + verify categories),
    # each gated by the eligibility check that matches that category's tool.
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

    # C++ Mode B: buffer_overflow must stay in AGENT_CHECK_SUPPORTED_CATEGORIES_CPP 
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

    # Mode B plot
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

    # C++ Mode B: skip if either side is empty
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
