"""
One-off fix-up script: regenerates ONLY results_security_agent_cpp.csv (and,
if the iterative-side fix-up already ran, agent_dataset_repair_comparison_cpp_plot.png),
without re-running the rest of run_agent_experiment.py.

Why this exists: a prior run_agent_experiment.py run predates the
AGENT_CHECK_SUPPORTED_CATEGORIES_CPP fix (security/improvement_tickets_phase20.md's
I13) - the CyberNative C++ split has 0 rows labelled shell_command_exec/
shell_true, so that run's C++ track always selected 0 samples and wrote an
empty (header-less) CSV, which then crashed the plot section on read-back
(also fixed - see _read_results_csv() in run_agent_experiment.py). Delete
this script once you've confirmed both C++ files (this one, and
iterative/fix_cpp_dataset_repair.py's) are regenerated with real data - it's
not part of the regular pipeline.

Start the server WITH --tools check_security verify_security_fix (same as
run_agent_experiment.py), then:

    python security_eval/agent/fix_cpp_dataset_repair.py
"""
from __future__ import annotations

import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from security_eval.paths import scoped_dir  # noqa: E402

# scoped_dir() nests these under $SECURITY_RUN_TAG if set, matching
# run_agent_experiment.py, so a fix-up run lands in - and reads from - the
# same model's folder.
RESULTS_DIR = scoped_dir(THIS_DIR / "results")
PLOTS_DIR = scoped_dir(THIS_DIR / "plots")
ITERATIVE_RESULTS_DIR = scoped_dir(THIS_DIR.parent / "iterative" / "results")

from security_eval import (  # noqa: E402
    AGENT_CHECK_SUPPORTED_CATEGORIES_CPP,
    CONFIG,
    _detect_only_findings,
    dataset_sample_to_agent_task,
    load_benchmark_dataset,
    run_tool_calling_experiment,
    select_calibrated_benchmark_samples,
    wait_until_server_ready,
)
from security_eval.agent.run_agent_experiment import _read_results_csv, _warn_if_tool_budget_mismatch  # noqa: E402
from security_eval.plotting import plot_agent_dataset_repair_comparison  # noqa: E402


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    wait_until_server_ready()
    _warn_if_tool_budget_mismatch()

    benchmark_dataset = load_benchmark_dataset()
    benchmark_dataset_c = benchmark_dataset.filter(lambda x: x["lang"] == "c++")

    print("\n=== Tool-Calling Agent (C++ dataset-derived tasks, fix-up) ===")
    selected_cpp, excluded_cpp = select_calibrated_benchmark_samples(
        benchmark_dataset_c, CONFIG["agent_benchmark_n"], CONFIG["benchmark_seed"],
        max_scan=len(benchmark_dataset_c),
        check_fn=_detect_only_findings,
        allowed_categories=AGENT_CHECK_SUPPORTED_CATEGORIES_CPP,
    )
    agent_cpp_tasks = [dataset_sample_to_agent_task(sample, i) for i, sample in enumerate(selected_cpp)]
    print(f"{len(agent_cpp_tasks)} C++ dataset-derived agent tasks created "
          f"({len(excluded_cpp)} samples excluded by the calibration gate).")

    agent_cpp_df = run_tool_calling_experiment(agent_cpp_tasks)
    out_path = RESULTS_DIR / "results_security_agent_cpp.csv"
    agent_cpp_df.to_csv(out_path, index=False)
    print(f"Saved: {out_path}")

    if agent_cpp_df.empty:
        print("\nWARNING: still 0 rows - something else is wrong, investigate before relying on this file.")
        return
    print(f"final_pass={agent_cpp_df['final_passed'].mean():.0%}  n={len(agent_cpp_df)}")

    # Bonus: draw the C++ comparison plot too, if the iterative side's
    # fix-up already produced a non-empty results_security_dataset_repair_cpp.csv.
    iterative_repair_cpp_path = ITERATIVE_RESULTS_DIR / "results_security_dataset_repair_cpp.csv"
    if iterative_repair_cpp_path.exists():
        iterative_repair_cpp_df = _read_results_csv(iterative_repair_cpp_path)
        if not iterative_repair_cpp_df.empty:
            plot_path = PLOTS_DIR / "agent_dataset_repair_comparison_cpp_plot.png"
            plot_agent_dataset_repair_comparison(iterative_repair_cpp_df, agent_cpp_df, save_path=str(plot_path))
            print(f"Saved: {plot_path}")
        else:
            print(
                f"\n{iterative_repair_cpp_path} is still empty - run "
                "iterative/fix_cpp_dataset_repair.py first to get the iterative "
                "side of the C++ Mode B plot."
            )
    else:
        print(
            f"\nNo {iterative_repair_cpp_path} found - run "
            "iterative/fix_cpp_dataset_repair.py first to get the iterative "
            "side of the C++ Mode B plot."
        )


if __name__ == "__main__":
    main()
