"""
One-off script to regenerate results_security_agent_cpp.csv (and the
comparison plot if the iterative fix-up already ran), without re-running
the full run_agent_experiment.py.

Background: an old run predates the AGENT_CHECK_SUPPORTED_CATEGORIES_CPP fix
(I13) — the C++ split had 0 matching rows, wrote an empty CSV, then crashed
the plot step. Delete this script once both C++ files are regenerated.

Start the server with --tools check_security verify_security_fix, then:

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

# Nested under $SECURITY_RUN_TAG if set, so fix-up results land in the same folder as the original run.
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

    # Draw the C++ comparison plot if the iterative fix-up already ran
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
