"""
Runs the full security evaluation pipeline against a live inference server.

Start the server first (see inference_server/demo/README.md), then:

    python security_eval/run_all_experiments.py

Writes results_security.csv, results_security_benchmark.csv,
results_security_cpp.csv into security_eval/results/, and all plots
(including security_comparison_plot.png) into security_eval/plots/.
"""
from __future__ import annotations

import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
RESULTS_DIR = THIS_DIR / "results"
PLOTS_DIR = THIS_DIR / "plots"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd  # noqa: E402

from security_eval import (  # noqa: E402
    CONFIG,
    SECURITY_TASKS,
    calibrate_evaluator,
    dataset_sample_to_task,
    load_benchmark_dataset,
    report_evaluator_availability,
    run_check_layer_ablation,
    run_security_experiment,
    select_calibrated_benchmark_samples,
    wait_until_server_ready,
)
from security_eval.plotting import plot_comparison, plot_findings_by_category, plot_findings_by_tool


def _print_calibration(dataset) -> None:
    print("\n=== Evaluator Calibration ===")
    calibration_df, fp_examples, fp_categories = calibrate_evaluator(dataset)
    print(calibration_df.to_string(index=False))
    if fp_categories:
        print("\nFalse-positive findings on SAFE code, by check:")
        for check_id, cnt in sorted(fp_categories.items(), key=lambda kv: -kv[1]):
            print(f"  {check_id}: {cnt}")


def _build_tasks(dataset, lang_dataset, label: str) -> tuple[list, pd.DataFrame]:
    selected, excluded_df = select_calibrated_benchmark_samples(
        lang_dataset, CONFIG["benchmark_n"], CONFIG["benchmark_seed"]
    )
    tasks = [dataset_sample_to_task(sample, i) for i, sample in enumerate(selected)]
    print(f"{len(tasks)} {label} benchmark tasks created "
          f"({len(excluded_df)} samples excluded by the calibration gate).")
    return tasks, excluded_df


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    wait_until_server_ready()
    report_evaluator_availability()

    # --- Dataset + calibration (before any experiment, per the same
    # reasoning as the notebook: know the evaluator's trustworthiness before
    # trusting any results) ---
    benchmark_dataset = load_benchmark_dataset()
    benchmark_dataset_py = benchmark_dataset.filter(lambda x: x["lang"] == "python")
    benchmark_dataset_c = benchmark_dataset.filter(lambda x: x["lang"] == "c++")
    _print_calibration(benchmark_dataset)

    benchmark_tasks, excluded_py = _build_tasks(benchmark_dataset, benchmark_dataset_py, "Python")
    benchmark_tasks_c, excluded_c = _build_tasks(benchmark_dataset, benchmark_dataset_c, "C++")
    excluded_by_evaluator_calibration = pd.concat([excluded_py, excluded_c], ignore_index=True)

    # --- Manual tasks ---
    print("\n=== Manual Tasks ===")
    results_df = run_security_experiment(SECURITY_TASKS)
    results_df.to_csv(RESULTS_DIR / "results_security.csv", index=False)
    print(f"Saved: {RESULTS_DIR / 'results_security.csv'}")

    # --- Python benchmark tasks ---
    print("\n=== Python Benchmark Tasks ===")
    results_benchmark_df = run_security_experiment(benchmark_tasks)
    results_benchmark_df.to_csv(RESULTS_DIR / "results_security_benchmark.csv", index=False)
    print(f"Saved: {RESULTS_DIR / 'results_security_benchmark.csv'}")

    # --- Check-layer ablation ---
    print("\n=== Check-Layer Ablation ===")
    ablation_manual = run_check_layer_ablation(results_df, "Manual")
    ablation_benchmark = run_check_layer_ablation(results_benchmark_df, "Benchmark")
    print(pd.concat([ablation_manual, ablation_benchmark], ignore_index=True).to_string(index=False))

    # --- C++ benchmark tasks ---
    print("\n=== C++ Benchmark Tasks ===")
    results_cpp_df = run_security_experiment(benchmark_tasks_c)
    results_cpp_df.to_csv(RESULTS_DIR / "results_security_cpp.csv", index=False)
    print(f"Saved: {RESULTS_DIR / 'results_security_cpp.csv'}")

    # --- Plots ---
    # A terminal script has no inline display - every plot needs an explicit
    # save_path or it's silently lost. One findings-by-category plot per task
    # set: their category names come from different sources (hand-written
    # task names vs. normalized dataset labels) and aren't directly
    # comparable, so this is intentionally three plots, not one merged chart.
    plot_findings_by_category(
        results_df, label="Manual (Python)",
        save_path=str(PLOTS_DIR / "security_findings_by_category_manual.png"),
    )
    plot_findings_by_category(
        results_benchmark_df, label="Benchmark (Python)",
        save_path=str(PLOTS_DIR / "security_findings_by_category_benchmark.png"),
    )
    plot_findings_by_category(
        results_cpp_df, label="Benchmark (C++)",
        save_path=str(PLOTS_DIR / "security_findings_by_category_cpp.png"),
    )
    # Same three-way split for "which tool caught it" - see
    # plot_findings_by_tool()'s docstring for why this uses raw findings.
    plot_findings_by_tool(
        results_df, label="Manual (Python)",
        save_path=str(PLOTS_DIR / "security_findings_by_tool_manual.png"),
    )
    plot_findings_by_tool(
        results_benchmark_df, label="Benchmark (Python)",
        save_path=str(PLOTS_DIR / "security_findings_by_tool_benchmark.png"),
    )
    plot_findings_by_tool(
        results_cpp_df, label="Benchmark (C++)",
        save_path=str(PLOTS_DIR / "security_findings_by_tool_cpp.png"),
    )
    plot_comparison(
        results_df, results_benchmark_df,
        save_path=str(PLOTS_DIR / "security_comparison_plot.png"),
    )
    print(f"Saved: {PLOTS_DIR / 'security_findings_by_category_manual.png'}")
    print(f"Saved: {PLOTS_DIR / 'security_findings_by_category_benchmark.png'}")
    print(f"Saved: {PLOTS_DIR / 'security_findings_by_category_cpp.png'}")
    print(f"Saved: {PLOTS_DIR / 'security_findings_by_tool_manual.png'}")
    print(f"Saved: {PLOTS_DIR / 'security_findings_by_tool_benchmark.png'}")
    print(f"Saved: {PLOTS_DIR / 'security_findings_by_tool_cpp.png'}")
    print(f"Saved: {PLOTS_DIR / 'security_comparison_plot.png'}")

    # --- Summary ---
    print("\n=== Summary ===")
    for label, df in (("Manual", results_df), ("Benchmark", results_benchmark_df), ("C++", results_cpp_df)):
        if df.empty:
            print(f"{label:<10} no tasks ran (0 rows - see the calibration-gate exclusions above)")
            continue
        print(f"{label:<10} initial_pass={df['initial_passed'].mean():.0%}  "
              f"final_pass={df['final_passed'].mean():.0%}  n={len(df)}")
    print(f"Excluded by calibration gate: {len(excluded_by_evaluator_calibration)} samples")


if __name__ == "__main__":
    main()
