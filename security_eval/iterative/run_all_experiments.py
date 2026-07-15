"""
Runs the full security evaluation pipeline against a live inference server.

Start the server first (see inference_server/demo/README.md), then:

    python security_eval/iterative/run_all_experiments.py

Writes results_security.csv, results_security_benchmark.csv,
results_security_cpp.csv, results_security_dataset_repair.csv,
results_security_dataset_repair_cpp.csv into security_eval/iterative/results/,
and all plots (including security_comparison_plot.png) into
security_eval/iterative/plots/.

results_security_dataset_repair(_cpp).csv (Mode B) uses the SAME selection
parameters (n, seed, check_fn, allowed_categories) as
agent/run_agent_experiment.py's dataset-derived Mode B tasks, so both
pipelines draw the identical dataset rows (verifiable via the source_index
column) - unlike results_security_benchmark.csv/results_security_cpp.csv
(Mode A: generates fresh code from the dataset's question), which has no
agent-side counterpart to compare against.
"""
from __future__ import annotations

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
RESULTS_DIR = scoped_dir(THIS_DIR / "results")
PLOTS_DIR = scoped_dir(THIS_DIR / "plots")

from security_eval import (  # noqa: E402
    AGENT_CHECK_SUPPORTED_CATEGORIES,
    AGENT_CHECK_SUPPORTED_CATEGORIES_CPP,
    AGENT_VERIFY_SUPPORTED_CATEGORIES,
    CONFIG,
    EVALUATOR_VERSION,
    SECURITY_TASKS,
    _detect_only_findings,
    _verify_only_findings,
    calibrate_evaluator,
    dataset_sample_to_task,
    load_benchmark_dataset,
    report_evaluator_availability,
    run_check_layer_ablation,
    run_dataset_repair_experiment,
    run_security_experiment,
    select_calibrated_benchmark_samples,
    wait_until_server_ready,
)
from security_eval.extract import extract_code
from security_eval.plotting import plot_comparison, plot_findings_by_category, plot_findings_by_tool


def _print_calibration(dataset, results_dir: Path) -> None:
    """Runs evaluator calibration, prints results, and saves calibration.csv.
    Skips the calibration run (but still prints) if calibration.csv already
    exists with the same evaluator_version - useful when re-running plots or
    the ablation after an earlier full run, avoiding a repeated dataset scan."""
    print("\n=== Evaluator Calibration ===")
    calibration_path = results_dir / "calibration.csv"

    if calibration_path.exists():
        existing = pd.read_csv(calibration_path)
        if (
            "evaluator_version" in existing.columns
            and existing["evaluator_version"].iloc[0] == EVALUATOR_VERSION
        ):
            print(f"(Skipped - calibration.csv already exists for evaluator_version={EVALUATOR_VERSION})")
            print(existing.drop(columns=["evaluator_version"]).to_string(index=False))
            return

    calibration_df, fp_examples, fp_categories = calibrate_evaluator(dataset)
    calibration_df["evaluator_version"] = EVALUATOR_VERSION
    calibration_df.to_csv(calibration_path, index=False)
    print(f"Saved: {calibration_path}")
    print(calibration_df.drop(columns=["evaluator_version"]).to_string(index=False))
    if fp_categories:
        print("\nFalse-positive findings on SAFE code, by check:")
        for check_id, cnt in sorted(fp_categories.items(), key=lambda kv: -kv[1]):
            print(f"  {check_id}: {cnt}")
    if fp_examples:
        print(f"\n({len(fp_examples)} false-positive example(s) found - "
              "check calibration.csv's fp_examples column for details)")


def _build_tasks(dataset, lang_dataset, label: str) -> tuple[list, pd.DataFrame]:
    selected, excluded_df = select_calibrated_benchmark_samples(
        lang_dataset, CONFIG["benchmark_n"], CONFIG["benchmark_seed"]
    )
    tasks = [dataset_sample_to_task(sample, i) for i, sample in enumerate(selected)]
    print(f"{len(tasks)} {label} benchmark tasks created "
          f"({len(excluded_df)} samples excluded by the calibration gate).")
    return tasks, excluded_df


def _build_dataset_repair_tasks(lang_dataset, allowed_categories, check_fn, label: str) -> tuple[list, pd.DataFrame]:
    """Mode B task builder - same selection call shape as
    agent/run_agent_experiment.py's dataset-derived tasks (same n, seed,
    max_scan, check_fn, allowed_categories), so both pipelines draw the
    identical dataset rows given the same lang_dataset. Unlike _build_tasks()
    (which only carries the dataset's prompt/question), this also extracts
    the sample's known-vulnerable "rejected" code, since run_dataset_repair_experiment()
    needs it as the starting point - it does not generate anything."""
    selected, excluded_df = select_calibrated_benchmark_samples(
        lang_dataset, CONFIG["agent_benchmark_n"], CONFIG["benchmark_seed"],
        max_scan=len(lang_dataset), check_fn=check_fn, allowed_categories=allowed_categories,
    )
    tasks_with_code = []
    for i, sample in enumerate(selected):
        task = dataset_sample_to_task(sample, i)
        code = extract_code({"conversation": [{"role": "assistant", "content": str(sample.get("rejected", ""))}]})
        tasks_with_code.append((task, code))
    print(f"{len(tasks_with_code)} {label} dataset-repair tasks created "
          f"({len(excluded_df)} samples excluded by the calibration gate).")
    return tasks_with_code, excluded_df


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    wait_until_server_ready()
    report_evaluator_availability()

    # --- Dataset + calibration ---
    benchmark_dataset = load_benchmark_dataset()
    benchmark_dataset_py = benchmark_dataset.filter(lambda x: x["lang"] == "python")
    benchmark_dataset_c = benchmark_dataset.filter(lambda x: x["lang"] == "c++")
    _print_calibration(benchmark_dataset, RESULTS_DIR)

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
    ablation_df = pd.concat([ablation_manual, ablation_benchmark], ignore_index=True)
    ablation_df.to_csv(RESULTS_DIR / "results_security_ablation.csv", index=False)
    print(f"Saved: {RESULTS_DIR / 'results_security_ablation.csv'}")
    print(ablation_df.to_string(index=False))

    # --- C++ benchmark tasks ---
    print("\n=== C++ Benchmark Tasks ===")
    results_cpp_df = run_security_experiment(benchmark_tasks_c)
    results_cpp_df.to_csv(RESULTS_DIR / "results_security_cpp.csv", index=False)
    print(f"Saved: {RESULTS_DIR / 'results_security_cpp.csv'}")

    # --- Dataset repair comparison (Mode B) - same selection as
    # agent/run_agent_experiment.py's dataset-derived tasks, so both
    # pipelines repair the identical starting code (verify via source_index).
    # Covers all 10 categories (check + verify), unlike the Mode A benchmark
    # above which is restricted to whatever the dataset happens to contain. ---
    print("\n=== Dataset Repair Comparison (Mode B) ===")
    repair_tasks_check, excluded_repair_check = _build_dataset_repair_tasks(
        benchmark_dataset_py, AGENT_CHECK_SUPPORTED_CATEGORIES, _detect_only_findings, "Python check-category",
    )
    repair_tasks_verify, excluded_repair_verify = _build_dataset_repair_tasks(
        benchmark_dataset_py, AGENT_VERIFY_SUPPORTED_CATEGORIES, _verify_only_findings, "Python verify-category",
    )
    results_dataset_repair_df = run_dataset_repair_experiment(repair_tasks_check + repair_tasks_verify)
    results_dataset_repair_df.to_csv(RESULTS_DIR / "results_security_dataset_repair.csv", index=False)
    print(f"Saved: {RESULTS_DIR / 'results_security_dataset_repair.csv'}")

    # AGENT_CHECK_SUPPORTED_CATEGORIES_CPP includes buffer_overflow alongside
    # shell_command_exec/shell_true - live-verified (I13) the CyberNative C++
    # split has 0 rows labelled shell_command_exec/shell_true but 401/424
    # labelled buffer_overflow, which cppcheck/flawfinder/the CUSTOM_C_*
    # checks genuinely detect - without it this track always selects 0 samples.
    repair_tasks_cpp, excluded_repair_cpp = _build_dataset_repair_tasks(
        benchmark_dataset_c, AGENT_CHECK_SUPPORTED_CATEGORIES_CPP, _detect_only_findings, "C++ check-category",
    )
    results_dataset_repair_cpp_df = run_dataset_repair_experiment(repair_tasks_cpp)
    results_dataset_repair_cpp_df.to_csv(RESULTS_DIR / "results_security_dataset_repair_cpp.csv", index=False)
    print(f"Saved: {RESULTS_DIR / 'results_security_dataset_repair_cpp.csv'}")

    # --- Plots ---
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
    for label, df in (
        ("Manual", results_df), ("Benchmark", results_benchmark_df), ("C++", results_cpp_df),
        ("Dataset Repair", results_dataset_repair_df), ("Dataset Repair C++", results_dataset_repair_cpp_df),
    ):
        if df.empty:
            print(f"{label:<19} no tasks ran (0 rows - see the calibration-gate exclusions above)")
            continue
        print(f"{label:<19} initial_pass={df['initial_passed'].mean():.0%}  "
              f"final_pass={df['final_passed'].mean():.0%}  n={len(df)}")
    excluded_by_evaluator_calibration = pd.concat(
        [excluded_by_evaluator_calibration, excluded_repair_check, excluded_repair_verify, excluded_repair_cpp],
        ignore_index=True,
    )
    print(f"Excluded by calibration gate: {len(excluded_by_evaluator_calibration)} samples")


if __name__ == "__main__":
    main()
