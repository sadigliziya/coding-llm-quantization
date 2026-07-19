"""
One-off script to regenerate results_security_dataset_repair_cpp.csv without
re-running all of run_all_experiments.py.

Start the server WITHOUT --tools (same as run_all_experiments.py), then:

    python security_eval/iterative/fix_cpp_dataset_repair.py
"""
from __future__ import annotations

import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from security_eval.paths import scoped_dir  # noqa: E402

RESULTS_DIR = scoped_dir(THIS_DIR / "results")

from security_eval import (  # noqa: E402
    AGENT_CHECK_SUPPORTED_CATEGORIES_CPP,
    _detect_only_findings,
    load_benchmark_dataset,
    run_dataset_repair_experiment,
    wait_until_server_ready,
)
from security_eval.iterative.run_all_experiments import _build_dataset_repair_tasks  # noqa: E402


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    wait_until_server_ready()

    benchmark_dataset = load_benchmark_dataset()
    benchmark_dataset_c = benchmark_dataset.filter(lambda x: x["lang"] == "c++")

    print("\n=== C++ Dataset Repair (fix-up) ===")
    repair_tasks_cpp, excluded_repair_cpp = _build_dataset_repair_tasks(
        benchmark_dataset_c, AGENT_CHECK_SUPPORTED_CATEGORIES_CPP, _detect_only_findings, "C++ check-category",
    )
    results_dataset_repair_cpp_df = run_dataset_repair_experiment(repair_tasks_cpp)
    out_path = RESULTS_DIR / "results_security_dataset_repair_cpp.csv"
    results_dataset_repair_cpp_df.to_csv(out_path, index=False)
    print(f"Saved: {out_path}")

    if results_dataset_repair_cpp_df.empty:
        print("\nWARNING: still 0 rows - something else is wrong, investigate before relying on this file.")
    else:
        print(f"\nfinal_pass={results_dataset_repair_cpp_df['final_passed'].mean():.0%}  "
              f"n={len(results_dataset_repair_cpp_df)}")


if __name__ == "__main__":
    main()
