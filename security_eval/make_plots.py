"""
Regenerates the security plots from already-saved results CSVs, without a
server, model, or re-running the experiment. Use this to change colors/style
- edit the COLORS dict below (or pass your own) and re-run.

    python security_eval/make_plots.py

Reads:  security_eval/results/results_security.csv,
        security_eval/results/results_security_benchmark.csv,
        security_eval/results/results_security_cpp.csv (skipped with a
        message if missing - not every run necessarily produces C++ results)
Writes into security_eval/plots/: security_comparison_plot.png,
        security_findings_by_category_manual.png,
        security_findings_by_category_benchmark.png,
        security_findings_by_category_cpp.png (only if the C++ CSV exists),
        security_findings_by_tool_manual.png,
        security_findings_by_tool_benchmark.png,
        security_findings_by_tool_cpp.png (only if the C++ CSV exists)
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

import pandas as pd

from security_eval.plotting import plot_comparison, plot_findings_by_category, plot_findings_by_tool

# Edit these to restyle the plots without touching plotting.py.
COLORS = {
    "initial": None,  # None = matplotlib's default color cycle
    "final":   None,
}


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    results_df = pd.read_csv(RESULTS_DIR / "results_security.csv")
    results_benchmark_df = pd.read_csv(RESULTS_DIR / "results_security_benchmark.csv")

    plot_findings_by_category(
        results_df, label="Manual (Python)", colors=COLORS,
        save_path=str(PLOTS_DIR / "security_findings_by_category_manual.png"),
    )
    print(f"Plot saved: {PLOTS_DIR / 'security_findings_by_category_manual.png'}")

    plot_findings_by_category(
        results_benchmark_df, label="Benchmark (Python)", colors=COLORS,
        save_path=str(PLOTS_DIR / "security_findings_by_category_benchmark.png"),
    )
    print(f"Plot saved: {PLOTS_DIR / 'security_findings_by_category_benchmark.png'}")

    plot_findings_by_tool(
        results_df, label="Manual (Python)", colors=COLORS,
        save_path=str(PLOTS_DIR / "security_findings_by_tool_manual.png"),
    )
    print(f"Plot saved: {PLOTS_DIR / 'security_findings_by_tool_manual.png'}")

    plot_findings_by_tool(
        results_benchmark_df, label="Benchmark (Python)", colors=COLORS,
        save_path=str(PLOTS_DIR / "security_findings_by_tool_benchmark.png"),
    )
    print(f"Plot saved: {PLOTS_DIR / 'security_findings_by_tool_benchmark.png'}")

    cpp_path = RESULTS_DIR / "results_security_cpp.csv"
    if cpp_path.exists():
        results_cpp_df = pd.read_csv(cpp_path)
        plot_findings_by_category(
            results_cpp_df, label="Benchmark (C++)", colors=COLORS,
            save_path=str(PLOTS_DIR / "security_findings_by_category_cpp.png"),
        )
        print(f"Plot saved: {PLOTS_DIR / 'security_findings_by_category_cpp.png'}")

        plot_findings_by_tool(
            results_cpp_df, label="Benchmark (C++)", colors=COLORS,
            save_path=str(PLOTS_DIR / "security_findings_by_tool_cpp.png"),
        )
        print(f"Plot saved: {PLOTS_DIR / 'security_findings_by_tool_cpp.png'}")
    else:
        print(f"Skipped C++ plots: {cpp_path} not found.")

    plot_comparison(
        results_df, results_benchmark_df, colors=COLORS,
        save_path=str(PLOTS_DIR / "security_comparison_plot.png"),
    )
    print(f"Plot saved: {PLOTS_DIR / 'security_comparison_plot.png'}")


if __name__ == "__main__":
    main()
