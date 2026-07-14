"""
Security evaluation axis: runs the ReAct-style tool-calling agent
(run_tool_calling_experiment()) against AGENT_ALL_TASKS (all 10 vulnerability
categories from SECURITY_TASKS, split by which tool can detect them -
AGENT_CHECK_TASKS for the 6 Custom-Check-detectable categories,
AGENT_VERIFY_TASKS for the 4 Bandit/Semgrep-only categories) and compares it
with the existing iterative generate -> check -> repair loop's results.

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

Reads the iterative loop's results from security_eval/iterative/results/
results_security.csv (written by a prior iterative/run_all_experiments.py run
against a server WITHOUT --tools) for the comparison. Writes
security_eval/agent/results/results_security_agent.csv and
security_eval/agent/plots/security_agent_comparison_plot.png.
"""
from __future__ import annotations

import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent.parent
RESULTS_DIR = THIS_DIR / "results"
PLOTS_DIR = THIS_DIR / "plots"
ITERATIVE_RESULTS_DIR = THIS_DIR.parent / "iterative" / "results"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd  # noqa: E402

from security_eval import (  # noqa: E402
    AGENT_CHECK_SUPPORTED_CATEGORIES,
    AGENT_CHECK_TASKS,
    AGENT_VERIFY_TASKS,
    CONFIG,
    _custom_check_only_findings,
    dataset_sample_to_agent_check_task,
    load_benchmark_dataset,
    run_tool_calling_experiment,
    select_calibrated_benchmark_samples,
    wait_until_server_ready,
)
from security_eval.client import SERVER_MODEL_IDS  # noqa: E402
from security_eval.plotting import plot_agent_comparison  # noqa: E402

# All 10 hand-written agent tasks: check_security tasks for the 6
# Custom-Checks-detectable categories + verify_security_fix tasks for the 4
# Bandit/Semgrep-only categories. Matches SECURITY_TASKS's full 10-category
# coverage for a fair apples-to-apples comparison with the iterative loop.
AGENT_ALL_TASKS = AGENT_CHECK_TASKS + AGENT_VERIFY_TASKS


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


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    wait_until_server_ready()

    print("\n=== Tool-Calling Agent (all 10 categories) ===")
    agent_df = run_tool_calling_experiment(AGENT_ALL_TASKS)
    agent_df.to_csv(RESULTS_DIR / "results_security_agent.csv", index=False)
    print(f"Saved: {RESULTS_DIR / 'results_security_agent.csv'}")

    # --- Dataset-derived agent tasks: same 6 categories AGENT_CHECK_TASKS
    # covers, filtered by the Custom-Checks-only calibration gate so
    # check_security's "clean" verdicts are meaningful here. ---
    print("\n=== Tool-Calling Agent (dataset-derived tasks) ===")
    benchmark_dataset = load_benchmark_dataset()
    benchmark_dataset_py = benchmark_dataset.filter(lambda x: x["lang"] == "python")
    selected, excluded_df = select_calibrated_benchmark_samples(
        benchmark_dataset_py, CONFIG["agent_benchmark_n"], CONFIG["benchmark_seed"],
        max_scan=len(benchmark_dataset_py),
        check_fn=_custom_check_only_findings,
        allowed_categories=AGENT_CHECK_SUPPORTED_CATEGORIES,
    )
    agent_benchmark_tasks = [dataset_sample_to_agent_check_task(sample, i) for i, sample in enumerate(selected)]
    print(f"{len(agent_benchmark_tasks)} dataset-derived agent tasks created "
          f"({len(excluded_df)} samples excluded by the calibration gate).")

    agent_benchmark_df = run_tool_calling_experiment(agent_benchmark_tasks)
    agent_benchmark_df.to_csv(RESULTS_DIR / "results_security_agent_benchmark.csv", index=False)
    print(f"Saved: {RESULTS_DIR / 'results_security_agent_benchmark.csv'}")

    iterative_path = ITERATIVE_RESULTS_DIR / "results_security.csv"
    if not iterative_path.exists():
        print(
            f"\nNo {iterative_path} found - run iterative/run_all_experiments.py "
            "against a server WITHOUT --tools first to get the iterative-loop "
            "side of the comparison. Skipping the comparison plot."
        )
        return

    iterative_df = pd.read_csv(iterative_path)
    _warn_if_model_mismatch(iterative_df, strict=True)
    plot_agent_comparison(
        iterative_df, agent_df, agent_benchmark_df,
        save_path=str(PLOTS_DIR / "security_agent_comparison_plot.png"),
    )
    print(f"Saved: {PLOTS_DIR / 'security_agent_comparison_plot.png'}")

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


if __name__ == "__main__":
    main()
