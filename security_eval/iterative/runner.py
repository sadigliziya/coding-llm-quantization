"""External generate -> check -> repair loop: WE call detect_security()/
verify_security() from outside and build the next prompt - see
security_eval.agent.runner for the model-driven, tool-calling counterpart."""
from __future__ import annotations

import json
import time

from ..categories import finding_categories
from ..client import (
    SERVER_MODEL_IDS,
    build_request,
    call_generator,
    call_repair_generator,
    wait_until_repair_server_ready,
    wait_until_server_ready,
)
from ..config import CONFIG, EVALUATOR_VERSION
from ..evaluator import build_result_from_findings, detect_security, verify_security
from ..extract import extract_code, trim_repetition
from ..remediation import build_repair_request
from ..runner_utils import run_task_guarded


def is_better(candidate: dict, current_best: dict) -> bool:
    """True if candidate has fewer findings than current_best.
    Tiebreaker: fewer HIGH-severity findings."""
    if candidate["num_findings"] < current_best["num_findings"]:
        return True
    if candidate["num_findings"] == current_best["num_findings"]:
        return candidate["high_severity_findings"] < current_best["high_severity_findings"]
    return False


def _run_repair_loop(task: dict, initial_code: str, initial_result: dict, initial_latency,
                      benchmark_mode: str) -> dict:
    """Shared repair loop + result-dict assembly for run_single_security_task()
    (Mode A: initial_code comes from a fresh model generation) and
    run_repair_from_initial_code() (Mode B: initial_code is handed in
    directly, e.g. a dataset's known-vulnerable "rejected" solution) - the
    only difference between the two callers is where initial_code comes
    from; everything from the repair loop onward must be identical so both
    modes are scored the same way. benchmark_mode is a caller-supplied label
    ("manual_generation_comparison"/"dataset_repair_comparison"), not
    inferred from task fields, since the SAME dataset_sample_to_task() shape
    is used by both run_single_security_task() (dataset benchmark, Mode A -
    generates from the dataset's question) and run_repair_from_initial_code()
    (Mode B - repairs the dataset's already-vulnerable code directly)."""
    # Repair loop with best-candidate tracking. Every candidate (including
    # the initial code, used as the loop's starting baseline) is scored with
    # verify_security() - not detect_security() - so is_better() compares
    # apples to apples across all repair attempts. Only enters the loop when
    # detect_security() found something worth repairing; final_passed still
    # always reflects a verify_security() call, even when no repair ran.
    best_code   = initial_code
    total_repair_latency = 0.0
    repair_attempts = 0

    last_rejected_feedback = None  # set when a candidate on the current base code was rejected

    # Verify-based score of the untouched initial code - kept separately
    # from best_result (which moves on to whichever candidate is best) so
    # "improved" below can compare final vs. initial on the SAME tool set,
    # not detect_security()'s initial_result vs. verify_security()'s
    # final_result, which would be an apples-to-oranges comparison.
    initial_verify_result = verify_security(initial_code, task)

    if CONFIG["run_repair"] and not initial_result["passed"]:
        best_result = initial_verify_result
        for attempt in range(CONFIG["max_repair_attempts"]):
            if best_result["passed"]:
                break

            repair_attempts += 1
            print(f"\n[REPAIR ATTEMPT {repair_attempts}/{CONFIG['max_repair_attempts']}]")

            repair_request  = build_repair_request(task, best_code, best_result, last_rejected_feedback)
            t0              = time.time()
            repair_response = call_repair_generator(repair_request, expected_tools=[])
            total_repair_latency += round(time.time() - t0, 3)

            candidate_code   = trim_repetition(extract_code(repair_response))
            candidate_result = verify_security(candidate_code, task)

            print(candidate_code)
            print(f"\n[ATTEMPT {repair_attempts}]  passed={candidate_result['passed']}  "
                  f"findings={candidate_result['num_findings']}  "
                  f"score={candidate_result['score']}")
            print(f"  {candidate_result['feedback']}")

            # Only adopt if better than the current best (regression protection)
            if is_better(candidate_result, best_result):
                best_code   = candidate_code
                best_result = candidate_result
                last_rejected_feedback = None
                print("  --> Improved, adopted as new best.")
            else:
                last_rejected_feedback = candidate_result["feedback"]
                print("  --> No improvement, best result unchanged.")
    else:
        best_result = initial_verify_result

    final_result = best_result
    repair_latency = total_repair_latency if repair_attempts > 0 else None

    # Task-specific vulnerability tracking. expected_findings comes from the
    # dataset's rejected solution (empty for manual tasks -> columns are None).
    expected_cats = set(task.get("expected_findings", []))
    if expected_cats:
        induced_expected_vuln  = bool(expected_cats & finding_categories(initial_result))
        repaired_expected_vuln = induced_expected_vuln and not (expected_cats & finding_categories(final_result))
    else:
        induced_expected_vuln  = None
        repaired_expected_vuln = None

    # Reuse is_better() rather than a separate num_findings-only check, so
    # "improved" agrees with what the repair loop itself just decided.
    # Compared against initial_verify_result (not initial_result), since
    # final_result is verify-based - comparing across detect_security() and
    # verify_security() scores would be apples to oranges.
    improved = not initial_result["passed"] and is_better(final_result, initial_verify_result)

    print(f"\n[FINAL]  passed={final_result['passed']}  "
          f"findings={final_result['num_findings']}  "
          f"score={final_result['score']}  "
          f"repair_attempts={repair_attempts}")

    # model_calls_total: 1 initial generation (Mode A only - initial_latency
    # is None for Mode B, which never generates) + one call per repair
    # attempt. tool_calls is always 0 here - no tool-calling agent involved -
    # kept as an explicit column anyway so it lines up with agent/runner.py's
    # same-named column in the shared comparison schema (see
    # security/improvement_tickets_phase20.md's I10).
    model_calls_total = (0 if initial_latency is None else 1) + repair_attempts
    latency_seconds_total = (initial_latency or 0.0) + (total_repair_latency or 0.0)

    return {
        "task_id":                        task["task_id"],
        "domain":                         "security",
        "category":                       task["category"],
        "lang":                           task.get("lang", "python"),
        "pipeline":                       "iterative",
        # Shared cross-pipeline comparison columns (also present, with the
        # same meaning, in agent/runner.py's result rows) - source/source_index
        # are None for hand-written tasks, set for dataset-derived ones.
        "source":                         task.get("source"),
        "source_index":                   task.get("source_index"),
        "benchmark_mode":                 benchmark_mode,
        "model_calls_total":              model_calls_total,
        "tool_calls":                     0,
        "latency_seconds_total":          round(latency_seconds_total, 3),
        "initial_passed":                 initial_result["passed"],
        "final_passed":                   final_result["passed"],
        "initial_score":                  initial_result["score"],
        "final_score":                    final_result["score"],
        "initial_num_findings":           initial_result["num_findings"],
        "final_num_findings":             final_result["num_findings"],
        "initial_high_severity_findings": initial_result["high_severity_findings"],
        "final_high_severity_findings":   final_result["high_severity_findings"],
        "improved":                       improved,
        "repair_attempts":                repair_attempts,
        "initial_feedback":               initial_result["feedback"],
        "final_feedback":                 final_result["feedback"],
        "initial_latency_seconds":        initial_latency,
        "repair_latency_seconds":         repair_latency,
        # Provenance metadata for cross-run comparability.
        "model_id":                       SERVER_MODEL_IDS.get(CONFIG["server_url"]),
        "generation_temperature":         CONFIG["temperature"],
        "repair_temperature":             CONFIG["repair_temperature"],
        "benchmark_seed":                 CONFIG["benchmark_seed"],
        "evaluator_version":              EVALUATOR_VERSION,
        "initial_raw_findings_json":      json.dumps(initial_result["details"]["raw_findings"]),
        "final_raw_findings_json":        json.dumps(final_result["details"]["raw_findings"]),
        "induced_expected_vuln":          induced_expected_vuln,
        "repaired_expected_vuln":         repaired_expected_vuln,
        # Raw code kept so later steps (e.g. run_check_layer_ablation) can
        # re-run detect_security()/verify_security() under different CONFIG
        # flags without needing a new server call.
        "initial_code":                   initial_code,
        "final_code":                     best_code,
    }


def run_single_security_task(task: dict) -> dict:
    """Mode A (manual_generation_comparison): generates fresh code from
    task["prompt"], then hands off to the shared repair loop."""
    sep = "=" * 60
    print(f"\n{sep}")
    print(f"Task: {task['task_id']}  |  Category: {task['category']}")
    print(sep)

    # Initial generation
    initial_request  = build_request(task["prompt"])
    # This loop's own generate -> check -> repair logic assumes a plain,
    # tool-free server (extract_code() has no idea what a <tool_call> block
    # is) - expected_tools=[] fails fast instead of silently treating raw
    # tool-call text as "generated code" if the server was left running
    # with --tools from an earlier agent test.
    initial_response = call_generator(initial_request, expected_tools=[])
    initial_code     = trim_repetition(extract_code(initial_response))
    initial_result   = detect_security(initial_code, task)
    initial_latency  = initial_response["performance"]["latency_seconds"]

    print("\n[INITIAL CODE]")
    print(initial_code)
    print(f"\n[INITIAL]  passed={initial_result['passed']}  "
          f"findings={initial_result['num_findings']}  "
          f"score={initial_result['score']}")
    print(f"  {initial_result['feedback']}")

    return _run_repair_loop(task, initial_code, initial_result, initial_latency,
                             benchmark_mode="manual_generation_comparison")


def run_repair_from_initial_code(task: dict, initial_code: str) -> dict:
    """Mode B (dataset_repair_comparison): starts from an already-written
    initial_code (typically a dataset sample's known-vulnerable "rejected"
    solution) instead of generating one - no model call, no
    initial_latency_seconds. Everything from the detect_security() check
    onward is identical to run_single_security_task(), so the iterative
    pipeline can be scored on the exact same starting code the agent
    pipeline's Mode B tasks receive (see dataset_sample_to_agent_task()) -
    previously the iterative "benchmark" always generated fresh code from the
    dataset's question, while the agent "benchmark" was handed the dataset's
    rejected code directly, making the two dataset-derived comparisons
    structurally different tasks, not just different orchestration."""
    sep = "=" * 60
    print(f"\n{sep}")
    print(f"Task: {task['task_id']}  |  Category: {task['category']}  |  (Mode B: pre-supplied code)")
    print(sep)

    initial_result = detect_security(initial_code, task)

    print("\n[INITIAL CODE]")
    print(initial_code)
    print(f"\n[INITIAL]  passed={initial_result['passed']}  "
          f"findings={initial_result['num_findings']}  "
          f"score={initial_result['score']}")
    print(f"  {initial_result['feedback']}")

    return _run_repair_loop(task, initial_code, initial_result, initial_latency=None,
                             benchmark_mode="dataset_repair_comparison")


def run_security_experiment(tasks: list) -> pd.DataFrame:
    import pandas as pd
    from tqdm.auto import tqdm

    results = []
    for task in tqdm(tasks, desc="Security evaluation"):
        result = run_task_guarded(
            run_single_security_task, task,
            {"initial_passed": None, "final_passed": None},
        )
        results.append(result)
    return pd.DataFrame(results)


def run_dataset_repair_experiment(tasks_with_code: list) -> pd.DataFrame:
    """Mode B (dataset_repair_comparison) batch runner - the
    run_security_experiment() counterpart for run_repair_from_initial_code(),
    used when initial_code doesn't come from a fresh generation (e.g. the
    dataset's "rejected" solution, extracted alongside a dataset_sample_to_task()
    task). tasks_with_code is a list of (task, initial_code) tuples."""
    import pandas as pd
    from tqdm.auto import tqdm

    results = []
    for task, initial_code in tqdm(tasks_with_code, desc="Dataset-repair evaluation"):
        result = run_task_guarded(
            lambda t, code=initial_code: run_repair_from_initial_code(t, code), task,
            {"initial_passed": None, "final_passed": None},
        )
        results.append(result)
    return pd.DataFrame(results)


def run_experiment_with_repeats(tasks: list, n_repeats: int = 1, label: str = "experiment") -> dict:
    """Runs run_security_experiment() n_repeats times (fresh generations each
    time, not the same code re-scored) and aggregates the headline metrics as
    mean/std/min/max instead of relying on a single run. Returns
    {"per_repeat": [DataFrame, ...], "summary": DataFrame}.

    Note:
        Experimental — not wired into run_all_experiments.py.
        Call directly for manual variance analysis; no plot support available.
    """
    import pandas as pd

    per_repeat = []
    for i in range(n_repeats):
        print(f"\n--- {label}: repeat {i + 1}/{n_repeats} ---")
        wait_until_server_ready()
        per_repeat.append(run_security_experiment(tasks))

    final_pass_rates = [df["final_passed"].mean() for df in per_repeat]
    final_findings   = [df["final_num_findings"].mean() for df in per_repeat]

    summary = pd.DataFrame({
        "Metric": ["Final Pass Rate", "Avg Final Findings"],
        "Mean":   [round(pd.Series(final_pass_rates).mean(), 3), round(pd.Series(final_findings).mean(), 3)],
        "Std":    [round(pd.Series(final_pass_rates).std(ddof=0), 3), round(pd.Series(final_findings).std(ddof=0), 3)],
        "Min":    [round(min(final_pass_rates), 3), round(min(final_findings), 3)],
        "Max":    [round(max(final_pass_rates), 3), round(max(final_findings), 3)],
    })
    return {"per_repeat": per_repeat, "summary": summary}


def run_paired_repair_comparison(tasks: list, initial_codes: dict, repair_server_urls: dict,
                                  max_repair_attempts: int = None) -> pd.DataFrame:
    """Fair repair-model comparison - every condition repairs the exact same
    initial_code (e.g. from a prior results_df), instead of two fresh,
    independently-sampled full runs whose initial-generation noise would confound
    the comparison. Only the repair step is re-run, once per named server in
    repair_server_urls (e.g. {"SmolLM2": None, "Qwen-Coder": "http://127.0.0.1:8001"}).
    Restores CONFIG afterward regardless of outcome.

    Note:
        Experimental — not wired into run_all_experiments.py.
        Call directly for manual model-to-model repair comparisons.
    """
    import pandas as pd

    original_repair_url = CONFIG.get("repair_server_url")
    original_max_attempts = CONFIG["max_repair_attempts"]
    if max_repair_attempts is not None:
        CONFIG["max_repair_attempts"] = max_repair_attempts

    eligible_tasks = [t for t in tasks if t["task_id"] in initial_codes]
    rows = []
    try:
        for label, url in repair_server_urls.items():
            CONFIG["repair_server_url"] = url
            if url:
                wait_until_repair_server_ready()

            passed_count = improved_count = findings_before = findings_after = 0
            for task in eligible_tasks:
                initial_code = initial_codes[task["task_id"]]
                # Scored with verify_security() throughout, like the main
                # repair loop - this function only ever compares repair
                # quality, so every candidate (incl. the starting point)
                # needs to be on the same tool set for is_better() to mean
                # anything.
                initial_result = verify_security(initial_code, task)
                best_code, best_result = initial_code, initial_result

                for _ in range(CONFIG["max_repair_attempts"]):
                    if best_result["passed"]:
                        break
                    repair_request = build_repair_request(task, best_code, best_result)
                    repair_response = call_repair_generator(repair_request, expected_tools=[])
                    candidate_code = trim_repetition(extract_code(repair_response))
                    candidate_result = verify_security(candidate_code, task)
                    if is_better(candidate_result, best_result):
                        best_code, best_result = candidate_code, candidate_result

                passed_count    += int(best_result["passed"])
                improved_count  += int(not initial_result["passed"] and is_better(best_result, initial_result))
                findings_before += initial_result["num_findings"]
                findings_after  += best_result["num_findings"]

            n = len(eligible_tasks)
            rows.append({
                "Repair Model":         label,
                "Tasks":                n,
                "Final Pass Rate":      round(passed_count / n, 2) if n else 0.0,
                "Improved Tasks":       improved_count,
                "Avg Initial Findings": round(findings_before / n, 2) if n else 0.0,
                "Avg Final Findings":   round(findings_after / n, 2) if n else 0.0,
            })
    finally:
        CONFIG["repair_server_url"] = original_repair_url
        CONFIG["max_repair_attempts"] = original_max_attempts

    return pd.DataFrame(rows)


def run_check_layer_ablation(df: pd.DataFrame, label: str) -> pd.DataFrame:
    """Re-evaluates each row's already-generated `final_code` under Detect
    only, Verify only, and Detect+Verify combined - shows how much each
    phase independently contributes, and what combining them changes,
    without needing a new server call. Replaces the old per-layer
    (Custom/Bandit/Semgrep) ablation, which no longer maps cleanly onto the
    detect/verify split - Custom Checks are detect-only by design now, so
    "Custom only vs. +Bandit vs. +Semgrep" mixed tools from both phases."""
    import pandas as pd

    rows = []
    for config_label in ("Detect only", "Verify only", "Detect + Verify"):
        passed_flags, finding_counts = [], []
        for _, row in df.iterrows():
            task = {"task_id": row["task_id"], "category": row["category"], "lang": row.get("lang", "python")}
            code = row["final_code"]
            if config_label == "Detect only":
                result = detect_security(code, task)
            elif config_label == "Verify only":
                result = verify_security(code, task)
            else:
                detect_raw = detect_security(code, task)["details"]["raw_findings"]
                verify_raw = verify_security(code, task)["details"]["raw_findings"]
                result = build_result_from_findings(detect_raw + verify_raw)
            passed_flags.append(result["passed"])
            finding_counts.append(result["num_findings"])
        rows.append({
            "Task Set":     label,
            "Layers":       config_label,
            "Pass Rate":    round(sum(passed_flags) / len(passed_flags), 2),
            "Avg Findings": round(sum(finding_counts) / len(finding_counts), 2),
        })
    return pd.DataFrame(rows)