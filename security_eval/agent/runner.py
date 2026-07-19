"""ReAct-style tool-calling agent: the model decides within a single /generate
call whether and when to call check_security / verify_security_fix."""
from __future__ import annotations

import json

from ..client import SERVER_MAX_TOOL_ITERATIONS, SERVER_MODEL_IDS, build_request, call_generator
from ..config import CONFIG, EVALUATOR_VERSION
from ..evaluator import verify_security
from ..extract import extract_code, trim_repetition
from ..runner_utils import run_task_guarded
from .tasks import (
    AGENT_CHECK_SUPPORTED_CATEGORIES,
    AGENT_CHECK_SUPPORTED_CATEGORIES_CPP,
    AGENT_VERIFY_SUPPORTED_CATEGORIES,
    _CHECK_CATEGORIES,
    _VERIFY_CATEGORIES,
)

# Union of all categories
_ALL_CHECK_CATEGORIES = _CHECK_CATEGORIES | AGENT_CHECK_SUPPORTED_CATEGORIES | AGENT_CHECK_SUPPORTED_CATEGORIES_CPP
_ALL_VERIFY_CATEGORIES = _VERIFY_CATEGORIES | AGENT_VERIFY_SUPPORTED_CATEGORIES


def _last_tool_output(conversation: list, tool_name: str) -> str | None:
    """Content of the most recent role='tool' turn for tool_name, or None."""
    for turn in reversed(conversation):
        if turn.get("role") == "tool" and turn.get("name") == tool_name:
            return turn.get("content")
    return None


def _last_tool_call_code(conversation: list, tool_name: str) -> str | None:
    """The code argument from the model's most recent call to tool_name, or None."""
    for turn in reversed(conversation):
        if turn.get("role") != "assistant":
            continue
        for call in turn.get("tool_calls") or []:
            fn = call.get("function", {})
            if fn.get("name") == tool_name:
                return fn.get("arguments", {}).get("code")
    return None


def _last_security_tool_used(conversation: list, tool_names: tuple) -> str | None:
    """Whichever of tool_names was called most recently, or None."""
    for turn in reversed(conversation):
        if turn.get("role") != "assistant":
            continue
        for call in turn.get("tool_calls") or []:
            name = call.get("function", {}).get("name")
            if name in tool_names:
                return name
    return None


def _tool_output_is_clean(tool_name: str, tool_output: str) -> bool:
    """check_security and verify_security_fix phrase "all clear" differently,
    this just normalizes both to one bool."""
    if tool_name == "check_security":
        return tool_output == "No security issues found."
    return "no blocking issues found" in tool_output


def _required_primary_tool(category: str) -> str | None:
    """check_security for Custom-Check-detectable categories, verify_security_fix for the rest."""
    if category in _ALL_CHECK_CATEGORIES:
        return "check_security"
    if category in _ALL_VERIFY_CATEGORIES:
        return "verify_security_fix"
    return None


def _tool_was_called(conversation: list, tool_name: str) -> bool:
    """True if tool_name appears anywhere in the conversation (not just the most recent call)."""
    for turn in conversation:
        if turn.get("role") != "assistant":
            continue
        for call in turn.get("tool_calls") or []:
            if call.get("function", {}).get("name") == tool_name:
                return True
    return False


# Minimum tools a server needs for the agent flow
AGENT_TOOLS_EXPECTED = ["check_security", "verify_security_fix"]


def run_tool_calling_experiment(tasks: list, expected_tools: list | None = None) -> "pd.DataFrame":
    """ReAct counterpart to run_security_experiment(): one /generate call per task.
    Pass expected_tools=[] for a no-tools ablation (server started without --tools) —
    isolates whether a pass-rate gap vs. the iterative loop comes from tool access or
    task framing. The expected_tools check still runs, so a server accidentally left
    with tools on fails loudly. Final code is scored with verify_security(), same as
    the iterative loop, so results are directly comparable.
    """
    import pandas as pd
    from tqdm.auto import tqdm

    if expected_tools is None:
        expected_tools = AGENT_TOOLS_EXPECTED

    results = []
    for task in tqdm(tasks, desc="Tool-calling agent evaluation"):
        result = run_task_guarded(
            lambda t: _run_tool_calling_task(t, expected_tools), task, {"final_passed": None}
        )
        results.append(result)
    return pd.DataFrame(results)


def _run_tool_calling_task(task: dict, expected_tools: list) -> dict:
    """Runs one task — split out so a single bad task doesn't kill the whole batch."""
    # Higher token budget than the iterative loop: models that narrate before
    # acting need room to still reach a tool call. Lives in CONFIG so both stay in sync.
    request  = build_request(
        task["prompt"],
        generation_params={
            "max_new_tokens": CONFIG["agent_max_new_tokens"],
            "temperature":    CONFIG["agent_temperature"],
        },
    )
    response = call_generator(request, expected_tools=expected_tools)
    code     = trim_repetition(extract_code(response))
    result   = verify_security(code, task)
    perf     = response["performance"]

    last_tool_name = _last_security_tool_used(response["conversation"], ("check_security", "verify_security_fix"))

    # called_any_security_tool checks last_tool_name rather than raw tool_calls count,
    # since that count includes non-security tools 
    required_primary_tool = _required_primary_tool(task["category"])
    called_any_security_tool = last_tool_name is not None
    called_required_tool = (
        required_primary_tool is not None
        and _tool_was_called(response["conversation"], required_primary_tool)
    )

    if last_tool_name is None:
        tool_reported_clean = tool_evaluator_agree = tool_checked_final_code = None
    else:
        tool_output = _last_tool_output(response["conversation"], last_tool_name)
        last_checked_code = _last_tool_call_code(response["conversation"], last_tool_name)
        if tool_output is None or last_checked_code is None:
            tool_reported_clean = tool_evaluator_agree = tool_checked_final_code = None
        else:
            tool_reported_clean = _tool_output_is_clean(last_tool_name, tool_output)
            # Always checked against verify_security(), regardless of which
            # tool the model called
            checked_result = verify_security(last_checked_code, task)
            tool_evaluator_agree = (tool_reported_clean == checked_result["passed"])
            tool_checked_final_code = (last_checked_code.strip() == code.strip())

    # dataset_repair_comparison = model repairs already-vulnerable code
    benchmark_mode = "dataset_repair_comparison" if task.get("source") else "manual_generation_comparison"

    return {
        "task_id":                 task["task_id"],
        "domain":                  "security",
        "category":                task["category"],
        "lang":                    task.get("lang", "python"),
        "pipeline":                "agent",
        # Shared cross-pipeline columns
        "source":                  task.get("source"),
        "source_index":            task.get("source_index"),
        "benchmark_mode":          benchmark_mode,
        "final_score":             result["score"],
        "final_num_findings":      result["num_findings"],
        "final_high_severity_findings": result["high_severity_findings"],
        "final_feedback":          result["feedback"],
        "final_raw_findings_json": json.dumps(result["details"]["raw_findings"]),
        "final_code":              code,
        "model_calls_total":       perf.get("model_calls"),
        "latency_seconds_total":   perf.get("latency_seconds"),
        "repair_attempts":         None,
        "final_passed":            result["passed"],
        "score":                   result["score"],
        "num_findings":            result["num_findings"],
        "high_severity_findings":  result["high_severity_findings"],
        "feedback":                result["feedback"],
        "tool_reported_clean":     tool_reported_clean,
        "tool_evaluator_agree":    tool_evaluator_agree,
        "tool_checked_final_code": tool_checked_final_code,
        "last_verification_tool":  last_tool_name,
        "required_primary_tool":   required_primary_tool,
        "called_required_tool":    called_required_tool,
        "called_any_security_tool": called_any_security_tool,
        "latency_seconds":         perf.get("latency_seconds"),
        "model_calls":             perf.get("model_calls"),
        "tool_calls":              perf.get("tool_calls"),
        "model_id":                SERVER_MODEL_IDS.get(CONFIG["server_url"]),
        "tool_iteration_budget":   SERVER_MAX_TOOL_ITERATIONS.get(CONFIG["server_url"]),
        "generation_temperature":  CONFIG["agent_temperature"],
        "evaluator_version":       EVALUATOR_VERSION,
        "raw_findings_json":       json.dumps(result["details"]["raw_findings"]),
        "code":                    code,
    }
