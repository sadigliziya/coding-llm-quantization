"""ReAct-style tool-calling agent orchestration: the MODEL decides, during a
single /generate request, whether and when to call check_security /
verify_security_fix - see security_eval.iterative.runner for the
code-orchestrated, generate -> check -> repair counterpart."""
from __future__ import annotations

import json

from ..client import SERVER_MODEL_IDS, build_request, call_generator
from ..config import CONFIG, EVALUATOR_VERSION
from ..evaluator import verify_security
from ..extract import extract_code, trim_repetition
from ..runner_utils import run_task_guarded


def _last_tool_output(conversation: list, tool_name: str) -> str | None:
    """The content of the most recent role="tool" turn matching tool_name, or
    None if that tool was never called this run."""
    for turn in reversed(conversation):
        if turn.get("role") == "tool" and turn.get("name") == tool_name:
            return turn.get("content")
    return None


def _last_tool_call_code(conversation: list, tool_name: str) -> str | None:
    """The `code` argument of the most recent tool_calls entry naming
    tool_name - i.e. what the model actually handed the tool, not the tool's
    response. None if that tool was never called this run."""
    for turn in reversed(conversation):
        if turn.get("role") != "assistant":
            continue
        for call in turn.get("tool_calls") or []:
            fn = call.get("function", {})
            if fn.get("name") == tool_name:
                return fn.get("arguments", {}).get("code")
    return None


def _last_security_tool_used(conversation: list, tool_names: tuple) -> str | None:
    """Which of tool_names was called most recently in this conversation, or
    None if none of them were ever called."""
    for turn in reversed(conversation):
        if turn.get("role") != "assistant":
            continue
        for call in turn.get("tool_calls") or []:
            name = call.get("function", {}).get("name")
            if name in tool_names:
                return name
    return None


def _tool_output_is_clean(tool_name: str, tool_output: str) -> bool:
    """check_security and verify_security_fix use different "all clear"
    wording - this normalizes both to one bool."""
    if tool_name == "check_security":
        return tool_output == "No security issues found."
    return "no blocking issues found" in tool_output


# Which tools a server MUST have for the tool-calling agent flows to make
# sense - checked once per server via client.py's expected_tools.
AGENT_TOOLS_EXPECTED = ["check_security", "verify_security_fix"]


def run_tool_calling_experiment(tasks: list) -> "pd.DataFrame":
    """The ReAct-style counterpart to run_security_experiment(): one
    /generate call per task, letting the MODEL itself decide whether and when
    to call check_security / verify_security_fix during generation.

    Scores the final code with verify_security() - the same function the
    iterative loop uses for its own final_passed - so results here are
    directly comparable to run_security_experiment()'s output."""
    import pandas as pd
    from tqdm.auto import tqdm

    results = []
    for task in tqdm(tasks, desc="Tool-calling agent evaluation"):
        result = run_task_guarded(_run_tool_calling_task, task, {"final_passed": None})
        results.append(result)
    return pd.DataFrame(results)


def _run_tool_calling_task(task: dict) -> dict:
    """One task through the tool-calling agent - the per-task body of
    run_tool_calling_experiment(), split out so it can be wrapped in a
    try/except per task instead of one call killing the whole batch."""
    # agent_max_new_tokens is higher than the iterative loop's max_new_tokens:
    # a model that narrates its plan before acting needs more budget to still
    # reach a tool call within the same generation. Configurable via CONFIG
    # so both values can be adjusted together for fair comparisons.
    request  = build_request(
        task["prompt"],
        generation_params={
            "max_new_tokens": CONFIG["agent_max_new_tokens"],
            "temperature":    CONFIG["agent_temperature"],
        },
    )
    response = call_generator(request, expected_tools=AGENT_TOOLS_EXPECTED)
    code     = trim_repetition(extract_code(response))
    result   = verify_security(code, task)
    perf     = response["performance"]

    last_tool_name = _last_security_tool_used(response["conversation"], ("check_security", "verify_security_fix"))

    if last_tool_name is None:
        tool_reported_clean = tool_evaluator_agree = tool_checked_final_code = None
    else:
        tool_output = _last_tool_output(response["conversation"], last_tool_name)
        last_checked_code = _last_tool_call_code(response["conversation"], last_tool_name)
        if tool_output is None or last_checked_code is None:
            tool_reported_clean = tool_evaluator_agree = tool_checked_final_code = None
        else:
            tool_reported_clean = _tool_output_is_clean(last_tool_name, tool_output)
            # Always compared against verify_security() - the same function
            # that decides final_passed - regardless of which tool the
            # model called. Comparing against whichever tool the model used
            # would agree by construction (check_security IS detect_security()
            # internally now), making this column meaningless.
            checked_result = verify_security(last_checked_code, task)
            tool_evaluator_agree = (tool_reported_clean == checked_result["passed"])
            tool_checked_final_code = (last_checked_code.strip() == code.strip())

    return {
        "task_id":                 task["task_id"],
        "domain":                  "security",
        "category":                task["category"],
        "lang":                    task.get("lang", "python"),
        "pipeline":                "agent",
        "final_passed":            result["passed"],
        "score":                   result["score"],
        "num_findings":            result["num_findings"],
        "high_severity_findings":  result["high_severity_findings"],
        "feedback":                result["feedback"],
        "tool_reported_clean":     tool_reported_clean,
        "tool_evaluator_agree":    tool_evaluator_agree,
        "tool_checked_final_code": tool_checked_final_code,
        "last_verification_tool":  last_tool_name,
        "latency_seconds":         perf.get("latency_seconds"),
        "model_calls":             perf.get("model_calls"),
        "tool_calls":              perf.get("tool_calls"),
        "model_id":                SERVER_MODEL_IDS.get(CONFIG["server_url"]),
        "generation_temperature":  CONFIG["agent_temperature"],
        "evaluator_version":       EVALUATOR_VERSION,
        "raw_findings_json":       json.dumps(result["details"]["raw_findings"]),
        "code":                    code,
    }
