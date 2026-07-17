"""ReAct-style tool-calling agent orchestration: the MODEL decides, during a
single /generate request, whether and when to call check_security /
verify_security_fix - see security_eval.iterative.runner for the
code-orchestrated, generate -> check -> repair counterpart."""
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

# A task's category can come from any of three vocabularies - SECURITY_TASKS's
# (_CHECK_CATEGORIES/_VERIFY_CATEGORIES, e.g. "command_injection") for
# AGENT_ALL_TASKS, or the dataset's Python (AGENT_CHECK_SUPPORTED_CATEGORIES/
# AGENT_VERIFY_SUPPORTED_CATEGORIES, e.g. "shell_command_exec") or C++
# (AGENT_CHECK_SUPPORTED_CATEGORIES_CPP, e.g. "buffer_overflow") vocabulary
# for dataset_sample_to_agent_task(). None of the three overlap, so a plain
# union correctly resolves any of them. AGENT_CHECK_SUPPORTED_CATEGORIES_CPP
# was originally missing here (I13's buffer_overflow addition only touched
# dataset.py/run_agent_experiment.py, not this union) - meant
# required_primary_tool/called_required_tool silently came back None for
# every C++ dataset-repair row.
_ALL_CHECK_CATEGORIES = _CHECK_CATEGORIES | AGENT_CHECK_SUPPORTED_CATEGORIES | AGENT_CHECK_SUPPORTED_CATEGORIES_CPP
_ALL_VERIFY_CATEGORIES = _VERIFY_CATEGORIES | AGENT_VERIFY_SUPPORTED_CATEGORIES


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


def _required_primary_tool(category: str) -> str | None:
    """Which security tool this task's category is designed to require -
    check_security for Custom-Check-detectable categories, verify_security_fix
    for Bandit/Semgrep-only categories. None if the category isn't recognized
    by either vocabulary (shouldn't happen for tasks actually routed through
    AGENT_ALL_TASKS/dataset_sample_to_agent_task())."""
    if category in _ALL_CHECK_CATEGORIES:
        return "check_security"
    if category in _ALL_VERIFY_CATEGORIES:
        return "verify_security_fix"
    return None


def _tool_was_called(conversation: list, tool_name: str) -> bool:
    """True if tool_name appears ANYWHERE in the conversation's tool calls -
    unlike _last_security_tool_used(), which only looks at the most recent
    one. Used for called_required_tool: a model that called the right tool
    early, then called a different one last, should still count as compliant
    for having used the required tool at all."""
    for turn in conversation:
        if turn.get("role") != "assistant":
            continue
        for call in turn.get("tool_calls") or []:
            if call.get("function", {}).get("name") == tool_name:
                return True
    return False


# Which tools a server MUST have for the tool-calling agent flows to make
# sense - checked once per server via client.py's expected_tools.
AGENT_TOOLS_EXPECTED = ["check_security", "verify_security_fix"]


def run_tool_calling_experiment(tasks: list, expected_tools: list | None = None) -> "pd.DataFrame":
    """The ReAct-style counterpart to run_security_experiment(): one
    /generate call per task, letting the MODEL itself decide whether and when
    to call check_security / verify_security_fix during generation.

    expected_tools defaults to AGENT_TOOLS_EXPECTED (the normal tool-calling
    condition). Pass [] to run the SAME tasks/prompts against a server
    started WITHOUT --tools - a no-tools ablation that isolates whether a
    pass-rate difference vs. the iterative loop comes from tool access itself
    or just from the agent pipeline's different task framing. client.py's
    expected_tools check still fires in that case, so a server that was
    accidentally left with --tools enabled fails fast rather than silently
    producing a mislabeled comparison.

    Scores the final code with verify_security() - the same function the
    iterative loop uses for its own final_passed - so results here are
    directly comparable to run_security_experiment()'s output."""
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
    response = call_generator(request, expected_tools=expected_tools)
    code     = trim_repetition(extract_code(response))
    result   = verify_security(code, task)
    perf     = response["performance"]

    last_tool_name = _last_security_tool_used(response["conversation"], ("check_security", "verify_security_fix"))

    # Tool-compliance metrics: final_passed=True alone doesn't show whether
    # the model actually used the tools as designed (e.g. calling
    # check_security on a sql_injection task, which it cannot detect, would
    # still let a lucky/coincidentally-clean final code pass without ever
    # exercising the right tool). called_any_security_tool deliberately
    # checks last_tool_name (only check_security/verify_security_fix), not a
    # raw tool_calls count, since that count can include non-security tools
    # like execute_python/execute_cpp.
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
            # Always compared against verify_security() - the same function
            # that decides final_passed - regardless of which tool the
            # model called. Comparing against whichever tool the model used
            # would agree by construction (check_security IS detect_security()
            # internally now), making this column meaningless.
            checked_result = verify_security(last_checked_code, task)
            tool_evaluator_agree = (tool_reported_clean == checked_result["passed"])
            tool_checked_final_code = (last_checked_code.strip() == code.strip())

    # benchmark_mode mirrors iterative/runner.py's same-named column:
    # dataset_sample_to_agent_task() tasks carry "source" (set to
    # DATASET_NAME) and hand the model already-vulnerable code to repair -
    # the same dataset_repair_comparison semantics as
    # run_repair_from_initial_code() on the iterative side. AGENT_ALL_TASKS
    # entries never carry "source" -> manual_generation_comparison.
    benchmark_mode = "dataset_repair_comparison" if task.get("source") else "manual_generation_comparison"

    return {
        "task_id":                 task["task_id"],
        "domain":                  "security",
        "category":                task["category"],
        "lang":                    task.get("lang", "python"),
        "pipeline":                "agent",
        # Shared cross-pipeline comparison columns (also present, with the
        # same meaning, in iterative/runner.py's result rows).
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
        # No discrete "repair attempt" concept for the agent (it's one
        # continuous generation, not a code-orchestrated retry loop) - None
        # rather than a misleading number; tool_calls is the closest agent
        # equivalent of repair effort.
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
        # The server's actual --max-tool-iterations, from /health - lets the
        # tool-call budget be read back from the CSV instead of only living
        # in whatever CLI flag the server happened to be started with.
        "tool_iteration_budget":   SERVER_MAX_TOOL_ITERATIONS.get(CONFIG["server_url"]),
        "generation_temperature":  CONFIG["agent_temperature"],
        "evaluator_version":       EVALUATOR_VERSION,
        "raw_findings_json":       json.dumps(result["details"]["raw_findings"]),
        "code":                    code,
    }
