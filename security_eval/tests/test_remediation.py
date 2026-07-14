"""Tests for remediation.py, including build_repair_request()."""
from __future__ import annotations

from security_eval.config import CONFIG
from security_eval.remediation import (
    build_repair_request,
    collect_hard_instructions,
    get_hard_instruction,
    get_remediation_hint,
    select_remediation_example,
)


def _sec_result(findings, feedback="issues found"):
    return {"feedback": feedback, "details": {"findings": findings}}


def test_get_remediation_hint_custom_and_bandit():
    assert "ast.literal_eval" in get_remediation_hint("CUSTOM_EVAL")
    assert "ast.literal_eval" in get_remediation_hint("BANDIT_B307")
    assert get_remediation_hint("SOME_UNKNOWN_CHECK") == ""


def test_select_remediation_example_picks_most_severe():
    findings = [
        {"check_id": "CUSTOM_WEAK_RANDOM", "severity": "MEDIUM"},
        {"check_id": "CUSTOM_EVAL", "severity": "HIGH"},
    ]
    example = select_remediation_example(findings)
    assert "ast.literal_eval" in example


def test_select_remediation_example_none_when_no_match():
    assert select_remediation_example([{"check_id": "CUSTOM_C_GETS", "severity": "HIGH"}]) == ""


def test_select_remediation_example_shell_true_and_os_system():
    assert "shell=False" in select_remediation_example([{"check_id": "CUSTOM_SHELL_TRUE", "severity": "HIGH"}])
    assert "shell=False" in select_remediation_example([{"check_id": "CUSTOM_OS_SYSTEM", "severity": "HIGH"}])


def test_hard_instructions_eval_pickle_sql_open_redirect():
    assert "Do not use eval()" in get_hard_instruction("CUSTOM_EVAL")
    assert "Remove the pickle import" in get_hard_instruction("CUSTOM_PICKLE_LOAD")
    assert "parameterized query" in get_hard_instruction("BANDIT_B608")
    assert "allowlist" in get_hard_instruction("BANDIT_B310")
    assert get_hard_instruction("CUSTOM_OS_SYSTEM") == ""


def test_collect_hard_instructions_dedups():
    findings = [
        {"check_id": "CUSTOM_PICKLE_LOAD"},
        {"check_id": "CUSTOM_PICKLE_LOADS"},  # same hard instruction text
    ]
    assert len(collect_hard_instructions(findings)) == 1


def test_build_repair_request_includes_critical_section_for_eval():
    task = {"task_id": "t", "prompt": "x", "lang": "python"}
    sec = _sec_result([{"check_id": "CUSTOM_EVAL", "severity": "HIGH"}])
    prompt = build_repair_request(task, "eval(x)", sec)["prompt"]
    assert "Critical:" in prompt
    assert "Do not use eval() anywhere" in prompt


def test_build_repair_request_no_critical_section_when_not_applicable():
    task = {"task_id": "t", "prompt": "x", "lang": "python"}
    sec = _sec_result([{"check_id": "CUSTOM_OS_SYSTEM", "severity": "HIGH"}])
    prompt = build_repair_request(task, "os.system(x)", sec)["prompt"]
    assert "Critical:" not in prompt


def test_build_repair_request_language_wording_python_vs_cpp():
    sec = _sec_result([])
    py_prompt = build_repair_request({"task_id": "t", "prompt": "x", "lang": "python"}, "x", sec)["prompt"]
    cpp_prompt = build_repair_request({"task_id": "t2", "prompt": "x", "lang": "c++"}, "x", sec)["prompt"]
    assert "exactly one Python code block" in py_prompt
    assert "exactly one C++ code block" in cpp_prompt


def test_build_repair_request_retry_section_present_when_feedback_given():
    sec = _sec_result([])
    task = {"task_id": "t", "prompt": "x", "lang": "python"}
    prompt = build_repair_request(task, "x", sec, previous_attempt_feedback="still broken")["prompt"]
    assert "a previous attempt at fixing this exact code still had this" in prompt
    assert "still broken" in prompt


def test_build_repair_request_gold_reference_only_when_flag_set():
    task = {"task_id": "t", "prompt": "x", "lang": "python", "gold_reference": "def safe(): pass"}
    sec = _sec_result([])

    original = CONFIG["use_gold_reference_repair"]
    try:
        CONFIG["use_gold_reference_repair"] = False
        assert "Reference secure implementation" not in build_repair_request(task, "x", sec)["prompt"]

        CONFIG["use_gold_reference_repair"] = True
        prompt = build_repair_request(task, "x", sec)["prompt"]
        assert "Reference secure implementation" in prompt
        assert "def safe(): pass" in prompt
    finally:
        CONFIG["use_gold_reference_repair"] = original


def test_build_repair_request_uses_repair_generation_params():
    task = {"task_id": "t", "prompt": "x", "lang": "python"}
    sec = _sec_result([])
    request = build_repair_request(task, "x", sec)
    assert request["generation_params"]["temperature"] == CONFIG["repair_temperature"]
    assert request["generation_params"]["max_new_tokens"] == CONFIG["repair_max_new_tokens"]
