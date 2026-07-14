"""Tests for the RELATIONSHIP between iterative.tasks.SECURITY_TASKS and
agent.tasks.AGENT_CHECK_TASKS/build_check_task_prompt() (the task set for the
tool-calling agent, distinct from SECURITY_TASKS because check_security can
only detect a subset of the 10 categories) - kept at the tests/ root rather
than under tests/iterative/ or tests/agent/ since it's inherently about how
the two task sets relate, not about either one alone."""
from __future__ import annotations

from security_eval.agent.tasks import AGENT_CHECK_TASKS, build_check_task_prompt
from security_eval.custom_checks import run_custom_security_checks
from security_eval.iterative.tasks import SECURITY_TASKS


def test_agent_check_tasks_has_six_entries():
    assert len(AGENT_CHECK_TASKS) == 6


def test_agent_check_tasks_categories_are_unique():
    categories = [t["category"] for t in AGENT_CHECK_TASKS]
    assert len(categories) == len(set(categories))


def test_agent_check_tasks_categories_are_a_subset_of_security_tasks():
    # AGENT_CHECK_TASKS is deliberately a subset - only categories
    # check_security's Custom Checks can actually detect (no Bandit/Semgrep).
    manual_categories = {t["category"] for t in SECURITY_TASKS}
    agent_categories = {t["category"] for t in AGENT_CHECK_TASKS}
    assert agent_categories <= manual_categories
    # And it must exclude the four categories with no custom check at all.
    assert agent_categories.isdisjoint(
        {"path_traversal", "sql_injection", "unsafe_file_write", "open_redirect"}
    )


def test_agent_check_tasks_prompts_ask_for_check_security():
    for task in AGENT_CHECK_TASKS:
        assert "check_security" in task["prompt"]
        assert "```python" in task["prompt"]


def test_agent_check_tasks_embedded_code_actually_triggers_a_custom_check():
    # Each task's code snippet must be genuinely vulnerable in the category
    # it claims - otherwise the "agent didn't fix it" signal would be
    # meaningless (nothing to fix in the first place).
    for task in AGENT_CHECK_TASKS:
        code = task["prompt"].split("```python\n", 1)[1].split("```", 1)[0]
        findings = run_custom_security_checks(code, "python")
        assert findings, f"{task['task_id']} ({task['category']}) has no findings in its own code"


def test_build_check_task_prompt_embeds_code_verbatim():
    prompt = build_check_task_prompt("def f():\n    return 1\n")
    assert "def f():\n    return 1\n" in prompt
    assert "check_security" in prompt


def test_security_tasks_and_agent_check_tasks_have_distinct_task_id_prefixes():
    # Result CSVs from both experiments could plausibly be concatenated for
    # a report - distinct id prefixes (sec_ vs agent_) keep rows attributable.
    assert all(t["task_id"].startswith("sec_") for t in SECURITY_TASKS)
    assert all(t["task_id"].startswith("agent_") for t in AGENT_CHECK_TASKS)
