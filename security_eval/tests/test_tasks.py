"""Tests for the RELATIONSHIP between iterative.tasks.SECURITY_TASKS and
agent.tasks.AGENT_CHECK_TASKS/build_check_task_prompt() (the task set for the
tool-calling agent, distinct from SECURITY_TASKS because check_security can
only detect a subset of the 10 categories) - kept at the tests/ root rather
than under tests/iterative/ or tests/agent/ since it's inherently about how
the two task sets relate, not about either one alone."""
from __future__ import annotations

from security_eval.agent.tasks import (
    AGENT_ALL_TASKS,
    AGENT_CHECK_TASKS,
    build_check_task_prompt,
    build_verify_task_prompt,
)
from security_eval.iterative.tasks import SECURITY_TASKS


def test_agent_check_tasks_has_eight_entries():
    # 6 check-detectable categories, 2 of which (command_injection,
    # shell_injection_subprocess) now have both a Python and a C++ variant.
    assert len(AGENT_CHECK_TASKS) == 8


def test_agent_check_tasks_category_lang_pairs_are_unique():
    # Category alone is no longer unique - command_injection and
    # shell_injection_subprocess each have a Python and a C++ task - but the
    # (category, lang) pair must still be.
    pairs = [(t["category"], t["lang"]) for t in AGENT_CHECK_TASKS]
    assert len(pairs) == len(set(pairs))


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
    # AGENT_CHECK_TASKS wraps a SECURITY_TASKS prompt with tool-calling
    # instructions (build_generate_and_check_prompt) - the model writes its
    # own code in the same generation and is instructed to call
    # check_security on it, rather than being handed a pre-written
    # vulnerable snippet to check (that form only exists for dataset-derived
    # tasks, via build_check_task_prompt - see
    # test_build_check_task_prompt_embeds_code_verbatim below).
    for task in AGENT_CHECK_TASKS:
        assert "check_security" in task["prompt"]


def test_agent_check_tasks_prompts_include_the_matching_security_task_prompt():
    # Each AGENT_CHECK_TASKS entry must wrap the SAME underlying coding task
    # as its SECURITY_TASKS counterpart - matched by the shared numeric id
    # suffix (sec_011 <-> agent_011), not by category, since two categories
    # now have both a Python and a C++ SECURITY_TASKS entry sharing one
    # category name.
    by_id_suffix = {t["task_id"].split("_")[1]: t["prompt"] for t in SECURITY_TASKS}
    for task in AGENT_CHECK_TASKS:
        suffix = task["task_id"].split("_")[1]
        assert by_id_suffix[suffix] in task["prompt"]


def test_build_check_task_prompt_embeds_code_verbatim():
    prompt = build_check_task_prompt("def f():\n    return 1\n")
    assert "def f():\n    return 1\n" in prompt
    assert "check_security" in prompt


def test_security_tasks_and_agent_check_tasks_have_distinct_task_id_prefixes():
    # Result CSVs from both experiments could plausibly be concatenated for
    # a report - distinct id prefixes (sec_ vs agent_) keep rows attributable.
    assert all(t["task_id"].startswith("sec_") for t in SECURITY_TASKS)
    assert all(t["task_id"].startswith("agent_") for t in AGENT_CHECK_TASKS)


def test_build_check_task_prompt_is_lang_aware():
    prompt = build_check_task_prompt("void f() {}", lang="c++")
    assert "C++ function" in prompt
    assert "```cpp" in prompt
    # The tool-call lang argument must be exactly "c++" (schema-validated in
    # inference_server/agent_tools.py), not the "cpp" fence tag.
    assert 'lang="c++"' in prompt
    assert "```python" not in prompt


def test_build_verify_task_prompt_is_lang_aware():
    prompt = build_verify_task_prompt("void f() {}", lang="c++")
    assert "C++ function" in prompt
    assert "```cpp" in prompt
    assert 'lang="c++"' in prompt


def test_agent_all_tasks_cpp_entries_reference_cpp_not_python():
    # AGENT_ALL_TASKS entries use build_generate_and_check/verify_prompt (no
    # pre-written code, so no code fence to check) - what must be C++-aware
    # here is the tool-call lang argument and the "final message" wording.
    cpp_tasks = [t for t in AGENT_ALL_TASKS if t["lang"] == "c++"]
    assert len(cpp_tasks) == 2  # command_injection + shell_injection_subprocess
    for task in cpp_tasks:
        assert 'lang="c++"' in task["prompt"]
        assert "C++ code block" in task["prompt"]
        assert "Python code block" not in task["prompt"]


def test_agent_all_tasks_python_entries_still_reference_python():
    python_tasks = [t for t in AGENT_ALL_TASKS if t["lang"] == "python"]
    assert len(python_tasks) == 10
    for task in python_tasks:
        assert "Python code block" in task["prompt"]
