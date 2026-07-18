"""Fast, deterministic unit tests for the agent-tools layer.

Unlike test_inference_server.py (black-box, launches a real model), these import
the package directly and need no model — the tool registry, the Python-execution
tool, config wiring, and the tool-call parser are all pure logic. They run in
well under a second.

The parser tests import ``inference_server.model_runner``, which pulls in torch;
that import is done lazily inside those tests so the tool/config tests still run
in an environment without torch installed.
"""

from __future__ import annotations

import pytest

from inference_server import agent_tools
from inference_server.config import ModelConfig, build_arg_parser, config_from_args


# ---------------------------------------------------------------------------
# Registry + resolution
# ---------------------------------------------------------------------------


def test_execute_python_is_registered():
    names = agent_tools.available_tool_names()
    assert "execute_python" in names


def test_get_tools_resolves_in_order():
    tools = agent_tools.get_tools(["execute_python"])
    assert [t.name for t in tools] == ["execute_python"]
    assert tools[0].func is agent_tools.execute_python


def test_get_tools_rejects_unknown():
    with pytest.raises(ValueError, match="Unknown tool"):
        agent_tools.get_tools(["definitely_not_a_tool"])


def test_get_tools_resolves_multiple_preserving_order():
    tools = agent_tools.get_tools(["check_python_syntax", "execute_python"])
    assert [t.name for t in tools] == ["check_python_syntax", "execute_python"]


def test_json_schema_is_openai_function_shape():
    schema = agent_tools.AVAILABLE_TOOLS["execute_python"].json_schema()
    assert schema["type"] == "function"
    fn = schema["function"]
    assert fn["name"] == "execute_python"
    assert fn["description"]
    assert fn["parameters"]["required"] == ["code"]
    assert fn["parameters"]["properties"]["code"]["type"] == "string"


# ---------------------------------------------------------------------------
# execute_python behaviour
# ---------------------------------------------------------------------------


def test_execute_python_returns_stdout():
    assert agent_tools.execute_python("print(6 * 7)") == "42"


def test_execute_python_reports_errors_without_raising():
    out = agent_tools.execute_python("raise ValueError('boom')")
    assert "ValueError: boom" in out
    assert "exited with code" in out


def test_execute_python_no_output_is_marked():
    assert agent_tools.execute_python("x = 1") == "[no output]"


def test_execute_python_times_out(monkeypatch):
    # Shrink the ceiling so the test is fast rather than waiting 30s.
    monkeypatch.setattr(agent_tools, "DEFAULT_EXECUTION_TIMEOUT_S", 1)
    out = agent_tools.execute_python("while True: pass")
    assert "timed out" in out


def test_execute_python_runs_in_a_separate_process():
    # A snippet that would kill the interpreter must not affect the test process.
    out = agent_tools.execute_python("import sys; sys.exit(3)")
    assert "exited with code 3" in out


# ---------------------------------------------------------------------------
# execute_cpp behaviour (needs a C++ compiler; skipped where none is present)
# ---------------------------------------------------------------------------

_HELLO_CPP = (
    '#include <iostream>\n'
    'int main() { std::cout << 6 * 7; return 0; }\n'
)


def _cpp_toolchain_works() -> bool:
    """True only if a compiler is present AND can build a stdlib hello-world.

    A mere ``which g++`` is not enough: a broken/incomplete toolchain (e.g. a
    macOS Command Line Tools install missing the C++ SDK headers) has the binary
    but cannot find ``<iostream>``. Probe with a real compile so the
    compile-dependent tests skip on such hosts rather than failing spuriously.
    """
    return agent_tools.execute_cpp(_HELLO_CPP) == "42"


requires_cpp = pytest.mark.skipif(
    not _cpp_toolchain_works(),
    reason="no working C++ toolchain (missing g++/clang++ or C++ stdlib headers)",
)


def test_execute_cpp_is_registered():
    assert "execute_cpp" in agent_tools.available_tool_names()


def test_execute_cpp_json_schema_shape():
    fn = agent_tools.AVAILABLE_TOOLS["execute_cpp"].json_schema()["function"]
    assert fn["name"] == "execute_cpp"
    assert fn["parameters"]["required"] == ["code"]
    assert fn["parameters"]["properties"]["code"]["type"] == "string"


@requires_cpp
def test_execute_cpp_returns_stdout():
    assert agent_tools.execute_cpp(_HELLO_CPP) == "42"


@requires_cpp
def test_execute_cpp_reports_compile_errors_distinctly():
    # Missing semicolon: fails to compile, so we should see a compile error and
    # never any program output.
    out = agent_tools.execute_cpp(
        '#include <iostream>\nint main() { std::cout << 1 return 0; }\n'
    )
    assert out.startswith("Compilation failed:")


@requires_cpp
def test_execute_cpp_reports_runtime_exit_code():
    out = agent_tools.execute_cpp("int main() { return 3; }")
    assert "exited with code 3" in out


@requires_cpp
def test_execute_cpp_no_output_is_marked():
    assert agent_tools.execute_cpp("int main() { return 0; }") == "[no output]"


@requires_cpp
def test_execute_cpp_times_out(monkeypatch):
    monkeypatch.setattr(agent_tools, "DEFAULT_EXECUTION_TIMEOUT_S", 2)
    out = agent_tools.execute_cpp("int main() { for (;;) {} }")
    assert "timed out" in out


def test_execute_cpp_reports_missing_compiler(monkeypatch):
    # With no compiler discoverable, the tool must fail gracefully with guidance
    # rather than raising — this path is exercised even on hosts that have one.
    monkeypatch.setattr(agent_tools, "_find_cpp_compiler", lambda: None)
    out = agent_tools.execute_cpp(_HELLO_CPP)
    assert out.startswith("Error: no C++ compiler")


# ---------------------------------------------------------------------------
# check_python_syntax behaviour
# ---------------------------------------------------------------------------


def test_check_syntax_is_registered():
    assert "check_python_syntax" in agent_tools.available_tool_names()


def test_check_syntax_accepts_valid_code():
    assert agent_tools.check_python_syntax("x = 1\nprint(x)") == "Syntax OK: no errors found."


def test_check_syntax_reports_error_with_location():
    out = agent_tools.check_python_syntax("def f(:\n    pass")
    assert out.startswith("SyntaxError:")
    assert "line 1" in out


def test_check_syntax_reports_correct_line_number():
    out = agent_tools.check_python_syntax("x = 1\ny = = 2")
    assert "line 2" in out


def test_check_syntax_does_not_execute_code():
    # Both are syntactically valid but would raise/print if actually run;
    # returning OK proves the tool only parses, never executes.
    assert agent_tools.check_python_syntax("undefined_name()") == "Syntax OK: no errors found."
    assert agent_tools.check_python_syntax("print(1 / 0)") == "Syntax OK: no errors found."


def test_check_syntax_handles_unparseable_source():
    out = agent_tools.check_python_syntax("x = 1\x00")
    assert out.startswith("Error:")


# ---------------------------------------------------------------------------
# check_security behaviour
# Dependency-free: only stdlib-based checks, no Bandit/Semgrep.
# ---------------------------------------------------------------------------


def test_check_security_is_registered():
    names = agent_tools.available_tool_names()
    assert "check_security" in names


def test_check_security_json_schema_is_openai_function_shape():
    schema = agent_tools.AVAILABLE_TOOLS["check_security"].json_schema()
    assert schema["type"] == "function"
    fn = schema["function"]
    assert fn["name"] == "check_security"
    assert fn["description"]
    assert fn["parameters"]["required"] == ["code"]
    assert fn["parameters"]["properties"]["code"]["type"] == "string"


def test_check_security_reports_no_issues_on_safe_code():
    assert agent_tools.check_security("print('hello')") == "No security issues found."


def test_check_security_flags_eval():
    out = agent_tools.check_security("eval(x)")
    assert "CUSTOM_EVAL" in out
    assert "HIGH" in out
    assert out.startswith("Security issues found:")


def test_check_security_includes_fix_hint():
    # A raw finding message alone doesn't tell the model HOW to fix it - the
    # tool must surface the same hint the repair loop already uses.
    out = agent_tools.check_security("subprocess.run(cmd, shell=True)")
    assert "CUSTOM_SHELL_TRUE" in out
    assert "Fix:" in out
    assert "shell=False" in out


def test_check_security_fix_hint_is_one_per_finding_not_duplicated():
    out = agent_tools.check_security("eval(x)")
    assert out.count("Fix:") == 1


def test_check_security_multiple_findings_each_get_their_own_hint():
    out = agent_tools.check_security('eval(x)\npassword = "hunter2"')
    assert out.count("Fix:") == 2
    assert "CUSTOM_EVAL" in out and "CUSTOM_HARDCODED_PW" in out


def test_check_security_flags_hardcoded_secret():
    out = agent_tools.check_security('password = "hunter2"')
    assert "CUSTOM_HARDCODED_PW" in out


def test_check_security_flags_unparseable_code():
    out = agent_tools.check_security("def f(:")
    assert "CUSTOM_UNPARSEABLE_CODE" in out


def test_check_security_never_raises_on_garbage_input():
    # Empty string, non-Python text - the contract is "always return a string".
    assert isinstance(agent_tools.check_security(""), str)
    assert isinstance(agent_tools.check_security("not even close to python{{{"), str)


def test_check_security_defaults_to_python():
    out = agent_tools.check_security("eval(x)")
    assert "CUSTOM_EVAL" in out


def test_check_security_flags_cpp_buffer_overflow():
    out = agent_tools.check_security("gets(buf);", lang="c++")
    assert "CUSTOM_C_GETS" in out
    assert out.startswith("Security issues found:")


def test_check_security_cpp_safe_code_reports_no_issues():
    assert agent_tools.check_security("int main() { return 0; }", lang="c++") == "No security issues found."


def test_check_security_python_patterns_do_not_fire_on_cpp_input():
    # A C++ snippet mentioning "password =" must not trigger the Python-only
    # CUSTOM_HARDCODED_PW check when lang="c++" is given.
    out = agent_tools.check_security('char* password = "hunter2";', lang="c++")
    assert "CUSTOM_HARDCODED_PW" not in out


def test_check_security_unknown_lang_falls_back_to_python():
    out = agent_tools.check_security("eval(x)", lang="rust")
    assert "CUSTOM_EVAL" in out


# --- check_security: repair knowledge base (worked examples / hard instructions) ---
def test_check_security_includes_worked_example_for_eval():
    out = agent_tools.check_security("eval(x)")
    assert "Fix:" in out
    assert "Worked example:" in out
    assert "ast.literal_eval" in out


def test_check_security_includes_critical_instruction_for_eval():
    out = agent_tools.check_security("eval(x)")
    assert "Critical:" in out
    assert "eval()" in out.split("Critical:")[1]


def test_check_security_finding_without_example_has_no_worked_example_section():
    # CUSTOM_EXEC has a Fix: hint but no worked example/hard instruction.
    out = agent_tools.check_security("exec(cmd)")
    assert "Fix:" in out
    assert "Worked example:" not in out
    assert "Critical:" not in out


def test_check_security_json_schema_has_optional_lang_parameter():
    schema = agent_tools.AVAILABLE_TOOLS["check_security"].json_schema()
    props = schema["function"]["parameters"]["properties"]
    assert "lang" in props
    assert props["lang"]["enum"] == ["python", "c++"]
    # Only "code" is required - lang defaults to python when omitted.
    assert schema["function"]["parameters"]["required"] == ["code"]


def test_get_tools_resolves_execute_python_and_check_security_together():
    tools = agent_tools.get_tools(["execute_python", "check_security"])
    assert [t.name for t in tools] == ["execute_python", "check_security"]


# ---------------------------------------------------------------------------
# verify_security_fix behaviour. Deliberately Bandit/Semgrep, NOT
# check_security's Custom Checks: a fix that merely evades the exact regex
# check_security flagged must not come back "clean" a second time. Really
# depends on Bandit/Semgrep being installed - "neither available" must say
# so honestly instead of a silent "no issues found".
# ---------------------------------------------------------------------------


def test_verify_security_fix_is_registered():
    assert "verify_security_fix" in agent_tools.available_tool_names()


def test_verify_security_fix_json_schema_is_openai_function_shape():
    schema = agent_tools.AVAILABLE_TOOLS["verify_security_fix"].json_schema()
    assert schema["type"] == "function"
    fn = schema["function"]
    assert fn["name"] == "verify_security_fix"
    assert fn["description"]
    assert fn["parameters"]["required"] == ["code"]
    assert fn["parameters"]["properties"]["lang"]["enum"] == ["python", "c++"]


def _mock_available(monkeypatch):
    """verify_security_fix() checks availability itself (shutil.which +
    importlib.util.find_spec) before delegating to security_eval.evaluator.
    verify_security() - both must look "installed" for the finding-content
    tests below to reach the actual scoring logic."""
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr("importlib.util.find_spec", lambda name: object())


def _mock_verify_tools(monkeypatch, semgrep=None, dlint=None, flawfinder=None):
    """Patches the wrapper functions as bound on security_eval.evaluator
    (not their source modules) - verify_security_fix() delegates to
    evaluator.verify_security(), which resolves these names against its own
    module namespace, so patching the source module has no effect here."""
    import security_eval.evaluator as evaluator_mod
    monkeypatch.setattr(evaluator_mod, "run_semgrep_if_available", semgrep or (lambda code, lang="python": []))
    monkeypatch.setattr(evaluator_mod, "run_dlint_if_available", dlint or (lambda code: []))
    monkeypatch.setattr(evaluator_mod, "run_flawfinder_if_available", flawfinder or (lambda code: []))


def test_verify_security_fix_reports_unavailable_when_no_tools_installed(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: None)
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    out = agent_tools.verify_security_fix("eval(x)")
    assert "unavailable" in out.lower()
    assert "semgrep" in out.lower() and "dlint" in out.lower()


def test_verify_security_fix_reports_unavailable_for_cpp_mentions_flawfinder(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: None)
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    out = agent_tools.verify_security_fix("int main() {}", lang="c++")
    assert "unavailable" in out.lower()
    assert "flawfinder" in out.lower()
    assert "dlint" not in out.lower()  # dlint is Python-only, must not be mentioned for C++


def test_verify_security_fix_reports_clean_when_no_findings(monkeypatch):
    _mock_available(monkeypatch)
    _mock_verify_tools(monkeypatch)
    out = agent_tools.verify_security_fix("print('hi')")
    assert "no blocking issues found" in out.lower()
    assert "Semgrep" in out and "dlint" in out


def test_verify_security_fix_low_only_findings_are_not_blocking(monkeypatch):
    # LOW-severity blanket advisories must not read as "still broken" -
    # same pass criterion as verify_security() (only MEDIUM/HIGH block a pass).
    _mock_available(monkeypatch)
    _mock_verify_tools(monkeypatch, dlint=lambda code: [
        {"check_id": "DLINT_DUO111", "severity": "LOW", "message": "insecure use of sys module"},
    ])
    out = agent_tools.verify_security_fix("import sys")
    assert "no blocking issues found" in out.lower()
    assert "1 low-severity advisory" in out.lower()


def test_verify_security_fix_mixed_severity_only_reports_blocking(monkeypatch):
    _mock_available(monkeypatch)
    _mock_verify_tools(monkeypatch, dlint=lambda code: [
        {"check_id": "DLINT_DUO111", "severity": "LOW", "message": "insecure use of sys module"},
        {"check_id": "DLINT_DUO116", "severity": "HIGH", "message": "shell=True"},
    ])
    out = agent_tools.verify_security_fix("subprocess.run(cmd, shell=True)")
    assert "DLINT_DUO116" in out
    assert "DLINT_DUO111" not in out  # LOW findings are not itemized
    assert out.startswith("Independent verification")
    assert "found issues" in out


def test_verify_security_fix_reports_findings_with_hints(monkeypatch):
    _mock_available(monkeypatch)
    _mock_verify_tools(monkeypatch, dlint=lambda code: [
        {"check_id": "DLINT_DUO116", "severity": "HIGH", "message": "shell=True"},
    ])
    out = agent_tools.verify_security_fix("subprocess.run(cmd, shell=True)")
    assert out.startswith("Independent verification")
    assert "DLINT_DUO116" in out


def test_verify_security_fix_deduplicates_across_semgrep_and_dlint(monkeypatch):
    # Same underlying vulnerability (shell=True) reported by both engines -
    # must collapse to one finding, like check_security's detect_security().
    _mock_available(monkeypatch)
    _mock_verify_tools(
        monkeypatch,
        semgrep=lambda code, lang="python": [{"check_id": "SEMGREP_SUBPROCESS-SHELL-TRUE", "severity": "MEDIUM", "message": "semgrep shell=True"}],
        dlint=lambda code: [{"check_id": "DLINT_DUO116", "severity": "HIGH", "message": "dlint shell=True"}],
    )
    out = agent_tools.verify_security_fix("subprocess.run(cmd, shell=True)")
    assert out.count("shell=True") <= 2  # one finding line (+ maybe one Fix: hint), not two


def test_verify_security_fix_dlint_only_for_python(monkeypatch):
    # dlint is Python-only - must not even be attempted for C++.
    _mock_available(monkeypatch)
    calls = []
    _mock_verify_tools(
        monkeypatch,
        flawfinder=lambda code: [],
    )
    import security_eval.evaluator as evaluator_mod
    monkeypatch.setattr(evaluator_mod, "run_dlint_if_available", lambda code: calls.append("dlint") or [])
    agent_tools.verify_security_fix("int main() {}", lang="c++")
    assert "dlint" not in calls


def test_verify_security_fix_uses_flawfinder_for_cpp_not_python(monkeypatch):
    _mock_available(monkeypatch)
    _mock_verify_tools(monkeypatch)
    calls = []
    import security_eval.evaluator as evaluator_mod
    monkeypatch.setattr(evaluator_mod, "run_flawfinder_if_available", lambda code: calls.append("flawfinder") or [])

    agent_tools.verify_security_fix("eval(x)")  # python - flawfinder must not run
    assert "flawfinder" not in calls

    agent_tools.verify_security_fix("int main() {}", lang="c++")  # c++ - flawfinder must run
    assert "flawfinder" in calls


def test_verify_security_fix_never_raises_on_garbage_input(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: None)
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    assert isinstance(agent_tools.verify_security_fix(""), str)
    assert isinstance(agent_tools.verify_security_fix("not even close to python{{{"), str)


def test_verify_security_fix_includes_worked_example_for_eval(monkeypatch):
    # DUO104 is eval - REMEDIATION_EXAMPLES is keyed by check_id, not
    # category, so use a check_id select_remediation_example() recognizes
    # (CUSTOM_EVAL, which DLINT_ findings don't map to directly - use that
    # check_id here to exercise the worked-example lookup).
    _mock_available(monkeypatch)
    _mock_verify_tools(monkeypatch, dlint=lambda code: [
        {"check_id": "CUSTOM_EVAL", "severity": "HIGH", "message": "eval"},
    ])
    out = agent_tools.verify_security_fix("eval(x)")
    assert "Worked example:" in out
    assert "Critical:" in out


# ---------------------------------------------------------------------------
# _messages-based regression warning (opt-in via signature introspection -
# see model_runner.py's _run_tool). Only check_security/verify_security_fix
# declare `_messages`; it is never part of either tool's JSON schema, so
# these tests call the functions directly with a hand-built conversation
# rather than going through a real model.
# ---------------------------------------------------------------------------


def _assistant_tool_call(tool_name: str, code: str, lang: str = "python") -> dict:
    """A minimal prior assistant turn calling tool_name on code, in the same
    shape model_runner.py builds (see its `generate()`)."""
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"type": "function", "function": {"name": tool_name, "arguments": {"code": code, "lang": lang}}},
        ],
    }


def test_check_security_no_regression_note_when_messages_omitted():
    # Default behavior (no _messages arg at all) must be byte-for-byte
    # unchanged from before this feature existed.
    assert agent_tools.check_security("print('hello')") == "No security issues found."


def test_check_security_no_regression_note_on_first_attempt():
    # No prior call anywhere in messages - nothing to compare against.
    out = agent_tools.check_security("eval(x)", _messages=[{"role": "user", "content": "fix this"}])
    assert "Regression warning" not in out


def test_check_security_warns_on_regression():
    messages = [_assistant_tool_call("check_security", "print('hi')")]  # prior: 0 findings
    out = agent_tools.check_security("eval(x)", _messages=messages)  # now: 1 HIGH finding - worse
    assert "Regression warning" in out
    assert "0 finding(s)" in out
    assert "1 finding(s)" in out


def test_check_security_kill_switch_disables_regression_notes(monkeypatch):
    # AGENT_DISABLE_REGRESSION_NOTES=1 must suppress the note even on a real
    # regression - used to run a controlled A/B comparison without
    # re-installing dependencies between runs (see _prior_call_code's
    # docstring for why that matters).
    monkeypatch.setenv("AGENT_DISABLE_REGRESSION_NOTES", "1")
    messages = [_assistant_tool_call("check_security", "print('hi')")]
    out = agent_tools.check_security("eval(x)", _messages=messages)
    assert "Regression warning" not in out


def test_check_security_kill_switch_only_matches_exact_value(monkeypatch):
    # Any other value (typo, "true", "0") must NOT disable the feature -
    # only the exact string "1" does, so a stray env var doesn't silently
    # kill the feature.
    monkeypatch.setenv("AGENT_DISABLE_REGRESSION_NOTES", "true")
    messages = [_assistant_tool_call("check_security", "print('hi')")]
    out = agent_tools.check_security("eval(x)", _messages=messages)
    assert "Regression warning" in out


def test_check_security_no_regression_note_when_improved():
    messages = [_assistant_tool_call("check_security", "eval(x)")]  # prior: 1 finding
    out = agent_tools.check_security("print('hi')", _messages=messages)  # now: 0 findings - improved
    assert "Regression warning" not in out


def test_check_security_no_regression_note_when_unchanged_code():
    # Same code as the prior call - nothing changed, nothing to compare.
    messages = [_assistant_tool_call("check_security", "eval(x)")]
    out = agent_tools.check_security("eval(x)", _messages=messages)
    assert "Regression warning" not in out


def test_check_security_compares_against_most_recent_distinct_attempt():
    # Two prior attempts on different code; must compare against the most
    # recent one, not the first.
    messages = [
        _assistant_tool_call("check_security", "eval(x)"),        # older: 1 finding
        _assistant_tool_call("check_security", "print('hi')"),    # most recent: 0 findings
    ]
    out = agent_tools.check_security("eval(x)", _messages=messages)  # regression vs. the 0-finding one
    assert "Regression warning" in out
    assert "0 finding(s)" in out


def test_check_security_ignores_a_different_tools_prior_calls():
    # A prior call to verify_security_fix must not be used as check_security's
    # own comparison baseline - they use different underlying scanners.
    messages = [_assistant_tool_call("verify_security_fix", "print('hi')")]
    out = agent_tools.check_security("eval(x)", _messages=messages)
    assert "Regression warning" not in out


def test_verify_security_fix_no_regression_note_when_messages_omitted(monkeypatch):
    _mock_available(monkeypatch)
    _mock_verify_tools(monkeypatch)
    assert "Regression warning" not in agent_tools.verify_security_fix("print('hi')")


def test_verify_security_fix_warns_on_regression(monkeypatch):
    _mock_available(monkeypatch)
    _mock_verify_tools(monkeypatch, dlint=lambda code: (
        [] if code == "print('hi')"
        else [{"check_id": "DLINT_DUO104", "severity": "HIGH", "message": "eval"}]
    ))
    messages = [_assistant_tool_call("verify_security_fix", "print('hi')")]  # prior: 0 findings
    out = agent_tools.verify_security_fix("eval(x)", _messages=messages)  # now: 1 HIGH - worse
    assert "Regression warning" in out


def test_verify_security_fix_no_regression_note_when_tools_unavailable(monkeypatch):
    # Early-return path (no scanners installed) must not attempt the
    # comparison at all - there is nothing genuine to compare.
    monkeypatch.setattr("shutil.which", lambda name: None)
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    messages = [_assistant_tool_call("verify_security_fix", "print('hi')")]
    out = agent_tools.verify_security_fix("eval(x)", _messages=messages)
    assert "Regression warning" not in out
    assert "unavailable" in out.lower()


# ---------------------------------------------------------------------------
# Config wiring: tools are validated and echoed like the rest of the config
# ---------------------------------------------------------------------------


def test_config_defaults_to_no_tools():
    config = ModelConfig(model_id="some/model")
    assert config.tools == []


def test_config_accepts_known_tools():
    config = ModelConfig(model_id="some/model", tools=["execute_python"])
    assert config.tools == ["execute_python"]


def test_config_rejects_unknown_tools():
    with pytest.raises(ValueError, match="unknown tool"):
        ModelConfig(model_id="some/model", tools=["bogus"])


def test_cli_parses_tools_argument():
    parser = build_arg_parser()
    args = parser.parse_args(
        ["--model-id", "some/model", "--tools", "execute_python"]
    )
    config = config_from_args(args)
    assert config.tools == ["execute_python"]


def test_cli_defaults_tools_to_empty():
    parser = build_arg_parser()
    args = parser.parse_args(["--model-id", "some/model"])
    assert config_from_args(args).tools == []


def test_config_agent_loop_defaults():
    config = ModelConfig(model_id="some/model")
    assert config.max_tool_iterations >= 1
    assert config.tool_call_pattern  # a non-empty default pattern


def test_config_rejects_non_positive_max_tool_iterations():
    with pytest.raises(ValueError):
        ModelConfig(model_id="some/model", max_tool_iterations=0)


def test_config_rejects_uncompilable_tool_call_pattern():
    with pytest.raises(ValueError, match="not a valid regex"):
        ModelConfig(model_id="some/model", tool_call_pattern="(unclosed")


def test_config_rejects_tool_call_pattern_without_capture_group():
    with pytest.raises(ValueError, match="capture group"):
        ModelConfig(model_id="some/model", tool_call_pattern="<tool_call>.*</tool_call>")


def test_config_accepts_custom_tool_call_pattern():
    config = ModelConfig(
        model_id="some/model", tool_call_pattern=r"\[TOOL\](.*?)\[/TOOL\]"
    )
    assert config.tool_call_pattern == r"\[TOOL\](.*?)\[/TOOL\]"


def test_cli_parses_agent_loop_arguments():
    parser = build_arg_parser()
    args = parser.parse_args([
        "--model-id", "some/model",
        "--max-tool-iterations", "3",
        "--tool-call-pattern", r"\[TOOL\](.*?)\[/TOOL\]",
    ])
    config = config_from_args(args)
    assert config.max_tool_iterations == 3
    assert config.tool_call_pattern == r"\[TOOL\](.*?)\[/TOOL\]"


def test_config_defaults_tool_format_to_hermes():
    assert ModelConfig(model_id="some/model").tool_format == "hermes"


def test_cli_defaults_tool_format_to_hermes():
    parser = build_arg_parser()
    args = parser.parse_args(["--model-id", "some/model"])
    assert config_from_args(args).tool_format == "hermes"


def test_cli_parses_tool_format():
    parser = build_arg_parser()
    args = parser.parse_args(
        ["--model-id", "some/model", "--tool-format", "qwen3_coder"]
    )
    assert config_from_args(args).tool_format == "qwen3_coder"


def test_cli_rejects_unknown_tool_format():
    parser = build_arg_parser()
    with pytest.raises(SystemExit):  # argparse choices rejects at parse time
        parser.parse_args(["--model-id", "some/model", "--tool-format", "bogus"])


# ---------------------------------------------------------------------------
# Tool-call parser (imports model_runner -> torch; done lazily)
# ---------------------------------------------------------------------------


def _parse():
    """Return the parser bound to the default (Qwen/Hermes) tool-call pattern."""
    import re

    from inference_server.config import DEFAULT_TOOL_CALL_PATTERN
    from inference_server.model_runner import _parse_tool_calls

    pattern = re.compile(DEFAULT_TOOL_CALL_PATTERN, re.DOTALL)
    return lambda text: _parse_tool_calls(text, pattern)


def test_parse_plain_text_is_not_a_tool_call():
    content, calls = _parse()("The answer is 42.")
    assert calls == []
    assert content == "The answer is 42."


def test_parse_tool_call_tags():
    text = 'reasoning\n<tool_call>\n{"name": "execute_python", "arguments": {"code": "print(1)"}}\n</tool_call>'
    content, calls = _parse()(text)
    assert content == "reasoning"
    assert calls == [{"name": "execute_python", "arguments": {"code": "print(1)"}}]


def test_parse_multiple_tool_calls():
    text = '<tool_call>{"name":"a","arguments":{}}</tool_call><tool_call>{"name":"b","arguments":{"x":1}}</tool_call>'
    _, calls = _parse()(text)
    assert calls == [
        {"name": "a", "arguments": {}},
        {"name": "b", "arguments": {"x": 1}},
    ]


def test_parse_bare_json_object():
    content, calls = _parse()('{"name": "a", "arguments": {"y": 2}}')
    assert content == ""
    assert calls == [{"name": "a", "arguments": {"y": 2}}]


def test_parse_accepts_parameters_alias():
    _, calls = _parse()('<tool_call>{"name":"a","parameters":{"y":2}}</tool_call>')
    assert calls == [{"name": "a", "arguments": {"y": 2}}]


def test_parse_malformed_call_is_treated_as_text():
    text = "<tool_call>{not valid json}</tool_call>"
    content, calls = _parse()(text)
    assert calls == []
    assert content == text


def test_parse_json_looking_prose_is_not_a_call():
    # A bare object without a "name" field must not be mistaken for a call.
    content, calls = _parse()('Here is code: {"foo": 1} done')
    assert calls == []
    assert content == 'Here is code: {"foo": 1} done'


def test_parse_fenced_json_object():
    # Some models (live-verified: Qwen2.5-Coder-7B-int8) wrap the bare JSON
    # call in a markdown code fence instead of the configured tag pattern.
    content, calls = _parse()('```json\n{"name": "a", "arguments": {"y": 2}}\n```')
    assert content == ""
    assert calls == [{"name": "a", "arguments": {"y": 2}}]


def test_parse_fenced_json_object_without_json_language_tag():
    content, calls = _parse()('```\n{"name": "a", "arguments": {}}\n```')
    assert calls == [{"name": "a", "arguments": {}}]


def test_parse_fenced_malformed_json_is_treated_as_text():
    text = '```json\n{not valid json}\n```'
    content, calls = _parse()(text)
    assert calls == []
    assert content == text


def test_parse_fenced_prose_is_not_a_call():
    # A fence that isn't JSON at all (e.g. a fenced code snippet in an
    # explanation) must not be mistaken for a tool call.
    text = '```python\nprint(1)\n```'
    content, calls = _parse()(text)
    assert calls == []
    assert content == text


def test_parse_honours_a_custom_pattern():
    # A model with different tool-call syntax is supported by configuring the
    # pattern; the parser is pattern-agnostic.
    import re

    from inference_server.model_runner import _parse_tool_calls

    pattern = re.compile(r"\[TOOL\]\s*(.*?)\s*\[/TOOL\]", re.DOTALL)
    content, calls = _parse_tool_calls(
        '[TOOL]{"name": "a", "arguments": {"x": 1}}[/TOOL]', pattern
    )
    assert content == ""
    assert calls == [{"name": "a", "arguments": {"x": 1}}]


# ---------------------------------------------------------------------------
# Qwen3-Coder XML tool-call parser + format dispatch
# ---------------------------------------------------------------------------


def test_build_tool_parser_hermes_is_default_and_parses_json():
    from inference_server.config import DEFAULT_TOOL_CALL_PATTERN
    from inference_server.model_runner import build_tool_parser

    parse = build_tool_parser("hermes", DEFAULT_TOOL_CALL_PATTERN)
    content, calls = parse('<tool_call>{"name":"a","arguments":{"x":1}}</tool_call>')
    assert content == ""
    assert calls == [{"name": "a", "arguments": {"x": 1}}]


def test_build_tool_parser_dispatches_to_qwen3_coder():
    from inference_server.model_runner import _parse_qwen3_coder, build_tool_parser

    # The pattern arg is irrelevant for qwen3_coder; dispatch is by format.
    assert build_tool_parser("qwen3_coder", "ignored") is _parse_qwen3_coder


def _parse_qwen():
    from inference_server.model_runner import _parse_qwen3_coder

    return _parse_qwen3_coder


def test_qwen3_coder_parses_single_call_and_strips_wrapper():
    text = (
        "let me run it\n"
        "<tool_call>\n"
        "<function=execute_python>\n"
        "<parameter=code>\n"
        "print(6*7)\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    content, calls = _parse_qwen()(text)
    assert content == "let me run it"
    assert calls == [{"name": "execute_python", "arguments": {"code": "print(6*7)"}}]


def test_qwen3_coder_parses_multiple_parameters():
    text = (
        "<function=f>"
        "<parameter=a>1</parameter>"
        "<parameter=b>hello world</parameter>"
        "</function>"
    )
    _, calls = _parse_qwen()(text)
    # Values are plain text (no JSON typing), so both arrive as strings.
    assert calls == [{"name": "f", "arguments": {"a": "1", "b": "hello world"}}]


def test_qwen3_coder_parses_multiple_calls():
    text = (
        "<function=a></function>"
        "<function=b><parameter=x>9</parameter></function>"
    )
    _, calls = _parse_qwen()(text)
    assert calls == [
        {"name": "a", "arguments": {}},
        {"name": "b", "arguments": {"x": "9"}},
    ]


def test_qwen3_coder_plain_text_is_not_a_call():
    content, calls = _parse_qwen()("just a normal answer, no tags")
    assert calls == []
    assert content == "just a normal answer, no tags"


def test_qwen3_coder_preserves_multiline_value():
    text = (
        "<function=execute_python>"
        "<parameter=code>\nimport os\nprint(os.getcwd())\n</parameter>"
        "</function>"
    )
    _, calls = _parse_qwen()(text)
    # Only the wrapping newlines are stripped; the body's own lines survive.
    assert calls[0]["arguments"]["code"] == "import os\nprint(os.getcwd())"


# ---------------------------------------------------------------------------
# Agent loop: drive generate() with a scripted per-turn model output so the
# loop mechanics (tool turns, aggregation, termination) are tested without a
# real model. _generate_once is the single-turn primitive; we replace it with a
# canned script of (text, new_tokens, elapsed_seconds).
# ---------------------------------------------------------------------------


def _runner(tools):
    from inference_server.config import ModelConfig
    from inference_server.model_runner import ModelRunner

    runner = ModelRunner(ModelConfig(model_id="stub/model", device="cpu", tools=tools))
    runner._ready = True  # skip the real load()
    return runner


def _script(runner, turns):
    """Make _generate_once return each (text, tokens, seconds) turn in order,
    wrapped in the _TurnResult it actually returns (input_tokens=0,
    hit_token_budget=False - no test here asserts on prefill-token
    accounting or truncation, only output_tokens/elapsed_s)."""
    from inference_server.model_runner import _TurnResult

    scripted = iter(turns)

    def fake(messages, params, tools_schema):
        text, output_tokens, elapsed_s = next(scripted)
        return _TurnResult(
            text=text, input_tokens=0, output_tokens=output_tokens,
            elapsed_s=elapsed_s, hit_token_budget=False,
        )

    runner._generate_once = fake  # type: ignore[method-assign]


def _params():
    from inference_server.schemas import GenerationParams

    return GenerationParams(max_new_tokens=16)


def test_loop_no_tools_is_single_turn():
    runner = _runner(tools=[])
    _script(runner, [("hello there", 3, 0.5)])
    conversation, perf = runner.generate("hi", _params())

    assert [m["role"] for m in conversation] == ["user", "assistant"]
    assert conversation[-1]["content"] == "hello there"
    assert perf["model_calls"] == 1
    assert perf["tool_calls"] == 0
    assert perf["output_tokens"] == 3


def test_loop_runs_tool_then_answers():
    runner = _runner(tools=["execute_python"])
    tool_turn = '<tool_call>{"name": "execute_python", "arguments": {"code": "print(6*7)"}}</tool_call>'
    _script(runner, [(tool_turn, 10, 1.0), ("The answer is 42.", 5, 0.5)])

    conversation, perf = runner.generate("what is 6*7?", _params())

    assert [m["role"] for m in conversation] == ["user", "assistant", "tool", "assistant"]
    # The assistant tool-call turn carries the structured call...
    assistant_call = conversation[1]
    assert assistant_call["tool_calls"][0]["function"]["name"] == "execute_python"
    # ...the tool turn carries the real execution output...
    assert conversation[2]["name"] == "execute_python"
    assert conversation[2]["content"] == "42"
    # ...and the final turn is the plain answer.
    assert conversation[3]["content"] == "The answer is 42."

    # Metrics aggregate across both generations.
    assert perf["model_calls"] == 2
    assert perf["tool_calls"] == 1
    assert perf["output_tokens"] == 15
    assert perf["total_generation_time_s"] == pytest.approx(1.5)


def test_loop_forces_final_answer_when_budget_exhausted():
    runner = _runner(tools=["execute_python"])
    limit = runner.config.max_tool_iterations
    tool_turn = '<tool_call>{"name": "execute_python", "arguments": {"code": "print(1)"}}</tool_call>'
    # Always ask for a tool: one more turn than the loop budget, so the forced
    # final tool-free turn is what terminates it.
    turns = [(tool_turn, 1, 0.1)] * (limit + 1) + [("final", 1, 0.1)]
    _script(runner, turns)

    conversation, perf = runner.generate("loop", _params())

    assert conversation[-1] == {"role": "assistant", "content": "final"}
    # limit+1 tool-calling turns + 1 forced answer.
    assert perf["model_calls"] == limit + 2
    assert perf["tool_calls"] == limit + 1


def test_loop_respects_configured_max_tool_iterations():
    """A smaller max_tool_iterations shortens the loop before the forced answer."""
    from inference_server.config import ModelConfig
    from inference_server.model_runner import ModelRunner

    runner = ModelRunner(ModelConfig(
        model_id="stub/model", device="cpu",
        tools=["execute_python"], max_tool_iterations=1,
    ))
    runner._ready = True
    tool_turn = '<tool_call>{"name": "execute_python", "arguments": {"code": "print(1)"}}</tool_call>'
    _script(runner, [(tool_turn, 1, 0.1), (tool_turn, 1, 0.1), ("final", 1, 0.1)])

    conversation, perf = runner.generate("loop", _params())
    assert conversation[-1] == {"role": "assistant", "content": "final"}
    # 1 iteration (+1 loop head) tool turns, then the forced final turn = 3.
    assert perf["model_calls"] == 3
    assert perf["tool_calls"] == 2


def test_loop_reports_tool_errors_back_into_conversation():
    runner = _runner(tools=["execute_python"])
    bad_call = '<tool_call>{"name": "no_such_tool", "arguments": {}}</tool_call>'
    _script(runner, [(bad_call, 5, 0.1), ("recovered", 2, 0.1)])

    conversation, _ = runner.generate("go", _params())
    tool_turn = conversation[2]
    assert tool_turn["role"] == "tool"
    assert "unknown tool" in tool_turn["content"]


def test_loop_runs_qwen3_coder_xml_tool_call():
    """The agent loop works end-to-end when the model speaks Qwen3-Coder XML."""
    from inference_server.config import ModelConfig
    from inference_server.model_runner import ModelRunner

    runner = ModelRunner(ModelConfig(
        model_id="stub/model", device="cpu",
        tools=["execute_python"], tool_format="qwen3_coder",
    ))
    runner._ready = True
    xml_turn = (
        "<tool_call><function=execute_python>"
        "<parameter=code>print(6*7)</parameter>"
        "</function></tool_call>"
    )
    _script(runner, [(xml_turn, 10, 1.0), ("The answer is 42.", 5, 0.5)])

    conversation, perf = runner.generate("what is 6*7?", _params())

    assert [m["role"] for m in conversation] == ["user", "assistant", "tool", "assistant"]
    assert conversation[1]["tool_calls"][0]["function"]["name"] == "execute_python"
    assert conversation[2]["content"] == "42"  # tool actually ran
    assert conversation[3]["content"] == "The answer is 42."
    assert perf["tool_calls"] == 1


# ---------------------------------------------------------------------------
# _run_tool <-> _messages wiring: end-to-end through the real agent loop, not
# just the tool functions in isolation - confirms model_runner.py actually
# passes the growing conversation into check_security on each turn, and that
# a tool without a `_messages` parameter never receives it.
# ---------------------------------------------------------------------------


def test_loop_check_security_regression_warning_flows_through_conversation():
    runner = _runner(tools=["check_security"])
    call1 = '<tool_call>{"name": "check_security", "arguments": {"code": "print(1)"}}</tool_call>'  # 0 findings
    call2 = '<tool_call>{"name": "check_security", "arguments": {"code": "eval(x)"}}</tool_call>'  # 1 HIGH finding
    _script(runner, [(call1, 5, 0.1), (call2, 5, 0.1), ("done", 2, 0.1)])

    conversation, _ = runner.generate("fix this", _params())

    # user, assistant(call1), tool(call1 result), assistant(call2), tool(call2 result), assistant(done)
    second_tool_turn = conversation[4]
    assert second_tool_turn["role"] == "tool"
    assert second_tool_turn["name"] == "check_security"
    assert "Regression warning" in second_tool_turn["content"]


def test_loop_check_security_no_warning_on_first_call():
    runner = _runner(tools=["check_security"])
    call = '<tool_call>{"name": "check_security", "arguments": {"code": "eval(x)"}}</tool_call>'
    _script(runner, [(call, 5, 0.1), ("done", 2, 0.1)])

    conversation, _ = runner.generate("fix this", _params())

    first_tool_turn = conversation[2]
    assert "Regression warning" not in first_tool_turn["content"]


def test_run_tool_never_passes_messages_to_a_tool_without_that_parameter():
    # execute_python has no _messages parameter - must run normally and not
    # error out just because _run_tool was handed a conversation to consider.
    runner = _runner(tools=["execute_python"])
    out = runner._run_tool(
        "execute_python", {"code": "print(1)"}, [{"role": "user", "content": "hi"}],
    )
    assert out == "1"
