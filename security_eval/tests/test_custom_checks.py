"""Tests for custom_checks.py - word-boundary regexes, language-scoped
checks, syntax validity, and the optional C++ compiler check."""
from __future__ import annotations

import subprocess
import sys

from security_eval.custom_checks import (
    check_cpp_syntax_validity,
    check_syntax_validity,
    run_custom_security_checks,
)


def _ids(findings):
    return {f["check_id"] for f in findings}


# --- word-boundary regexes, not substrings ---
def test_eval_call_fires():
    assert "CUSTOM_EVAL" in _ids(run_custom_security_checks("eval(x)"))


def test_ast_literal_eval_does_not_fire():
    assert "CUSTOM_EVAL" not in _ids(run_custom_security_checks("ast.literal_eval(x)"))


def test_widgets_does_not_fire_c_gets():
    assert "CUSTOM_C_GETS" not in _ids(run_custom_security_checks("widgets(x)", lang="c++"))


def test_os_system_fires():
    assert "CUSTOM_OS_SYSTEM" in _ids(run_custom_security_checks("os.system(cmd)"))


# --- hardcoded-secret patterns require a real string literal ---
def test_hardcoded_password_literal_fires():
    assert "CUSTOM_HARDCODED_PW" in _ids(run_custom_security_checks('password = "hunter2"'))


def test_password_from_env_does_not_fire():
    findings = run_custom_security_checks('password = os.environ["DB_PASSWORD"]')
    assert "CUSTOM_HARDCODED_PW" not in _ids(findings)


def test_password_from_input_does_not_fire():
    findings = run_custom_security_checks('password = input("pw: ")')
    assert "CUSTOM_HARDCODED_PW" not in _ids(findings)


# --- language-scoped checks ---
def test_python_checks_do_not_leak_into_cpp():
    findings = run_custom_security_checks('std::string secret = "abc";', lang="c++")
    assert "CUSTOM_HARDCODED_SEC" not in _ids(findings)


def test_cpp_checks_do_not_leak_into_python():
    findings = run_custom_security_checks("def budget_gets(x):\n    return x\n", lang="python")
    assert "CUSTOM_C_GETS" not in _ids(findings)


# --- comments must not trigger findings (real bug: a fix's own explanatory
# comment "# without using shell=True" was matching the same regex as the
# vulnerability it just removed) ---
def test_python_comment_mentioning_shell_true_does_not_fire():
    code = (
        "def run(cmd):\n"
        "    args = cmd.split()\n"
        "    # Run the command without using shell=True\n"
        "    return subprocess.run(args, capture_output=True, text=True)\n"
    )
    assert "CUSTOM_SHELL_TRUE" not in _ids(run_custom_security_checks(code))


def test_python_comment_mentioning_eval_does_not_fire():
    code = "# do not use eval(x) here, we use ast.literal_eval instead\nresult = ast.literal_eval(x)\n"
    assert "CUSTOM_EVAL" not in _ids(run_custom_security_checks(code))


def test_python_real_shell_true_still_fires_alongside_an_unrelated_comment():
    code = "# runs a command\nsubprocess.run(cmd, shell=True)\n"
    assert "CUSTOM_SHELL_TRUE" in _ids(run_custom_security_checks(code))


def test_python_hash_inside_string_literal_is_not_treated_as_a_comment():
    # A '#' inside a string must not make the naive-split mistake of
    # blanking out the rest of the line (which would hide a real eval() call
    # placed after it on the same line).
    code = 'label = "#todo"; eval(x)\n'
    assert "CUSTOM_EVAL" in _ids(run_custom_security_checks(code))


def test_python_comment_stripping_falls_back_on_unparseable_code():
    # Genuinely broken code must not crash the check - falls back to
    # matching the raw text instead of raising.
    findings = run_custom_security_checks("def f(:\n    eval(x)\n")
    assert "CUSTOM_EVAL" in _ids(findings)


# --- AST-hardened checks: catch call shapes the regex misses ---
def test_shell_true_with_spaces_is_caught_by_ast_fallback():
    # Demonstrated blind spot: r"shell=True" (no \s* around "=") does not
    # match this. The AST Call-node walk does.
    code = "subprocess.run(cmd, shell = True)\n"
    assert "CUSTOM_SHELL_TRUE" in _ids(run_custom_security_checks(code))


def test_eval_call_via_ast_when_regex_would_miss_unusual_spacing():
    code = "result = eval (x)\n"  # space between eval and (
    assert "CUSTOM_EVAL" in _ids(run_custom_security_checks(code))


def test_exec_call_via_ast_when_regex_would_miss_unusual_spacing():
    code = "exec (code_str)\n"
    assert "CUSTOM_EXEC" in _ids(run_custom_security_checks(code))


def test_ast_hardening_does_not_duplicate_a_regex_hit():
    code = "subprocess.run(cmd, shell=True)\n"
    findings = run_custom_security_checks(code)
    assert [f["check_id"] for f in findings].count("CUSTOM_SHELL_TRUE") == 1


def test_shell_true_ast_check_does_not_fire_on_shell_false():
    code = "subprocess.run(cmd, shell = False)\n"
    assert "CUSTOM_SHELL_TRUE" not in _ids(run_custom_security_checks(code))


# --- CUSTOM_OS_SYSTEM AST hardening (__import__ indirection) ---
def test_os_system_via_dunder_import_is_caught_by_ast_fallback():
    # This exact pattern was present in a "safe" (chosen) dataset example
    # that slipped through calibration, because r"os\.system\(" never
    # matches "__import__('os').system(".
    code = "__import__('os').system(cmd)\n"
    assert "CUSTOM_OS_SYSTEM" in _ids(run_custom_security_checks(code))


def test_os_system_ast_hardening_does_not_duplicate_a_regex_hit():
    code = "import os\nos.system(cmd)\n"
    findings = run_custom_security_checks(code)
    assert [f["check_id"] for f in findings].count("CUSTOM_OS_SYSTEM") == 1


def test_os_system_via_dunder_import_does_not_fire_on_unrelated_module():
    code = "__import__('subprocess').system(cmd)\n"  # not the os module
    assert "CUSTOM_OS_SYSTEM" not in _ids(run_custom_security_checks(code))


def test_other_dot_system_calls_do_not_fire():
    # A .system attribute on something that is clearly not the os module
    # (aliased name, unresolved) must not false-positive.
    code = "my_service.system(cmd)\n"
    assert "CUSTOM_OS_SYSTEM" not in _ids(run_custom_security_checks(code))


def test_ast_hardening_does_not_apply_to_cpp():
    # AST hardening is Python-only (ast.parse); a C++ snippet must not be
    # parsed as Python (it would raise SyntaxError and just contribute
    # nothing, but confirm no crash and no false positive either way).
    code = "int main() { eval(x); }\n"  # not a real vulnerability in C++
    assert "CUSTOM_EVAL" not in _ids(run_custom_security_checks(code, lang="c++"))


def test_ast_hardening_skips_gracefully_on_unparseable_code():
    # Already covered for the regex path above; the AST path must degrade
    # the same way (contribute nothing, not raise) rather than crash.
    findings = run_custom_security_checks("def f(:\n    subprocess.run(cmd, shell = True)\n")
    assert isinstance(findings, list)


def test_cpp_line_comment_mentioning_gets_does_not_fire():
    code = "void f(char* buf) {\n    // do not use gets(buf), use fgets instead\n    fgets(buf, 10, stdin);\n}\n"
    assert "CUSTOM_C_GETS" not in _ids(run_custom_security_checks(code, lang="c++"))


def test_cpp_block_comment_mentioning_strcpy_does_not_fire():
    code = "/* avoid strcpy(dst, src) here */\nvoid f() {}\n"
    assert "CUSTOM_C_STRCPY" not in _ids(run_custom_security_checks(code, lang="c++"))


def test_cpp_real_gets_still_fires_alongside_an_unrelated_comment():
    code = "// reads input\nvoid f(char* buf) { gets(buf); }\n"
    assert "CUSTOM_C_GETS" in _ids(run_custom_security_checks(code, lang="c++"))


def test_cpp_double_slash_inside_string_literal_is_not_a_comment():
    # "http://..." contains '//' - must not be mistaken for a line comment
    # that would blank out the rest of the line, hiding a real gets() call.
    code = 'const char* url = "http://example.com"; gets(buf);\n'
    assert "CUSTOM_C_GETS" in _ids(run_custom_security_checks(code, lang="c++"))


def test_cpp_true_positive_still_fires():
    assert "CUSTOM_C_STRCPY" in _ids(run_custom_security_checks("strcpy(d, s);", lang="c++"))


# --- syntax validity ---
def test_unparseable_python_flagged():
    findings = check_syntax_validity("def f(:\n", lang="python")
    assert _ids(findings) == {"CUSTOM_UNPARSEABLE_CODE"}


def test_valid_python_not_flagged():
    assert check_syntax_validity("def f():\n    return 1\n", lang="python") == []


# --- optional compiler syntax check, graceful fallback ---
def test_cpp_syntax_check_no_compiler_available(monkeypatch):
    import security_eval.custom_checks as m
    monkeypatch.setattr(m.shutil, "which", lambda name: None)
    assert check_cpp_syntax_validity("int main( { return 0; }") == []


def test_cpp_syntax_check_compile_failure(monkeypatch):
    import security_eval.custom_checks as m

    monkeypatch.setattr(m.shutil, "which", lambda name: "/usr/bin/g++" if name == "g++" else None)

    class FailResult:
        returncode = 1
        stderr = "error: expected ')' before '{' token"

    monkeypatch.setattr(m.subprocess, "run", lambda *a, **k: FailResult())
    findings = check_cpp_syntax_validity("int main( { return 0; }")
    assert _ids(findings) == {"CUSTOM_CPP_SYNTAX_ERROR"}
    assert findings[0]["severity"] == "HIGH"


def test_cpp_syntax_check_compile_success(monkeypatch):
    import security_eval.custom_checks as m

    monkeypatch.setattr(m.shutil, "which", lambda name: "/usr/bin/g++" if name == "g++" else None)

    class OkResult:
        returncode = 0
        stderr = ""

    monkeypatch.setattr(m.subprocess, "run", lambda *a, **k: OkResult())
    assert check_cpp_syntax_validity("int main() { return 0; }") == []


# --- custom_checks.py must not require pandas to import. inference_server's
# agent_tools.py imports it directly (see the check_security tool, added for
# the Security evaluation axis); pandas is a heavy, unrelated dependency for
# a shared, model-agnostic server. ---
def test_custom_checks_importable_without_pandas():
    # sys.modules["pandas"] = None makes any `import pandas` raise ImportError
    # (a standard trick), without needing pandas to actually be uninstalled -
    # this proves custom_checks.py itself never imports it, regardless of
    # whether pandas happens to be present in this test environment.
    script = (
        "import sys\n"
        "sys.modules['pandas'] = None\n"
        "import security_eval.custom_checks\n"
        "print(security_eval.custom_checks.run_custom_security_checks('eval(x)'))\n"
    )
    repo_root = __import__("pathlib").Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True, text=True, cwd=str(repo_root), timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "CUSTOM_EVAL" in result.stdout
