"""Tests for custom_checks.py - word-boundary regexes, language-scoped
checks, syntax validity, and the optional C++ compiler check."""
from __future__ import annotations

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
