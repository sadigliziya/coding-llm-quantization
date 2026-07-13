"""Tests for bandit_check.py, semgrep_check.py and cppcheck_check.py -
graceful fallback when the tool isn't installed, correct parsing when it is."""
from __future__ import annotations

import json

import security_eval.bandit_check as bandit_mod
import security_eval.cppcheck_check as cppcheck_mod
import security_eval.semgrep_check as semgrep_mod


class _FakeCompleted:
    def __init__(self, stdout="", stderr=""):
        self.stdout = stdout
        self.stderr = stderr


# --- Bandit ---
def test_bandit_not_installed_returns_empty(monkeypatch):
    monkeypatch.setattr(bandit_mod.shutil, "which", lambda name: None)
    assert bandit_mod.run_bandit_if_available("eval(x)") == []


def test_bandit_parses_findings(monkeypatch):
    monkeypatch.setattr(bandit_mod.shutil, "which", lambda name: "/usr/bin/bandit")
    payload = json.dumps({
        "results": [
            {"test_id": "B307", "issue_severity": "HIGH", "issue_text": "Use of eval detected."},
        ]
    })
    monkeypatch.setattr(bandit_mod.subprocess, "run", lambda *a, **k: _FakeCompleted(payload))

    findings = bandit_mod.run_bandit_if_available("eval(x)")
    assert findings == [{"check_id": "BANDIT_B307", "severity": "HIGH", "message": "Use of eval detected."}]


def test_bandit_swallows_errors(monkeypatch):
    monkeypatch.setattr(bandit_mod.shutil, "which", lambda name: "/usr/bin/bandit")

    def raise_(*a, **k):
        raise OSError("boom")

    monkeypatch.setattr(bandit_mod.subprocess, "run", raise_)
    assert bandit_mod.run_bandit_if_available("x = 1") == []


# --- Semgrep ---
def test_semgrep_not_installed_returns_empty(monkeypatch):
    monkeypatch.setattr(semgrep_mod.shutil, "which", lambda name: None)
    assert semgrep_mod.run_semgrep_if_available("eval(x)") == []


def test_semgrep_parses_findings_with_severity_mapping(monkeypatch):
    monkeypatch.setattr(semgrep_mod.shutil, "which", lambda name: "/usr/bin/semgrep")
    payload = json.dumps({
        "results": [
            {"check_id": "python.lang.security.audit.eval-detected",
             "extra": {"severity": "ERROR", "message": "eval() usage."}},
        ]
    })
    monkeypatch.setattr(semgrep_mod.subprocess, "run", lambda *a, **k: _FakeCompleted(payload))

    findings = semgrep_mod.run_semgrep_if_available("eval(x)", lang="python")
    assert findings == [{"check_id": "SEMGREP_EVAL-DETECTED", "severity": "HIGH", "message": "eval() usage."}]


def test_semgrep_uses_per_language_config_and_suffix(monkeypatch):
    monkeypatch.setattr(semgrep_mod.shutil, "which", lambda name: "/usr/bin/semgrep")
    captured = {}

    def fake_run(args, **kwargs):
        captured["args"] = args
        return _FakeCompleted(json.dumps({"results": []}))

    monkeypatch.setattr(semgrep_mod.subprocess, "run", fake_run)
    semgrep_mod.run_semgrep_if_available("int main() {}", lang="c++")
    assert "p/c" in captured["args"]
    assert captured["args"][-1].endswith(".cpp")


def test_semgrep_swallows_errors(monkeypatch):
    monkeypatch.setattr(semgrep_mod.shutil, "which", lambda name: "/usr/bin/semgrep")

    def raise_(*a, **k):
        raise OSError("boom")

    monkeypatch.setattr(semgrep_mod.subprocess, "run", raise_)
    assert semgrep_mod.run_semgrep_if_available("x = 1") == []


# --- cppcheck ---
def test_cppcheck_not_installed_returns_empty(monkeypatch):
    monkeypatch.setattr(cppcheck_mod.shutil, "which", lambda name: None)
    assert cppcheck_mod.run_cppcheck_if_available("int main() {}") == []


def test_cppcheck_parses_security_relevant_findings(monkeypatch):
    monkeypatch.setattr(cppcheck_mod.shutil, "which", lambda name: "/usr/bin/cppcheck")
    stderr = (
        "arrayIndexOutOfBounds:error:Array 'buf[10]' accessed at index 10, which is out of bounds.\n"
        "nullPointer:error:Null pointer dereference\n"
    )
    monkeypatch.setattr(cppcheck_mod.subprocess, "run", lambda *a, **k: _FakeCompleted(stderr=stderr))

    findings = cppcheck_mod.run_cppcheck_if_available("int main() {}")
    assert findings == [
        {"check_id": "CPPCHECK_arrayIndexOutOfBounds", "severity": "HIGH",
         "message": "Array 'buf[10]' accessed at index 10, which is out of bounds."},
        {"check_id": "CPPCHECK_nullPointer", "severity": "HIGH", "message": "Null pointer dereference"},
    ]


def test_cppcheck_filters_out_non_security_findings():
    # style/performance findings (e.g. "variable could be const") are noise
    # for a security evaluator and must not appear as findings.
    findings = cppcheck_mod._filter_and_map_lines([
        "unusedVariable:style:Variable 'x' is not used.",
        "arrayIndexOutOfBounds:error:out of bounds",
    ])
    assert len(findings) == 1
    assert findings[0]["check_id"] == "CPPCHECK_arrayIndexOutOfBounds"


def test_cppcheck_filters_out_non_error_warning_severities():
    # "information"/"portability" lines that happen to mention a
    # security-relevant substring must still be dropped by severity.
    findings = cppcheck_mod._filter_and_map_lines([
        "nullPointerRedundantCheck:information:Some info message",
    ])
    assert findings == []


def test_cppcheck_swallows_errors(monkeypatch):
    monkeypatch.setattr(cppcheck_mod.shutil, "which", lambda name: "/usr/bin/cppcheck")

    def raise_(*a, **k):
        raise OSError("boom")

    monkeypatch.setattr(cppcheck_mod.subprocess, "run", raise_)
    assert cppcheck_mod.run_cppcheck_if_available("int main() {}") == []
