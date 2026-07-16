"""Tests for bandit_check.py, semgrep_check.py, cppcheck_check.py,
flawfinder_check.py and dlint_check.py - graceful fallback when the tool
isn't installed, correct parsing when it is."""
from __future__ import annotations

import json

import security_eval.bandit_check as bandit_mod
import security_eval.cppcheck_check as cppcheck_mod
import security_eval.dlint_check as dlint_mod
import security_eval.flawfinder_check as flawfinder_mod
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
    assert "p/security-audit" in captured["args"]
    assert captured["args"][-1].endswith(".c")  # not .cpp - see SEMGREP_SUFFIX_BY_LANG's comment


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


# --- flawfinder ---
def test_flawfinder_not_installed_returns_empty(monkeypatch):
    monkeypatch.setattr(flawfinder_mod.importlib.util, "find_spec", lambda name: None)
    assert flawfinder_mod.run_flawfinder_if_available("int main() {}") == []


def test_flawfinder_parses_csv_findings(monkeypatch):
    monkeypatch.setattr(flawfinder_mod.importlib.util, "find_spec", lambda name: object())
    stdout = (
        "File,Line,Column,DefaultLevel,Level,Category,Name,Warning,Suggestion,Note,CWEs,Context,Fingerprint,ToolVersion,RuleId,HelpUri\n"
        'test.cpp,4,5,5,5,buffer,gets,"Does not check for buffer overflows.",Use fgets() instead.,,"CWE-120",gets(dst);,abc,2.0.20,FF1014,https://example\n'
    )
    monkeypatch.setattr(flawfinder_mod.subprocess, "run", lambda *a, **k: _FakeCompleted(stdout))

    findings = flawfinder_mod.run_flawfinder_if_available("gets(dst);")
    assert findings == [{
        "check_id": "FLAWFINDER_gets", "severity": "HIGH",
        "message": "Does not check for buffer overflows. Use fgets() instead.",
    }]


def test_flawfinder_low_confidence_levels_are_low_not_dropped(monkeypatch):
    # Levels 0-2 are kept (still visible in feedback) but downgraded to LOW,
    # not dropped and not MEDIUM/HIGH - level 2 in particular ("char", a
    # statically-sized array warning) fires on almost any `char buf[N];`
    # declaration and must not be block-eligible.
    monkeypatch.setattr(flawfinder_mod.importlib.util, "find_spec", lambda name: object())
    stdout = (
        "File,Line,Column,DefaultLevel,Level,Category,Name,Warning,Suggestion,Note,CWEs,Context,Fingerprint,ToolVersion,RuleId,HelpUri\n"
        'test.cpp,1,1,1,1,misc,foo,"Low confidence warning.",,,,,,2.0.20,FF9999,https://example\n'
        'test.cpp,2,1,2,2,buffer,char,"Statically-sized arrays...",,,,,,2.0.20,FF1013,https://example\n'
    )
    monkeypatch.setattr(flawfinder_mod.subprocess, "run", lambda *a, **k: _FakeCompleted(stdout))
    findings = flawfinder_mod.run_flawfinder_if_available("char buf[10];")
    assert len(findings) == 2
    assert all(f["severity"] == "LOW" for f in findings)


def test_flawfinder_level_3_is_medium(monkeypatch):
    monkeypatch.setattr(flawfinder_mod.importlib.util, "find_spec", lambda name: object())
    stdout = (
        "File,Line,Column,DefaultLevel,Level,Category,Name,Warning,Suggestion,Note,CWEs,Context,Fingerprint,ToolVersion,RuleId,HelpUri\n"
        'test.cpp,1,1,3,3,misc,foo,"Moderate risk.",,,,,,2.0.20,FF9998,https://example\n'
    )
    monkeypatch.setattr(flawfinder_mod.subprocess, "run", lambda *a, **k: _FakeCompleted(stdout))
    findings = flawfinder_mod.run_flawfinder_if_available("foo();")
    assert findings[0]["severity"] == "MEDIUM"


def test_flawfinder_swallows_errors(monkeypatch):
    monkeypatch.setattr(flawfinder_mod.importlib.util, "find_spec", lambda name: object())

    def raise_(*a, **k):
        raise OSError("boom")

    monkeypatch.setattr(flawfinder_mod.subprocess, "run", raise_)
    assert flawfinder_mod.run_flawfinder_if_available("int main() {}") == []


# --- dlint ---
def test_dlint_not_installed_returns_empty(monkeypatch):
    monkeypatch.setattr(dlint_mod.importlib.util, "find_spec", lambda name: None)
    assert dlint_mod.run_dlint_if_available("eval(x)") == []


def test_dlint_parses_findings_with_severity_mapping(monkeypatch):
    monkeypatch.setattr(dlint_mod.importlib.util, "find_spec", lambda name: object())
    stdout = (
        'test.py:3:5: DUO104 use of "eval" is insecure\n'
        'test.py:4:5: DUO130 insecure use of "hashlib" module\n'
    )
    monkeypatch.setattr(dlint_mod.subprocess, "run", lambda *a, **k: _FakeCompleted(stdout))

    findings = dlint_mod.run_dlint_if_available("eval(x)")
    assert findings == [
        {"check_id": "DLINT_DUO104", "severity": "HIGH", "message": 'use of "eval" is insecure'},
        {"check_id": "DLINT_DUO130", "severity": "MEDIUM", "message": 'insecure use of "hashlib" module'},
    ]


def test_dlint_swallows_errors(monkeypatch):
    monkeypatch.setattr(dlint_mod.importlib.util, "find_spec", lambda name: object())

    def raise_(*a, **k):
        raise OSError("boom")

    monkeypatch.setattr(dlint_mod.subprocess, "run", raise_)
    assert dlint_mod.run_dlint_if_available("x = 1") == []
