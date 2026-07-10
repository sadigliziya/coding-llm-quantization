"""Tests for bandit_check.py and semgrep_check.py - graceful fallback when
the tool isn't installed, correct parsing when it is."""
from __future__ import annotations

import json

import security_eval.bandit_check as bandit_mod
import security_eval.semgrep_check as semgrep_mod


class _FakeCompleted:
    def __init__(self, stdout):
        self.stdout = stdout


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
