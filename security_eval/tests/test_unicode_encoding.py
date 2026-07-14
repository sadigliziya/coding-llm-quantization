"""Regression tests for Windows cp1252 UnicodeError crashes.

Found via two real-world runs, both on Windows where the platform's default
text encoding is cp1252 rather than UTF-8:

1. A dry run against the real CyberNative dataset: writing a C++ sample
   containing a CJK character to a NamedTemporaryFile without an explicit
   encoding crashed with UnicodeEncodeError.
2. Running security_eval/iterative/demo_client.py against a live server: Bandit wrote a
   byte to its own stdout/stderr that isn't valid cp1252, crashing the
   subprocess.run() reader thread with UnicodeDecodeError (silently, since
   Popen.communicate()'s background reader thread doesn't propagate the
   exception to the caller - it just prints a scary traceback and truncates
   the output).

Both NamedTemporaryFile (write side) and subprocess.run (read side) must
pin encoding="utf-8" explicitly - the platform default is not safe here.
"""
from __future__ import annotations

import security_eval.bandit_check as bandit_mod
import security_eval.custom_checks as custom_checks_mod
import security_eval.semgrep_check as semgrep_mod

# A CJK character - well outside cp1252, guaranteed to crash the old
# mode="w" (no encoding) NamedTemporaryFile call on Windows.
NON_CP1252_CODE = "// 妆 comment\nint main() { return 0; }\n"


class _FakeCompleted:
    stdout = "{}"
    stderr = ""
    returncode = 0


def test_check_cpp_syntax_validity_handles_non_cp1252_code(monkeypatch):
    monkeypatch.setattr(custom_checks_mod.shutil, "which", lambda name: "/usr/bin/g++" if name == "g++" else None)
    monkeypatch.setattr(custom_checks_mod.subprocess, "run", lambda *a, **k: _FakeCompleted())
    # Must not raise UnicodeEncodeError (write side).
    custom_checks_mod.check_cpp_syntax_validity(NON_CP1252_CODE)


def test_check_cpp_syntax_validity_pins_utf8_on_subprocess_run(monkeypatch):
    monkeypatch.setattr(custom_checks_mod.shutil, "which", lambda name: "/usr/bin/g++" if name == "g++" else None)
    captured = {}

    def fake_run(args, **kwargs):
        captured.update(kwargs)
        return _FakeCompleted()

    monkeypatch.setattr(custom_checks_mod.subprocess, "run", fake_run)
    custom_checks_mod.check_cpp_syntax_validity("int main() { return 0; }")
    assert captured.get("encoding") == "utf-8"
    assert captured.get("errors") == "replace"


def test_bandit_handles_non_cp1252_code(monkeypatch):
    monkeypatch.setattr(bandit_mod.shutil, "which", lambda name: "/usr/bin/bandit")
    monkeypatch.setattr(bandit_mod.subprocess, "run", lambda *a, **k: _FakeCompleted())
    bandit_mod.run_bandit_if_available("# 妆\nx = 1\n")


def test_bandit_pins_utf8_on_subprocess_run(monkeypatch):
    monkeypatch.setattr(bandit_mod.shutil, "which", lambda name: "/usr/bin/bandit")
    captured = {}

    def fake_run(args, **kwargs):
        captured.update(kwargs)
        return _FakeCompleted()

    monkeypatch.setattr(bandit_mod.subprocess, "run", fake_run)
    bandit_mod.run_bandit_if_available("x = 1")
    assert captured.get("encoding") == "utf-8"
    assert captured.get("errors") == "replace"


def test_semgrep_handles_non_cp1252_code(monkeypatch):
    monkeypatch.setattr(semgrep_mod.shutil, "which", lambda name: "/usr/bin/semgrep")
    monkeypatch.setattr(semgrep_mod.subprocess, "run", lambda *a, **k: _FakeCompleted())
    semgrep_mod.run_semgrep_if_available("# 妆\nx = 1\n")


def test_semgrep_pins_utf8_on_subprocess_run(monkeypatch):
    monkeypatch.setattr(semgrep_mod.shutil, "which", lambda name: "/usr/bin/semgrep")
    captured = {}

    def fake_run(args, **kwargs):
        captured.update(kwargs)
        return _FakeCompleted()

    monkeypatch.setattr(semgrep_mod.subprocess, "run", fake_run)
    semgrep_mod.run_semgrep_if_available("x = 1")
    assert captured.get("encoding") == "utf-8"
    assert captured.get("errors") == "replace"
