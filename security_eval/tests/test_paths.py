from pathlib import Path

from security_eval.paths import scoped_dir


def test_scoped_dir_unset_returns_base_dir_unchanged(monkeypatch):
    monkeypatch.delenv("SECURITY_RUN_TAG", raising=False)
    base = Path("security_eval/iterative/results")
    assert scoped_dir(base) == base


def test_scoped_dir_with_tag_nests_under_it(monkeypatch):
    monkeypatch.setenv("SECURITY_RUN_TAG", "qwen-7b-int4")
    base = Path("security_eval/iterative/results")
    assert scoped_dir(base) == base / "qwen-7b-int4"


def test_scoped_dir_blank_or_whitespace_tag_treated_as_unset(monkeypatch):
    base = Path("security_eval/iterative/results")
    monkeypatch.setenv("SECURITY_RUN_TAG", "")
    assert scoped_dir(base) == base
    monkeypatch.setenv("SECURITY_RUN_TAG", "   ")
    assert scoped_dir(base) == base
