"""Tests for extract.py."""
from __future__ import annotations

from security_eval.extract import extract_code, trim_repetition


def _response(content: str) -> dict:
    return {"conversation": [{"role": "assistant", "content": content}]}


def test_extract_code_normal_fence():
    resp = _response("blah\n```python\ndef f():\n    return 1\n```\nend")
    assert extract_code(resp) == "def f():\n    return 1"


def test_extract_code_unterminated_fence():
    # Truncated at the token limit, closing fence never arrives.
    resp = _response("```python\ndef f():\n    return 1")
    assert extract_code(resp) == "def f():\n    return 1"


def test_extract_code_no_fence_at_all():
    resp = _response("def f():\n    return 1")
    assert extract_code(resp) == "def f():\n    return 1"


def test_extract_code_no_assistant_message():
    assert extract_code({"conversation": [{"role": "user", "content": "hi"}]}) == ""


def test_extract_code_cpp_fence():
    resp = _response("```c++\nint main() { return 0; }\n```")
    assert extract_code(resp) == "int main() { return 0; }"


def test_trim_repetition_collapses_runs():
    code = "print(1)\n" + "print(x)\n" * 10 + "print(2)\n"
    trimmed = trim_repetition(code, max_repeats=3)
    assert trimmed.count("print(x)") == 3


def test_trim_repetition_leaves_normal_code_untouched():
    code = "def f():\n    a = 1\n    b = 2\n    return a + b\n"
    assert trim_repetition(code) == code.rstrip("\n")


def test_trim_repetition_ignores_blank_lines():
    code = "a = 1\n\n\n\n\nb = 2\n"
    assert trim_repetition(code) == code.rstrip("\n")
