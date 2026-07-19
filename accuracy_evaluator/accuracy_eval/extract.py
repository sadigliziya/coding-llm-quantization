"""
Pulling the runnable code out of a model reply, which usually mixes prose,
markdown fences and sometimes a repeated signature.

If there are fenced blocks we take one of those, otherwise we treat the whole
reply as code.
"""
from __future__ import annotations

import re

# Matches any info string (```python, ```py, ```cpp, bare ```), since a tag we
# don't know would make the match fail and drag the prose in with the code.
_FENCE = re.compile(r"```[^\S\r\n]*[\w+#.-]*[^\S\r\n]*\r?\n(.*?)```", re.DOTALL)

# `def name(`, optionally async.
_PY_DEF = "^[^\\S\\r\\n]*(?:async[^\\S\\r\\n]+)?def[^\\S\\r\\n]+{name}[^\\S\\r\\n]*\\("

# A C++ definition rather than a call or a prototype: the trailing `{` is what
# tells `int foo(int x) {` apart from `foo(x);` and `int foo(int);`.
_CPP_DEF = r"\b{name}[^\S\r\n]*\([^;{{}}]*\)[^\S\r\n]*(?:const[^\S\r\n]*)?\{{"


def _is_tool_call_json(block: str) -> bool:
    """True if the block is a tool call the server did not parse, not code.

    Checked by shape instead of json.loads, because these are often malformed
    (small models struggle to escape a docstring into a JSON string).
    """
    s = block.strip()
    return s.startswith("{") and '"name"' in s and '"arguments"' in s


def extract_code(raw: str, entry_point: str | None = None,
                 language: str = "python") -> str:
    """Best guess at the runnable code in a model reply.

    If we know the entry point we take the last block that defines it. Just
    taking the last block breaks on agentic replies, where the function comes
    first and a ```json tool call is appended after it.
    """
    if raw is None:
        return ""
    blocks = _FENCE.findall(raw)
    if not blocks:
        return raw.strip()
    if entry_point:
        for block in reversed(blocks):
            if defines_entry_point(block, entry_point, language):
                return block.strip()
    # Nothing defined the entry point, so fall back to the last block that is
    # not a leftover tool call.
    for block in reversed(blocks):
        if not _is_tool_call_json(block):
            return block.strip()
    return blocks[-1].strip()


def defines_entry_point(code: str, entry_point: str, language: str = "python") -> bool:
    """Check the required function is actually defined. C++ has no `def`, so
    the pattern depends on the language."""
    if not code:
        return False
    template = _CPP_DEF if language == "cpp" else _PY_DEF
    pattern = re.compile(template.format(name=re.escape(entry_point)),
                         re.MULTILINE | re.DOTALL)
    return bool(pattern.search(code))
