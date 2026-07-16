"""
Code extraction — the fiddly part. Models return prose + markdown fences +
sometimes a repeated signature or an explanation. We need the runnable code out
of the raw generation, reliably.

Strategy (in order):
  1. If there are ```<lang> ... ``` (or bare ```) fences, take the LAST fenced block.
  2. Otherwise assume the whole text is code and use it as-is.
Then a light sanity check that the entry_point is defined.
"""
from __future__ import annotations

import re

# Any info string is accepted (```python, ```py, ```cpp, ```c++, bare ```), not
# just Python's. A tag the pattern doesn't know would otherwise fail to match,
# and extract_code would fall back to returning the model's prose along with the
# code — which then fails to compile/run for reasons that have nothing to do
# with the model's answer.
_FENCE = re.compile(r"```[^\S\r\n]*[\w+#.-]*[^\S\r\n]*\r?\n(.*?)```", re.DOTALL)

# `def name(`, optionally async.
_PY_DEF = "^[^\\S\\r\\n]*(?:async[^\\S\\r\\n]+)?def[^\\S\\r\\n]+{name}[^\\S\\r\\n]*\\("

# A C++ *definition*: the name, an argument list, then a body. The trailing `{`
# is what separates `int foo(int x) {` from a mere call `foo(x);` or a
# prototype `int foo(int);`.
_CPP_DEF = r"\b{name}[^\S\r\n]*\([^;{{}}]*\)[^\S\r\n]*(?:const[^\S\r\n]*)?\{{"


def extract_code(raw: str) -> str:
    """Return the best-guess runnable code from a raw model generation."""
    if raw is None:
        return ""
    blocks = _FENCE.findall(raw)
    if blocks:
        # last fenced block is usually the final answer
        return blocks[-1].strip()
    return raw.strip()


def defines_entry_point(code: str, entry_point: str, language: str = "python") -> bool:
    """Cheap check that the required function name is actually defined.

    Language-aware because the check gates the `no_code` verdict, and C++ has no
    `def`: a Python-shaped test would mark every correct C++ answer as no_code.
    """
    if not code:
        return False
    template = _CPP_DEF if language == "cpp" else _PY_DEF
    pattern = re.compile(template.format(name=re.escape(entry_point)),
                         re.MULTILINE | re.DOTALL)
    return bool(pattern.search(code))
