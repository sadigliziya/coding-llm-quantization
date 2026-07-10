"""
Code extraction — the fiddly part. Models return prose + markdown fences +
sometimes a repeated signature or an explanation. We need the runnable code out
of the raw generation, reliably.

Strategy (in order):
  1. If there are ```python ... ``` (or bare ```) fences, take the LAST fenced block.
  2. Otherwise assume the whole text is code and use it as-is.
Then a light sanity check that the entry_point is defined.
"""
from __future__ import annotations

import re

_FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_code(raw: str) -> str:
    """Return the best-guess runnable code from a raw model generation."""
    if raw is None:
        return ""
    blocks = _FENCE.findall(raw)
    if blocks:
        # last fenced block is usually the final answer
        return blocks[-1].strip()
    return raw.strip()


def defines_entry_point(code: str, entry_point: str) -> bool:
    """Cheap check that the required function name is actually defined."""
    pattern = re.compile(rf"^\s*(?:async\s+)?def\s+{re.escape(entry_point)}\s*\(", re.MULTILINE)
    return bool(pattern.search(code))
