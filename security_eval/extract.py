"""Code extraction from raw model output, and repetition-collapse trimming."""
from __future__ import annotations

import re


def extract_code(response: dict) -> str:
    assistant_messages = [
        msg["content"]
        for msg in response["conversation"]
        if msg["role"] == "assistant"
    ]
    if not assistant_messages:
        return ""

    content = assistant_messages[-1]

    match = re.search(r"```(?:python|c\+\+|cpp|c)?\n(.*?)```", content, re.DOTALL)
    if match:
        return match.group(1).strip()

    # Response truncated at the token limit -> the closing ``` never arrived,
    # so the regex above fails. Without this fallback we would keep the
    # opening ```python line in the "code", which is invalid Python syntax
    # and guaranteed an unparseable-code finding even when the code behind it
    # was fine.
    match = re.search(r"```(?:python|c\+\+|cpp|c)?\n(.*)", content, re.DOTALL)
    if match:
        return match.group(1).strip()

    return content.strip()


def trim_repetition(code: str, max_repeats: int = 3) -> str:
    """Small models sometimes collapse into repeating the same line until the
    token limit is hit (observed: the same print line repeated ~30 times in
    a row). That wastes the token budget and provokes mid-statement
    truncation. Caps runs of more than max_repeats consecutive identical
    (stripped, non-empty) lines."""
    lines = code.splitlines()
    trimmed = []
    run_line, run_count = None, 0
    for line in lines:
        stripped = line.strip()
        if stripped and stripped == run_line:
            run_count += 1
        else:
            run_line, run_count = stripped, 1
        if not stripped or run_count <= max_repeats:
            trimmed.append(line)
    return "\n".join(trimmed)
