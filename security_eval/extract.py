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

    # Truncated at the token limit — closing ``` never arrived. Without this,
    # the opening ```python line ends up in the code, causing a syntax error.
    match = re.search(r"```(?:python|c\+\+|cpp|c)?\n(.*)", content, re.DOTALL)
    if match:
        return match.group(1).strip()

    return content.strip()


def trim_repetition(code: str, max_repeats: int = 3) -> str:
    """Caps runs of identical lines. Small models sometimes repeat a line until
    the token limit is hit, causing mid-statement truncation."""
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
