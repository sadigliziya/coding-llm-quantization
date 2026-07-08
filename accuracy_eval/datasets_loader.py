"""
Dataset loading. Normalizes HumanEval and (sanitized) MBPP into the common
`Problem` schema so nothing downstream cares which benchmark it came from.

Each loader tries the real Hugging Face dataset first; if `datasets` isn't
installed or the hub isn't reachable (e.g. offline / restricted network), it
falls back to a small bundled sample so the pipeline still runs end-to-end.
Extension point: a MultiPL-E loader would live here and set language != "python".
"""
from __future__ import annotations

import json
import os
from typing import Any

from .contract import Problem

_DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


def _read_jsonl(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_humaneval(limit: int | None = None) -> list[Problem]:
    rows: list[dict[str, Any]]
    source = "huggingface"
    try:
        from datasets import load_dataset  # type: ignore
        ds = load_dataset("openai/openai_humaneval", split="test")
        rows = [dict(r) for r in ds]
    except Exception:
        source = "bundled-sample"
        rows = _read_jsonl(os.path.join(_DATA_DIR, "sample_humaneval.jsonl"))

    problems = []
    for r in rows:
        problems.append(Problem(
            task_id=r["task_id"],
            dataset="humaneval",
            language="python",
            prompt=r["prompt"],
            entry_point=r["entry_point"],
            # HumanEval `test` already ends by calling check(entry_point)
            test_code=r["test"],
            canonical_solution=r.get("canonical_solution", ""),
        ))
    if limit:
        problems = problems[:limit]
    print(f"[loader] humaneval: {len(problems)} problems from {source}")
    return problems


# MBPP: sanitized subset; NL description prompt, asserts joined into test_code.
def load_mbpp(limit: int | None = None) -> list[Problem]:
    rows: list[dict[str, Any]]
    source = "huggingface"
    try:
        from datasets import load_dataset  # type: ignore
        ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
        rows = [dict(r) for r in ds]
    except Exception:
        source = "bundled-sample"
        rows = _read_jsonl(os.path.join(_DATA_DIR, "sample_mbpp.jsonl"))

    problems = []
    for r in rows:
        entry = r.get("entry_point") or _guess_entry_point(r)
        test_code = "\n".join(list(r.get("test_imports", [])) + list(r["test_list"]))
        problems.append(Problem(
            task_id=r["task_id"] if isinstance(r["task_id"], str) else f"Mbpp/{r['task_id']}",
            dataset="mbpp",
            language="python",
            prompt=r["prompt"],           # NL description
            entry_point=entry,
            test_code=test_code,          # list of asserts, joined
            canonical_solution=r.get("code", ""),
        ))
    if limit:
        problems = problems[:limit]
    print(f"[loader] mbpp: {len(problems)} problems from {source}")
    return problems


def _guess_entry_point(row: dict[str, Any]) -> str:
    """MBPP rows sometimes lack an explicit entry_point; parse it from `code`."""
    import re
    m = re.search(r"def\s+([A-Za-z_]\w*)\s*\(", row.get("code", ""))
    return m.group(1) if m else "solution"


def load_all(limit: int | None = None) -> list[Problem]:
    return load_humaneval(limit) + load_mbpp(limit)
