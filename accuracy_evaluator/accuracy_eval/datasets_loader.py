"""
Dataset loading. Normalizes HumanEval, (sanitized) MBPP, and the EvalPlus
variants (HumanEval+ / MBPP+) into the common `Problem` schema so nothing
downstream cares which benchmark it came from.

Each loader tries the real Hugging Face dataset first; if `datasets` isn't
installed or the hub isn't reachable (e.g. offline / restricted network), it
falls back to a small bundled sample so the pipeline still runs end-to-end.

The EvalPlus datasets (`humaneval_plus`, `mbpp_plus`) share the exact same row
shape as their base benchmarks — they only carry stronger, edge-case-heavy test
suites — so they reuse the same normalization and just point at a different HF
name / bundled sample.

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


def _load_rows(hf_name: str, hf_config: str | None, split: str, sample_file: str) -> tuple[list[dict[str, Any]], str]:
    """Try the real HF dataset; fall back to the bundled offline sample."""
    try:
        from datasets import load_dataset  # type: ignore
        ds = load_dataset(hf_name, hf_config, split=split) if hf_config \
            else load_dataset(hf_name, split=split)
        return [dict(r) for r in ds], "huggingface"
    except Exception:
        return _read_jsonl(os.path.join(_DATA_DIR, sample_file)), "bundled-sample"


def _normalize_humaneval_rows(rows: list[dict[str, Any]], dataset: str) -> list[Problem]:
    """HumanEval-shaped rows: prompt is a signature+docstring, `test` already
    ends by calling check(entry_point). Shared by HumanEval and HumanEval+."""
    return [
        Problem(
            task_id=r["task_id"],
            dataset=dataset,
            language="python",
            prompt=r["prompt"],
            entry_point=r["entry_point"],
            test_code=r["test"],
            canonical_solution=r.get("canonical_solution", ""),
        )
        for r in rows
    ]


def _normalize_mbpp_rows(rows: list[dict[str, Any]], dataset: str) -> list[Problem]:
    """MBPP-shaped rows: NL description prompt, asserts joined into test_code.
    Shared by sanitized MBPP and MBPP+."""
    problems = []
    for r in rows:
        entry = r.get("entry_point") or _guess_entry_point(r)
        test_code = "\n".join(list(r.get("test_imports", [])) + list(r["test_list"]))
        problems.append(Problem(
            task_id=r["task_id"] if isinstance(r["task_id"], str) else f"Mbpp/{r['task_id']}",
            dataset=dataset,
            language="python",
            prompt=r["prompt"],           # NL description
            entry_point=entry,
            test_code=test_code,          # list of asserts, joined
            canonical_solution=r.get("code", ""),
        ))
    return problems


def load_humaneval(limit: int | None = None) -> list[Problem]:
    rows, source = _load_rows("openai/openai_humaneval", None, "test", "sample_humaneval.jsonl")
    problems = _normalize_humaneval_rows(rows, "humaneval")
    if limit:
        problems = problems[:limit]
    print(f"[loader] humaneval: {len(problems)} problems from {source}")
    return problems


# MBPP: sanitized subset; NL description prompt, asserts joined into test_code.
def load_mbpp(limit: int | None = None) -> list[Problem]:
    rows, source = _load_rows("google-research-datasets/mbpp", "sanitized", "test", "sample_mbpp.jsonl")
    problems = _normalize_mbpp_rows(rows, "mbpp")
    if limit:
        problems = problems[:limit]
    print(f"[loader] mbpp: {len(problems)} problems from {source}")
    return problems


# HumanEval+ (EvalPlus): same problems as HumanEval, but with far stronger tests.
def load_humaneval_plus(limit: int | None = None) -> list[Problem]:
    rows, source = _load_rows("evalplus/humanevalplus", None, "test", "sample_humanevalplus.jsonl")
    problems = _normalize_humaneval_rows(rows, "humaneval_plus")
    if limit:
        problems = problems[:limit]
    print(f"[loader] humaneval_plus: {len(problems)} problems from {source}")
    return problems


# MBPP+ (EvalPlus): sanitized MBPP problems augmented with many more edge-case asserts.
def load_mbpp_plus(limit: int | None = None) -> list[Problem]:
    rows, source = _load_rows("evalplus/mbppplus", None, "test", "sample_mbppplus.jsonl")
    problems = _normalize_mbpp_rows(rows, "mbpp_plus")
    if limit:
        problems = problems[:limit]
    print(f"[loader] mbpp_plus: {len(problems)} problems from {source}")
    return problems


def _guess_entry_point(row: dict[str, Any]) -> str:
    """MBPP rows sometimes lack an explicit entry_point; parse it from `code`."""
    import re
    m = re.search(r"def\s+([A-Za-z_]\w*)\s*\(", row.get("code", ""))
    return m.group(1) if m else "solution"


# Registry so callers can pick datasets by name (e.g. from a CLI/config).
LOADERS = {
    "humaneval": load_humaneval,
    "mbpp": load_mbpp,
    "humaneval_plus": load_humaneval_plus,
    "mbpp_plus": load_mbpp_plus,
}


def load_all(limit: int | None = None) -> list[Problem]:
    problems: list[Problem] = []
    for load in LOADERS.values():
        problems += load(limit)
    return problems
