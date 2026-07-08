"""
Runner: the orchestration loop that ties everything together.

    for each problem:
        build prompt -> server.generate(n samples) -> extract -> grade
    then aggregate pass@k and write per-problem rows to JSONL.

Takes an InferenceServer (real or mock) — that argument is the whole point of
the decoupling.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict

from .contract import InferenceServer, Problem, Request, last_assistant_message
from .prompts import build_prompt, PROMPT_VERSION
from .extract import extract_code
from .grader import grade
from .metrics import pass_at_k, aggregate_pass_at_k


@dataclass
class ResultRow:
    config_id: str
    dataset: str
    task_id: str
    sample_idx: int
    passed: bool
    error_type: str
    detail: str
    prompt_version: str


def evaluate(
    server: InferenceServer,
    problems: list[Problem],
    n_samples: int = 1,
    temperature: float = 0.0,
    seed: int = 0,
    out_path: str | None = None,
    ks: tuple[int, ...] = (1,),
) -> dict:
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}")

    rows: list[ResultRow] = []
    per_problem: list[tuple[int, int]] = []  # (n, c) for pass@k
    config_id = "unknown"

    for p in problems:
        prompt = build_prompt(p)
        c = 0
        for s in range(n_samples):
            req = Request(prompt=prompt, generation_params={
                "temperature": temperature,
                "seed": seed + s,
                "max_tokens": 512,
            })
            resp = server.generate(req)
            config_id = resp.config_id
            raw = last_assistant_message(resp.conversation)
            code = extract_code(raw)
            g = grade(code, p)
            c += int(g.passed)
            rows.append(ResultRow(
                config_id=resp.config_id, dataset=p.dataset, task_id=p.task_id,
                sample_idx=s, passed=g.passed, error_type=g.error_type,
                detail=g.detail, prompt_version=PROMPT_VERSION,
            ))
        per_problem.append((n_samples, c))

    metrics = {f"pass@{k}": aggregate_pass_at_k(per_problem, k) for k in ks if k <= n_samples}

    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(asdict(r)) + "\n")

    return {
        "config_id": config_id,
        "n_problems": len(problems),
        "n_samples": n_samples,
        "metrics": metrics,
        "rows": [asdict(r) for r in rows],
    }
