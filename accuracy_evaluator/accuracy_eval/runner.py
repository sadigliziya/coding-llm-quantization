"""
Runner: the orchestration loop that ties everything together.

    for each problem:
        build prompt -> server.generate(n samples) -> extract -> grade
    then aggregate pass@k and write per-problem rows to JSONL.

Takes an InferenceServer (real or mock) — that argument is the whole point of
the decoupling.
"""
from __future__ import annotations

import contextlib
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
    # The benchmark's language ("python" | "cpp"). Recorded per row so results are
    # self-describing: language is a dimension of the study now, and downstream
    # readers (plot_results.py) should not have to infer it from dataset names.
    language: str
    task_id: str
    sample_idx: int
    passed: bool
    error_type: str
    detail: str
    prompt_version: str


def _with_progress(problems: list[Problem], enabled: bool):
    """Wrap the problem loop in a tqdm bar when asked, if tqdm is importable.

    A full run is ~963 problems and hours long, so a silent loop is
    indistinguishable from a hung one. tqdm is a soft dependency: the rest of
    accuracy_eval imports with no third-party packages and the test suite relies
    on that, so a missing tqdm degrades to no bar rather than an ImportError.
    """
    if not enabled:
        return problems
    try:
        from tqdm import tqdm  # type: ignore
    except ImportError:
        return problems
    return tqdm(problems, desc="grading", unit="problem")


def evaluate(
    server: InferenceServer,
    problems: list[Problem],
    n_samples: int = 1,
    temperature: float = 0.0,
    seed: int = 0,
    out_path: str | None = None,
    ks: tuple[int, ...] = (1,),
    max_tokens: int = 512,
    progress: bool = False,
    timeout: float = 10.0,
) -> dict:
    """`timeout` is the per-sample sandbox budget. It is tunable because MBPP+'s
    generated harnesses are large (hundreds of KB of cases) and a slow machine
    can push a correct solution past the default, turning it into a false
    'timeout' — a grading artifact that varies with the runner's hardware rather
    than with the model being graded."""
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}")

    rows: list[ResultRow] = []
    per_problem: list[tuple[int, int]] = []  # (n, c) for pass@k
    config_id = "unknown"

    # Rows are streamed to disk as they are graded, not buffered to the end: a
    # full run takes hours on a Kaggle/Colab session that can be preempted, and
    # writing only on completion means a disconnect at hour three loses
    # everything. Flushed per row so a killed process still leaves valid JSONL.
    with contextlib.ExitStack() as stack:
        sink = stack.enter_context(open(out_path, "w", encoding="utf-8")) \
            if out_path else None

        for p in _with_progress(problems, progress):
            prompt = build_prompt(p)
            c = 0
            for s in range(n_samples):
                req = Request(prompt=prompt, generation_params={
                    "temperature": temperature,
                    "seed": seed + s,
                    "max_tokens": max_tokens,
                })
                resp = server.generate(req)
                config_id = resp.config_id
                raw = last_assistant_message(resp.conversation)
                code = extract_code(raw)
                g = grade(code, p, timeout=timeout)
                c += int(g.passed)
                row = ResultRow(
                    config_id=resp.config_id, dataset=p.dataset, language=p.language,
                    task_id=p.task_id, sample_idx=s, passed=g.passed,
                    error_type=g.error_type, detail=g.detail,
                    prompt_version=PROMPT_VERSION,
                )
                rows.append(row)
                if sink is not None:
                    sink.write(json.dumps(asdict(row)) + "\n")
                    sink.flush()
            per_problem.append((n_samples, c))

    metrics = {f"pass@{k}": aggregate_pass_at_k(per_problem, k) for k in ks if k <= n_samples}

    return {
        "config_id": config_id,
        "n_problems": len(problems),
        "n_samples": n_samples,
        "metrics": metrics,
        "rows": [asdict(r) for r in rows],
    }
