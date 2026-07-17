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
import time
from dataclasses import dataclass, asdict

from .contract import InferenceServer, Problem, Request, last_assistant_message
from .prompts import build_prompt, build_system_prompt, PROMPT_VERSION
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


def _hms(seconds: float) -> str:
    seconds = int(max(seconds, 0))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}"


class _Progress:
    """Line-based progress for the (hours-long) full runs.

    Deliberately NOT a tqdm bar. The target environment is a Kaggle "Save & Run
    All" job whose log is captured text: a \\r-updating bar does not render
    there, so the entire run shows nothing between "Server ready" and the final
    summary, and a slow run looks exactly like a wedged one. Plain flushed lines
    survive capture, and carry the ETA needed to judge whether a run will finish
    before the session's wall-clock limit.

    `pass` is the running share of graded SAMPLES that passed — equal to pass@1
    for the default greedy n_samples=1, and honest (rather than mislabelled) for
    n>1. It is a progress signal, not the reported metric.
    """

    def __init__(self, total: int, enabled: bool, every: int = 25):
        self.total = total
        self.enabled = enabled and total > 0
        self.every = max(1, every)
        self.start = time.time()

    def update(self, done: int, problem: Problem, passed_samples: int,
               total_samples: int) -> None:
        if not self.enabled:
            return
        # Always emit the first and last; otherwise every `every` problems, so a
        # 1521-problem run logs ~60 lines rather than 1521.
        if done not in (1, self.total) and done % self.every:
            return
        elapsed = time.time() - self.start
        eta = (elapsed / done) * (self.total - done)
        share = (100.0 * passed_samples / total_samples) if total_samples else 0.0
        print(f"[{done:>5}/{self.total}] {100.0 * done / self.total:3.0f}%  "
              f"{problem.dataset:<15} pass {share:3.0f}%  "
              f"elapsed {_hms(elapsed)}  eta {_hms(eta)}", flush=True)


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
    progress_every: int = 25,
    timeout: float = 10.0,
    agentic: bool = False,
) -> dict:
    """`timeout` is the per-sample sandbox budget. It is tunable because MBPP+'s
    generated harnesses are large (hundreds of KB of cases) and a slow machine
    can push a correct solution past the default, turning it into a false
    'timeout' — a grading artifact that varies with the runner's hardware rather
    than with the model being graded.

    `agentic` sends a per-problem system prompt (build_system_prompt) telling the
    model to test its code with a tool before answering. This only has an effect
    against a live server started with the matching --tools; grading is unchanged
    — the final answer is extracted and run against the hidden tests exactly as in
    the baseline, so the two runs are directly comparable."""
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}")

    rows: list[ResultRow] = []
    per_problem: list[tuple[int, int]] = []  # (n, c) for pass@k
    config_id = "unknown"
    reporter = _Progress(len(problems), enabled=progress, every=progress_every)
    passed_samples = 0

    # Rows are streamed to disk as they are graded, not buffered to the end: a
    # full run takes hours on a Kaggle/Colab session that can be preempted, and
    # writing only on completion means a disconnect at hour three loses
    # everything. Flushed per row so a killed process still leaves valid JSONL.
    with contextlib.ExitStack() as stack:
        sink = stack.enter_context(open(out_path, "w", encoding="utf-8")) \
            if out_path else None

        for index, p in enumerate(problems, start=1):
            prompt = build_prompt(p)
            system_prompt = build_system_prompt(p) if agentic else None
            c = 0
            for s in range(n_samples):
                req = Request(prompt=prompt, system_prompt=system_prompt,
                              generation_params={
                    "temperature": temperature,
                    "seed": seed + s,
                    "max_tokens": max_tokens,
                })
                resp = server.generate(req)
                config_id = resp.config_id
                raw = last_assistant_message(resp.conversation)
                # entry_point/language let extract_code pick the block that
                # defines the target function over a trailing ```json tool call
                # an agentic turn may leave behind (see extract.extract_code).
                code = extract_code(raw, entry_point=p.entry_point, language=p.language)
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
            passed_samples += c
            reporter.update(index, p, passed_samples, index * n_samples)

    metrics = {f"pass@{k}": aggregate_pass_at_k(per_problem, k) for k in ks if k <= n_samples}

    return {
        "config_id": config_id,
        "n_problems": len(problems),
        "n_samples": n_samples,
        "metrics": metrics,
        "rows": [asdict(r) for r in rows],
    }
