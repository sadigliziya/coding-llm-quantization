"""
Live end-to-end demo. Same pipeline as run_demo.py, but against a REAL running
inference_server instead of the MockInferenceServer — the proof that swapping the
server object is the only change needed to grade a live model.

Prerequisite: start the server first, WITHOUT --tools (the accuracy evaluator
expects plain single-turn generation):

    pip install -r requirements.txt
    python -m inference_server --model-id Qwen/Qwen2.5-1.5B-Instruct \
        --device cpu --dtype float32

Then, from the accuracy_evaluator/ directory:

    python run_demo_live.py                                   # temperature-0 greedy pass@1
    python run_demo_live.py --n-samples 5 --temperature 0.6 --ks 1 5   # pass@k

The full datasets are ~1000 problems, which is hours of generation. --limit and
--datasets cut that down to a quick smoke test of the live path first:

    python run_demo_live.py --datasets humaneval --limit 2    # does the chain work?

pass@1 at temperature 0 is deterministic. pass@k with --temperature > 0 draws
independent samples that are NOT seed-reproducible: the server contract has no
seed parameter, so sampling noise is uncontrolled here (see accuracy_eval/client.py).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict

from accuracy_eval.client import LiveInferenceServer
from accuracy_eval.datasets_loader import LOADERS, load_all, source_policy
from accuracy_eval.runner import evaluate
from accuracy_eval.sandbox import find_cpp_compiler


# Above this many rows, listing every sample buries the numbers rather than
# showing them — a full run is ~1521 lines into a Kaggle log. Summarize instead;
# the per-sample detail is in the JSONL and the plots.
_MAX_ROWS_LISTED = 50


def show(title, result):
    print(f"\n=== {title}  (config_id={result['config_id']}) ===")
    print(f"problems: {result['n_problems']}   metrics: {result['metrics']}")

    rows = result["rows"]
    if len(rows) <= _MAX_ROWS_LISTED:
        for r in rows:
            flag = "PASS" if r["passed"] else "FAIL"
            print(f"  [{flag}] {r['task_id']:<16} {r['error_type']}")
        return

    by_dataset: dict[str, list] = defaultdict(list)
    for r in rows:
        by_dataset[r["dataset"]].append(r)

    print(f"\n  {'dataset':<16} {'lang':<7} {'n':>5} {'pass@1':>7}   error types")
    for dataset, rs in by_dataset.items():
        passed = sum(1 for r in rs if r["passed"])
        errors = Counter(r["error_type"] for r in rs if not r["passed"])
        breakdown = ", ".join(f"{k}={v}" for k, v in errors.most_common()) or "-"
        print(f"  {dataset:<16} {rs[0].get('language', '?'):<7} {len(rs):>5} "
              f"{100.0 * passed / len(rs):6.1f}%   {breakdown}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Live accuracy demo against a running inference_server."
    )
    p.add_argument(
        "--base-url", default="http://127.0.0.1:8000",
        help="Inference server base URL (default: http://127.0.0.1:8000).",
    )
    p.add_argument(
        "--n-samples", type=int, default=1,
        help="Samples per problem. 1 = greedy pass@1 (default).",
    )
    p.add_argument(
        "--temperature", type=float, default=0.0,
        help="Sampling temperature. Keep 0.0 for pass@1; raise above 0 for pass@k.",
    )
    p.add_argument(
        "--ks", type=int, nargs="+", default=[1],
        help="k values for pass@k (default: 1).",
    )
    p.add_argument(
        "--out", default="results_live.jsonl",
        help="Per-problem JSONL output path (default: results_live.jsonl).",
    )
    p.add_argument(
        "--datasets", nargs="+", choices=sorted(LOADERS), metavar="NAME",
        help=f"Datasets to evaluate: {', '.join(sorted(LOADERS))} (default: all).",
    )
    p.add_argument(
        "--limit", type=int,
        help="Take only the first N problems of each dataset (default: all). "
             "First-N, not a random sample: fine for a smoke test, but do not "
             "report it as a benchmark score.",
    )
    p.add_argument(
        "--max-tokens", type=int, default=512,
        help="Generation budget per sample (default: 512). The main lever on "
             "total runtime for a full ~963-problem run.",
    )
    p.add_argument(
        "--timeout", type=float, default=10.0,
        help="Per-sample sandbox budget in seconds (default: 10). Raise it if "
             "MBPP+ shows timeouts on a slow machine: its generated harnesses "
             "are large, and a false timeout is a grading artifact of the "
             "hardware rather than a property of the model.",
    )
    p.add_argument(
        "--config-id",
        help="Label for this run, used verbatim as the result rows' config_id "
             "and hence as the plot legend (e.g. qwen2.5-coder-7b-int4). "
             "Default: derived from the server's echoed configuration, which for "
             "a Kaggle model input is a long filesystem path.",
    )
    p.add_argument(
        "--agentic", action="store_true",
        help="Agentic mode: instruct the model (via a system prompt) to test its "
             "code with execute_python / execute_cpp before answering. Requires "
             "the server to be started WITH the matching --tools (accuracy.sh's "
             "AGENTIC=1 does both). Use a distinct --config-id so it does not "
             "collide with the baseline in the plots.",
    )
    return p.parse_args()


def load_problems(names: list[str] | None, limit: int | None) -> list:
    """The selected datasets (all of them by default), each capped at `limit`."""
    if not names:
        return load_all(limit)
    problems = []
    for name in names:
        problems += LOADERS[name](limit)
    return problems


def main() -> None:
    args = parse_args()

    # Guardrails around the seed/temperature trade-off documented in client.py.
    if args.n_samples > 1 and args.temperature == 0.0:
        print("NOTE: temperature=0 is greedy, so all samples are identical and "
              "pass@k is uninformative. Pass --temperature > 0 for real pass@k.")
    if args.temperature > 0.0:
        print("NOTE: temperature > 0 samples are NOT seed-reproducible under the "
              "current server contract (no seed parameter).")
    if args.limit:
        print(f"NOTE: --limit {args.limit} takes the FIRST {args.limit} problems of each "
              "dataset. That is a smoke test of the pipeline, not a benchmark score.")

    print(f"Dataset source policy: {source_policy()} "
          f"(set $ACCURACY_DATASET_SOURCE=strict to refuse the offline fallback)")
    if args.agentic:
        print("AGENTIC mode: the model is instructed to test its code with "
              "execute_python/execute_cpp before answering. The server MUST have "
              "been started with the matching --tools, or this just runs the "
              "baseline with an unused system prompt.")

    # Datasets and the compiler are checked BEFORE waiting on the server, so a
    # misconfigured run fails in seconds instead of after a multi-minute model
    # load. Each loader prints '[loader] <name>: N problems from <source>': check
    # that source says 'huggingface', since on a fallback to the bundled offline
    # samples (3-4 rows each) a small --limit run looks identical to a real one.
    # Under the 'strict' policy that fallback raises instead.
    problems = load_problems(args.datasets, args.limit)

    # The C++ sets load LAST, so without this a full run would grade all ~963
    # Python problems first and only then hit its first C++ sample and abort.
    if any(p.language == "cpp" for p in problems) and find_cpp_compiler() is None:
        raise RuntimeError(
            "The selected datasets include C++ (MultiPL-E), but no C++ compiler "
            "is on PATH. Install g++ (`apt-get install -y g++`; preinstalled on "
            "Kaggle/Colab), or select only the Python datasets with "
            "--datasets humaneval mbpp humaneval_plus mbpp_plus"
        )

    server = LiveInferenceServer(args.base_url, config_id=args.config_id)
    server.wait_until_ready()

    result = evaluate(
        server, problems,
        n_samples=args.n_samples,
        temperature=args.temperature,
        seed=0,
        out_path=args.out,
        ks=tuple(args.ks),
        max_tokens=args.max_tokens,
        progress=True,
        timeout=args.timeout,
        agentic=args.agentic,
    )

    mode = "agentic " if args.agentic else ""
    label = (f"live {mode}pass@1" if args.n_samples == 1
             else f"live {mode}pass@k (n={args.n_samples}, T={args.temperature})")
    show(label, result)
    print(f"\nPer-problem results written to {args.out}")


if __name__ == "__main__":
    main()
