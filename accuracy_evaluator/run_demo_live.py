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

pass@1 at temperature 0 is deterministic. pass@k with --temperature > 0 draws
independent samples that are NOT seed-reproducible: the server contract has no
seed parameter, so sampling noise is uncontrolled here (see accuracy_eval/client.py).
"""
from __future__ import annotations

import argparse

from accuracy_eval.client import LiveInferenceServer
from accuracy_eval.datasets_loader import load_all
from accuracy_eval.runner import evaluate


def show(title, result):
    print(f"\n=== {title}  (config_id={result['config_id']}) ===")
    print(f"problems: {result['n_problems']}   metrics: {result['metrics']}")
    for r in result["rows"]:
        flag = "PASS" if r["passed"] else "FAIL"
        print(f"  [{flag}] {r['task_id']:<16} {r['error_type']}")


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
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # Guardrails around the seed/temperature trade-off documented in client.py.
    if args.n_samples > 1 and args.temperature == 0.0:
        print("NOTE: temperature=0 is greedy, so all samples are identical and "
              "pass@k is uninformative. Pass --temperature > 0 for real pass@k.")
    if args.temperature > 0.0:
        print("NOTE: temperature > 0 samples are NOT seed-reproducible under the "
              "current server contract (no seed parameter).")

    server = LiveInferenceServer(args.base_url)
    server.wait_until_ready()

    problems = load_all()
    result = evaluate(
        server, problems,
        n_samples=args.n_samples,
        temperature=args.temperature,
        seed=0,
        out_path=args.out,
        ks=tuple(args.ks),
    )

    label = ("live pass@1" if args.n_samples == 1
             else f"live pass@k (n={args.n_samples}, T={args.temperature})")
    show(label, result)
    print(f"\nPer-problem results written to {args.out}")


if __name__ == "__main__":
    main()
