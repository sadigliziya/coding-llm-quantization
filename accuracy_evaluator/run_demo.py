"""
Offline demo: runs the pipeline against the mock server in three modes, so
you can check the whole thing works without a model.

  oracle -> pass@1 should be 1.0
  buggy  -> wrong_answer / runtime_error
  empty  -> no_code

Run:  python run_demo.py

Uses the bundled samples (14 problems) so it finishes in seconds, and only the
Python sets, since the mock replays canonical solutions and MultiPL-E has none.
"""
import os

os.environ.setdefault("ACCURACY_DATASET_SOURCE", "offline")

from accuracy_eval.datasets_loader import LOADERS, PYTHON_LOADERS  # noqa: E402
from accuracy_eval.mock_server import MockInferenceServer  # noqa: E402
from accuracy_eval.runner import evaluate  # noqa: E402


def show(title, result):
    print(f"\n=== {title}  (config_id={result['config_id']}) ===")
    print(f"problems: {result['n_problems']}   metrics: {result['metrics']}")
    for r in result["rows"]:
        flag = "PASS" if r["passed"] else "FAIL"
        print(f"  [{flag}] {r['task_id']:<16} {r['error_type']}")


def main():
    problems = [p for name in PYTHON_LOADERS for p in LOADERS[name]()]

    for mode in ("oracle", "buggy", "empty"):
        server = MockInferenceServer(problems, mode=mode, config_id=f"mock-{mode}")
        result = evaluate(
            server, problems,
            n_samples=1, temperature=0.0, seed=0,
            out_path=f"results_{mode}.jsonl",
            ks=(1,),
        )
        show(mode, result)

    print("\nPer-problem results written to results_<mode>.jsonl")


if __name__ == "__main__":
    main()
