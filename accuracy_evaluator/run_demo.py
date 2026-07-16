"""
End-to-end demo. No live model needed — runs the whole accuracy pipeline against
the MockInferenceServer in three modes to prove:
  - oracle -> pass@1 == 1.0  (pipeline correctly recognizes correct code)
  - buggy  -> failures registered as wrong_answer / runtime_error
  - empty  -> failures registered as no_code

Run:  python run_demo.py

Pinned to the bundled offline sample datasets (14 problems), which is what this
demo has always been about: proving the taxonomy end-to-end with no network and
no model, in seconds. Without the pin it silently becomes a ~1500-problem,
multi-minute run the moment `datasets` happens to be installed. Set
ACCURACY_DATASET_SOURCE explicitly to override; the real benchmark run is
run_demo_live.py / accuracy.sh.

Python datasets only: all three mock modes replay `canonical_solution`, and the
C++ benchmarks (MultiPL-E) ship no reference solution to replay. The C++ path is
covered by the test suite and by a live run.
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
