"""
End-to-end demo. No live model needed — runs the whole accuracy pipeline against
the MockInferenceServer in three modes to prove:
  - oracle -> pass@1 == 1.0  (pipeline correctly recognizes correct code)
  - buggy  -> failures registered as wrong_answer / runtime_error
  - empty  -> failures registered as no_code

Run:  python run_demo.py
"""
from accuracy_eval.datasets_loader import load_all
from accuracy_eval.mock_server import MockInferenceServer
from accuracy_eval.runner import evaluate


def show(title, result):
    print(f"\n=== {title}  (config_id={result['config_id']}) ===")
    print(f"problems: {result['n_problems']}   metrics: {result['metrics']}")
    for r in result["rows"]:
        flag = "PASS" if r["passed"] else "FAIL"
        print(f"  [{flag}] {r['task_id']:<16} {r['error_type']}")


def main():
    problems = load_all()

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
