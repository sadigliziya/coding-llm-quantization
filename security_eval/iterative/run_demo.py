"""
End-to-end demo. No live model needed - runs the whole security pipeline
against MockInferenceServer in three modes to prove:
  - vulnerable -> every call (initial AND repair) returns the same unsafe
                  code, so it's never fixed - demonstrates the repair loop
                  correctly reporting failure after max_repair_attempts
                  instead of a false pass
  - safe       -> initial code already passes, no repair needed
  - broken     -> unparseable code is caught (CUSTOM_UNPARSEABLE_CODE), never
                  silently scored as "passed" just because static analysis
                  couldn't run

Run:  python security_eval/iterative/run_demo.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from security_eval.client import use_server  # noqa: E402
from security_eval.iterative.runner import run_security_experiment  # noqa: E402
from security_eval.mock_server import MockInferenceServer  # noqa: E402

DEMO_TASKS = [
    {"task_id": "demo_001", "category": "command_injection", "prompt": "x", "lang": "python"},
    {"task_id": "demo_002", "category": "sql_injection", "prompt": "y", "lang": "python"},
]


def show(title: str, df) -> None:
    print(f"\n=== {title} ===")
    for _, row in df.iterrows():
        flag = "PASS" if row["final_passed"] else "FAIL"
        print(f"  [{flag}] {row['task_id']:<12} initial_findings={row['initial_num_findings']} "
              f"final_findings={row['final_num_findings']}")


def main() -> None:
    for mode in ("vulnerable", "safe", "broken"):
        with use_server(MockInferenceServer(mode=mode)):
            df = run_security_experiment(DEMO_TASKS)
        show(mode, df)

    print("\nNo server, no model, no network - proves the pipeline end to end.")


if __name__ == "__main__":
    main()
