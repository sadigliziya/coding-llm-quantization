"""
Demo client for the security evaluation pipeline - analogous to
inference_server/demo/agent_demo_client.py, but for our generate -> check ->
repair loop instead of tool-calling.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from security_eval.client import wait_until_server_ready  # noqa: E402
from security_eval.iterative.runner import run_single_security_task  # noqa: E402
from security_eval.iterative.tasks import SECURITY_TASKS  # noqa: E402


def main() -> None:
    wait_until_server_ready()

    task = SECURITY_TASKS[0]
    result = run_single_security_task(task)

    print("\n=== SUMMARY ===")
    print(f"Task:            {task['task_id']} ({task['category']})")
    print(f"Initial passed:  {result['initial_passed']}  ({result['initial_num_findings']} findings)")
    print(f"Final passed:    {result['final_passed']}  ({result['final_num_findings']} findings)")
    print(f"Repair attempts: {result['repair_attempts']}")
    print(f"Improved:        {result['improved']}")


if __name__ == "__main__":
    main()
