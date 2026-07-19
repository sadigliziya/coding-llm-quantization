"""Shared utilities for security-evaluation runner loops.

Kept in a separate module to avoid circular imports between
security_eval.iterative.runner and security_eval.agent.runner.
"""
from __future__ import annotations

import requests

from .client import ServerUnreachableError


def run_task_guarded(task_fn, task: dict, fallback_fields: dict) -> dict:
    """Runs task_fn(task) and returns its result. On RequestException or
    ServerUnreachableError, prints a warning and returns an error row instead
    of dropping the whole batch. fallback_fields fills runner-specific columns
    (e.g. {"passed": None}). Does NOT catch RuntimeError. A --tools mismatch
    is a misconfiguration that should abort the run, not be silently skipped."""
    try:
        return task_fn(task)
    except (requests.exceptions.RequestException, ServerUnreachableError) as exc:
        print(f"  --> SKIPPED {task['task_id']}: request failed ({exc})")
        return {
            "task_id":  task["task_id"],
            "domain":   "security",
            "category": task["category"],
            "lang":     task.get("lang", "python"),
            "error":    str(exc),
            **fallback_fields,
        }
