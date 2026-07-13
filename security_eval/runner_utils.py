"""Shared utilities for security-evaluation runner loops.

Kept in a separate module to avoid circular imports between
security_eval.iterative.runner and security_eval.agent.runner.
"""
from __future__ import annotations

import requests

from .client import ServerUnreachableError


def run_task_guarded(task_fn, task: dict, fallback_fields: dict) -> dict:
    """Run *task_fn(task)* and return its result dict. On a
    RequestException (timeout) or ServerUnreachableError (connection
    refused), prints a one-line warning and returns an error row instead -
    so one bad request doesn't drop the whole batch or shift its row count.
    *fallback_fields* fills in the runner-specific columns the error row
    still needs (e.g. ``{"passed": None}``). Deliberately does NOT catch
    plain RuntimeError - a --tools mismatch (see client.py) is a
    misconfiguration that should abort the whole run, not get silently
    skipped task by task."""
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
