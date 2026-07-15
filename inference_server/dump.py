"""Persist every /generate exchange to disk for offline analysis.

The study's whole point is comparing conversations and performance across model
configurations, so each request is written out as a self-contained JSON record.
Records are grouped under a per-run directory (one directory per server process)
so a sweep that restarts the server per configuration keeps its runs separate.

Layout::

    <dump_dir>/<run_id>/
        run.json          # the fixed ModelConfig + run metadata, written once
        00001.json        # request 1: request, configuration, conversation, performance
        00002.json
        ...

Design choices:
  * one file per request (not one appended log) so a crash mid-sweep never
    corrupts earlier records and concurrent-ish writes can't interleave;
  * dumping is best-effort — a write failure is logged and swallowed so it can
    never take down a request whose generation already succeeded.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

from .config import ModelConfig

logger = logging.getLogger(__name__)

# Where runs land unless overridden. A directory inside the package so, as the
# task asks, dumps live "in the inference-server directory" regardless of the
# process's working directory (which differs on Kaggle).
DEFAULT_DUMP_DIR = Path(__file__).resolve().parent / "dumps"


class RunDumper:
    """Writes one JSON record per /generate call under a per-run directory.

    A single instance is created at server startup and shared across requests.
    ``record`` is thread-safe: an internal lock serialises the monotonic counter
    and the (fast) file writes, so it is safe to call from FastAPI's threadpool.
    """

    def __init__(self, run_dir: Path, config: ModelConfig) -> None:
        self._run_dir = run_dir
        self._lock = threading.Lock()
        self._index = 0
        # Write the run manifest up front so even a run that then produces no
        # records still records what was launched.
        self._write_json(
            self._run_dir / "run.json",
            {
                "run_id": run_dir.name,
                "started_at": _timestamp(),
                "configuration": config.model_dump(),
            },
        )

    @classmethod
    def create(
        cls, config: ModelConfig, dump_dir: Optional[Path] = None
    ) -> "RunDumper":
        """Build a dumper rooted at ``dump_dir``/<run_id> for this process.

        ``run_id`` is the server-start timestamp, so each server process gets its
        own directory and per-configuration sweep runs stay separated.
        """
        base = Path(dump_dir) if dump_dir is not None else DEFAULT_DUMP_DIR
        run_dir = base / f"run_{_timestamp()}"
        run_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Dumping conversations and performance to %s", run_dir)
        return cls(run_dir, config)

    def record(
        self,
        *,
        request: Dict[str, Any],
        configuration: Dict[str, Any],
        conversation: list,
        performance: Dict[str, Any],
    ) -> None:
        """Persist one exchange. Never raises: failures are logged and swallowed
        so a dump problem can't fail a request that already generated a reply."""
        try:
            with self._lock:
                self._index += 1
                path = self._run_dir / f"{self._index:05d}.json"
                payload = {
                    "index": self._index,
                    "timestamp": _timestamp(),
                    "request": request,
                    "configuration": configuration,
                    "conversation": conversation,
                    "performance": performance,
                }
                self._write_json(path, payload)
        except Exception:  # noqa: BLE001 - dumping is best-effort, never fatal
            logger.exception("Failed to dump conversation record")

    @staticmethod
    def _write_json(path: Path, payload: Dict[str, Any]) -> None:
        # ensure_ascii=False keeps non-ASCII source/code in conversations
        # readable rather than \uXXXX-escaped.
        path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )


def _timestamp() -> str:
    """A filesystem- and sort-friendly timestamp, e.g. ``20260715_143001_123``."""
    return time.strftime("%Y%m%d_%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}"
