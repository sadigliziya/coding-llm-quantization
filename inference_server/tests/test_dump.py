"""Unit tests for the conversation/performance dumper.

These are fast and model-free: RunDumper only touches the filesystem, so they
exercise the layout, the run manifest, monotonic naming, and the best-effort
(never-raises) contract directly.
"""

from __future__ import annotations

import json
from pathlib import Path

from inference_server.config import ModelConfig
from inference_server.dump import RunDumper


def _config() -> ModelConfig:
    return ModelConfig(model_id="dummy/model", device="cpu", device_map="single")


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_create_writes_run_manifest(tmp_path: Path) -> None:
    dumper = RunDumper.create(_config(), dump_dir=tmp_path)

    run_dirs = list(tmp_path.iterdir())
    assert len(run_dirs) == 1  # exactly one per-run directory
    run_dir = run_dirs[0]
    assert run_dir.name.startswith("run_")

    manifest = _read(run_dir / "run.json")
    assert manifest["run_id"] == run_dir.name
    assert manifest["started_at"]
    assert manifest["configuration"]["model_id"] == "dummy/model"


def test_record_writes_one_file_per_call_with_monotonic_names(tmp_path: Path) -> None:
    dumper = RunDumper.create(_config(), dump_dir=tmp_path)
    run_dir = next(tmp_path.iterdir())

    for i in range(3):
        dumper.record(
            request={"prompt": f"p{i}", "system_prompt": None,
                     "generation_params": {"max_new_tokens": 8}},
            configuration={"model_id": "dummy/model"},
            conversation=[{"role": "user", "content": f"p{i}"},
                          {"role": "assistant", "content": "ok"}],
            performance={"output_tokens": i, "peak_gpu_memory_mb": 0.0},
        )

    records = sorted(run_dir.glob("[0-9]*.json"))
    assert [p.name for p in records] == ["00001.json", "00002.json", "00003.json"]

    first = _read(records[0])
    assert first["index"] == 1
    assert first["timestamp"]
    assert first["request"]["prompt"] == "p0"
    assert first["conversation"][0]["role"] == "user"
    assert first["performance"]["output_tokens"] == 0


def test_record_is_best_effort_and_never_raises(tmp_path: Path) -> None:
    """A record that can't be serialised is logged and swallowed, not raised."""
    dumper = RunDumper.create(_config(), dump_dir=tmp_path)

    class Unserialisable:
        pass

    # default=str in the writer keeps even this from raising; the guarantee is
    # simply that record() returns normally regardless of payload contents.
    dumper.record(
        request={"prompt": "p", "system_prompt": None, "generation_params": {}},
        configuration={},
        conversation=[{"role": "user", "content": Unserialisable()}],
        performance={},
    )
