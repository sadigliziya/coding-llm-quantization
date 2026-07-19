"""Flatten inference-server dump records into one metrics table.

Input layout (produced by inference_server/plots/download_kaggle_outputs.py):

    <outputs_dir>/<kernel-slug>/v<NNN>/run_<timestamp>/
        run.json        # ModelConfig + run metadata
        00001.json      # one record per /generate call, with a "performance" dict
        ...

Every record becomes one CSV row carrying its provenance (kernel, notebook
version, run id, record index) plus the launch configuration and every scalar
performance metric, so downstream plotting/slicing never has to re-open the
JSON files.
"""

import argparse
import csv
import json
import re
from pathlib import Path

# Scalar performance fields, in column order. per_call is intentionally not
# flattened (variable length); model_calls/tool_calls summarise it.
PERF_FIELDS = [
    "total_generation_time_s",
    "output_tokens",
    "tokens_per_second",
    "input_tokens",
    "total_input_tokens",
    "model_calls",
    "tool_calls",
    "forced_final_answer",
    "final_answer_truncated",
    "peak_gpu_memory_mb",
]


def model_label(config: dict) -> str:
    """A short human label, e.g. '7B int4', from the model path + quantization.

    Kaggle model paths end like .../transformers/7b-instruct-gptq-int4/1; the
    full-precision variant has no -gptq-intN suffix and no quantization dict.
    """
    model_id = config.get("model_id", "")
    size = "?"
    m = re.search(r"(\d+(?:\.\d+)?)b", model_id.lower())
    if m:
        size = f"{m.group(1).upper()}B"
    quant = config.get("quantization")
    precision = f"int{quant['bits']}" if quant else "fp16"
    return f"{size} {precision}"


def classify_experiment(record: dict) -> str:
    """'accuracy' or 'security', from the tools config and the prompt family.

    The two evaluations were run through the same notebooks, so the launch
    config alone is ambiguous for no-tools runs; the prompt prefix separates
    them. Accuracy prompts are 'Complete the following ... function' /
    'You are an expert ... programmer'; everything else (Write a function
    that ..., Here is a function ..., security-conscious developer ...) is
    the security evaluation.
    """
    tools = record.get("configuration", {}).get("tools") or []
    if any(t.startswith("execute_") for t in tools):
        return "accuracy"
    if any("security" in t for t in tools):
        return "security"
    prompt = (record.get("request", {}).get("prompt") or "").lstrip()
    if prompt.startswith(("Complete the following", "You are an expert")):
        return "accuracy"
    return "security"


def iter_rows(outputs_dir: Path):
    for run_json in sorted(outputs_dir.glob("*/v*/run_*/run.json")):
        run_dir = run_json.parent
        run_meta = json.loads(run_json.read_text())
        config = run_meta.get("configuration", {})
        base = {
            "kernel": run_dir.parts[-3],
            "notebook_version": int(run_dir.parts[-2].lstrip("v")),
            "run_id": run_meta.get("run_id", run_dir.name),
            "model": model_label(config),
            "model_id": config.get("model_id", ""),
            "quant_bits": (config.get("quantization") or {}).get("bits", ""),
            "device_map": config.get("device_map", ""),
            "tools": ",".join(config.get("tools", [])),
        }
        for record_file in sorted(run_dir.glob("[0-9]*.json")):
            record = json.loads(record_file.read_text())
            perf = record.get("performance", {})
            row = dict(base)
            row["experiment"] = classify_experiment(record)
            row["agentic"] = bool(record.get("configuration", {}).get("tools"))
            row["record_index"] = record.get("index")
            row["timestamp"] = record.get("timestamp", "")
            for f in PERF_FIELDS:
                row[f] = perf.get(f, "")
            yield row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outputs_dir", type=Path,
                        help="directory produced by download_kaggle_outputs.py")
    parser.add_argument("-o", "--out", type=Path, default=Path("metrics.csv"))
    args = parser.parse_args()

    rows = list(iter_rows(args.outputs_dir))
    if not rows:
        raise SystemExit(f"no dump records found under {args.outputs_dir}")
    fieldnames = list(rows[0].keys())
    with args.out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    models = sorted({r["model"] for r in rows})
    print(f"wrote {len(rows)} records from "
          f"{len({(r['kernel'], r['notebook_version']) for r in rows})} notebook versions "
          f"to {args.out}")
    print("models:", ", ".join(models))


if __name__ == "__main__":
    main()
