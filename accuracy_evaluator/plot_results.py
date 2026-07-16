"""
Standalone plotting for accuracy-evaluator results. Reads the per-problem JSONL
files that `run_demo.py` / `run_demo_live.py` already write (via runner.evaluate)
and renders two figures. It never touches the evaluator, the result schema, or
the demos — it only *reads* result files.

Two plots:
  1. error_type_breakdown.png — for each config_id, the % of evaluated samples in
     each error_type, stacked to 100%. Shows HOW a config fails, not just how often.
  2. pass_at_1_by_dataset.png — pass@1 = mean(passed) per (dataset, config_id),
     grouped bars. Shows accuracy per benchmark, incl. the HumanEval -> HumanEval+
     hardening effect.

Usage (one or more result files; rows are grouped by their existing config_id):

    python plot_results.py results_live.jsonl
    python plot_results.py results_oracle.jsonl results_buggy.jsonl results_empty.jsonl
    python plot_results.py results_*.jsonl --outdir plots

    # Python and C++ plotted separately, into <outdir>/python/ and <outdir>/cpp/
    python plot_results.py results_live.jsonl --outdir plots --by-language

--by-language keeps the two languages apart because they answer different
questions: mixing a C++ bar in beside the Python ones invites reading a
language gap as a quantization effect. It also keeps the error taxonomy honest,
since `syntax_error` means "failed to compile" in C++ and "failed to parse" in
Python.

Only dependency beyond the standard library is matplotlib (already required by
this project); aggregation uses json + collections, so pandas is not needed.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # file output only; never opens an interactive window
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

# Fields every result row must carry (a subset of ResultRow) for these plots.
REQUIRED_FIELDS = ("config_id", "dataset", "passed", "error_type")

# Canonical error taxonomy order + stable colors, so stacked segments read the
# same across runs. `passed` is green; failure modes get distinct hues. Any
# error_type not listed here falls back to matplotlib's default color cycle.
ERROR_ORDER = ["passed", "no_code", "wrong_answer", "syntax_error", "runtime_error", "timeout"]
ERROR_COLORS = {
    "passed":        "#2f7d5b",  # green
    "no_code":       "#8b95a7",  # grey
    "wrong_answer":  "#d98c2b",  # amber
    "syntax_error":  "#8e44ad",  # purple
    "runtime_error": "#b6402f",  # red
    "timeout":       "#2c6e9c",  # blue
}

# Preferred dataset order; present datasets outside this list are appended sorted.
DATASET_ORDER = ["humaneval", "humaneval_plus", "mbpp", "mbpp_plus",
                 "humaneval_cpp", "mbpp_cpp"]

# Order languages are emitted in, so folders and logs read consistently.
LANGUAGE_ORDER = ["python", "cpp"]


def language_of(row: dict) -> str:
    """The row's language.

    `language` is written by runner.ResultRow, but result files produced before
    it existed do not carry it — fall back to the dataset name so old JSONL
    still plots instead of erroring or collapsing into one bucket.
    """
    language = row.get("language")
    if language:
        return language
    return "cpp" if str(row.get("dataset", "")).endswith("_cpp") else "python"


def group_by_language(rows: list[dict]) -> dict[str, list[dict]]:
    """rows split per language, in LANGUAGE_ORDER (unknown languages appended)."""
    grouped: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        grouped[language_of(r)].append(r)
    ordered = [l for l in LANGUAGE_ORDER if l in grouped] + \
              sorted(l for l in grouped if l not in LANGUAGE_ORDER)
    return {l: grouped[l] for l in ordered}


def fail(message: str) -> "None":
    """Print a clear error and exit non-zero."""
    print(f"error: {message}", file=sys.stderr)
    raise SystemExit(1)


def load_rows(paths: list[str]) -> list[dict]:
    """Read and validate every JSONL result file. Fails clearly on a missing
    file, an empty file, malformed JSON, or a row missing required fields."""
    rows: list[dict] = []
    for path in paths:
        p = Path(path)
        if not p.exists():
            fail(f"result file not found: {path}")
        if not p.is_file():
            fail(f"not a file: {path}")

        file_rows: list[dict] = []
        with p.open(encoding="utf-8") as handle:
            for lineno, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    fail(f"{path} line {lineno}: malformed JSON ({exc.msg})")
                missing = [f for f in REQUIRED_FIELDS if f not in obj]
                if missing:
                    fail(f"{path} line {lineno}: row missing field(s): {', '.join(missing)}")
                file_rows.append(obj)

        if not file_rows:
            fail(f"result file is empty (no result rows): {path}")
        rows.extend(file_rows)

    if not rows:
        fail("no result rows found in the given file(s)")
    return rows


def _ordered_configs(rows: list[dict]) -> list[str]:
    """config_ids in first-seen order, so the caller's file order is honored."""
    seen: dict[str, None] = {}
    for r in rows:
        seen.setdefault(r["config_id"], None)
    return list(seen)


def _text_color_for(bg: str) -> str:
    """Black or white label text, whichever is legible on the segment color."""
    r, g, b = mcolors.to_rgb(bg)
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    return "white" if luminance < 0.6 else "#222222"


def plot_error_types(rows: list[dict], outdir: Path) -> Path:
    """Plot 1: stacked % of samples per error_type, one bar per config_id."""
    configs = _ordered_configs(rows)
    counts: dict[str, Counter] = {c: Counter() for c in configs}
    for r in rows:
        counts[r["config_id"]][r["error_type"]] += 1

    present = set()
    for c in configs:
        present.update(counts[c])
    ordered_types = [t for t in ERROR_ORDER if t in present] + sorted(present - set(ERROR_ORDER))

    # Colors: fixed for known types, default cycle for any unknown ones.
    fallback = iter(plt.rcParams["axes.prop_cycle"].by_key()["color"])
    color = {t: ERROR_COLORS.get(t) or next(fallback) for t in ordered_types}

    fig, ax = plt.subplots(figsize=(max(6, 1.7 * len(configs) + 3), 5.5))
    x = range(len(configs))
    totals = [sum(counts[c].values()) for c in configs]
    bottoms = [0.0] * len(configs)

    for etype in ordered_types:
        heights = [100.0 * counts[c][etype] / totals[i] for i, c in enumerate(configs)]
        ax.bar(x, heights, bottom=bottoms, label=etype, color=color[etype], width=0.6)
        for i, (h, b) in enumerate(zip(heights, bottoms)):
            if h >= 4:  # skip labels on slivers to avoid clutter
                ax.text(i, b + h / 2, f"{h:.0f}%", ha="center", va="center",
                        fontsize=8, color=_text_color_for(color[etype]))
        bottoms = [b + h for b, h in zip(bottoms, heights)]

    ax.set_title("Error-type breakdown by configuration", fontsize=13, weight="bold")
    ax.set_xlabel("config_id")
    ax.set_ylabel("Share of evaluated samples (%)")
    ax.set_xticks(list(x))
    ax.set_xticklabels(configs, rotation=15, ha="right")
    ax.set_ylim(0, 100)
    ax.margins(x=0.02)
    # n= annotation under each bar so the reader knows the sample size.
    for i, c in enumerate(configs):
        ax.text(i, -6, f"n={totals[i]}", ha="center", va="top", fontsize=8, color="#555555")
    ax.legend(title="error_type", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)

    out = outdir / "error_type_breakdown.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_pass_at_1(rows: list[dict], outdir: Path) -> Path:
    """Plot 2: pass@1 = mean(passed) per (dataset, config_id), grouped bars."""
    configs = _ordered_configs(rows)

    # (config, dataset) -> [n_passed, n_total]
    tally: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    seen_datasets: dict[str, None] = {}
    for r in rows:
        key = (r["config_id"], r["dataset"])
        tally[key][1] += 1
        if r["passed"]:
            tally[key][0] += 1
        seen_datasets.setdefault(r["dataset"], None)

    datasets = ([d for d in DATASET_ORDER if d in seen_datasets]
                + sorted(d for d in seen_datasets if d not in DATASET_ORDER))

    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    fig, ax = plt.subplots(figsize=(max(6, 1.5 * len(datasets) + 3), 5.5))
    n = len(configs)
    total_width = 0.8
    bar_width = total_width / n

    for i, c in enumerate(configs):
        centers = []
        heights = []
        for j, d in enumerate(datasets):
            passed, total = tally.get((c, d), [0, 0])
            offset = (i - (n - 1) / 2) * bar_width
            pos = j + offset
            centers.append(pos)
            heights.append(100.0 * passed / total if total else float("nan"))
        ax.bar(centers, heights, width=bar_width * 0.95,
               label=c, color=colors[i % len(colors)])
        for pos, h in zip(centers, heights):
            if h == h:  # not NaN
                ax.text(pos, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=8)

    ax.set_title("pass@1 by dataset and configuration", fontsize=13, weight="bold")
    ax.set_xlabel("dataset")
    ax.set_ylabel("pass@1  =  mean(passed)  (%)")
    ax.set_xticks(range(len(datasets)))
    ax.set_xticklabels(datasets, rotation=15, ha="right")
    ax.set_ylim(0, 105)
    ax.legend(title="config_id", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)

    out = outdir / "pass_at_1_by_dataset.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot accuracy-evaluator results from one or more JSONL files.",
    )
    parser.add_argument(
        "paths", nargs="+",
        help="One or more result JSONL files (rows are grouped by their config_id).",
    )
    parser.add_argument(
        "--outdir", default=".",
        help="Directory to write the PNG files into (default: current directory).",
    )
    parser.add_argument(
        "--by-language", action="store_true",
        help="Plot each language separately, into <outdir>/<language>/ "
             "(e.g. plots/python/, plots/cpp/) instead of one mixed set.",
    )
    return parser.parse_args()


def _render(rows: list[dict], outdir: Path, label: str = "") -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    configs = _ordered_configs(rows)
    where = f"[{label}] " if label else ""
    print(f"{where}{len(rows)} rows across {len(configs)} config(s): {', '.join(configs)}")
    for out in (plot_error_types(rows, outdir), plot_pass_at_1(rows, outdir)):
        print(f"{where}Wrote {out}")


def main() -> None:
    args = parse_args()
    rows = load_rows(args.paths)
    outdir = Path(args.outdir)

    if not args.by_language:
        print(f"Loaded {len(rows)} rows")
        _render(rows, outdir)
        return

    grouped = group_by_language(rows)
    print(f"Loaded {len(rows)} rows across {len(grouped)} language(s): {', '.join(grouped)}")
    for language, language_rows in grouped.items():
        _render(language_rows, outdir / language, label=language)


if __name__ == "__main__":
    main()
