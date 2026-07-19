"""Plots comparing inference-server performance across model configurations.

Reads the flat metrics.csv produced by extract_metrics.py and writes one PNG +
PDF per figure into the output directory:

    throughput.{png,pdf}       tokens/second distribution per model config
    gpu_memory.{png,pdf}       peak GPU memory per model config
    time_vs_tokens.{png,pdf}   generation time vs. output tokens (slope = speed)
    agent_loop.{png,pdf}       model calls / tool calls / non-convergence per config
                               (security experiment only -- the one agentic
                               workload every config ran, so configs compare
                               like for like)
    tradeoff.{png,pdf}         throughput vs. memory map, one point per config

Model configs keep a fixed color across every figure (color follows the
entity). Values are labeled directly on the marks, so the low-contrast hues
remain readable.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Fixed model order (small/most-quantized -> large) and the categorical theme
# in its validated slot order: blue, aqua, yellow, green.
MODEL_ORDER = ["7B int4", "7B int8", "7B fp16", "32B int4"]
PALETTE = ["#2a78d6", "#1baf7a", "#eda100", "#008300"]

# Print-friendly styling for the LaTeX report: pure white background (no
# visible surface box on a white page) and dark axis text/labels.
SURFACE = "#ffffff"
INK = "#000000"
INK_2 = "#222222"
MUTED = "#333333"
GRID = "#d9d9d9"
BASELINE = "#888888"

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "font.family": "sans-serif",
    "text.color": INK,
    "axes.edgecolor": BASELINE,
    "axes.labelcolor": INK_2,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "font.size": 11,
})


def style_axes(ax, x_grid=False):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x" if x_grid else "y")
    ax.grid(False, axis="y" if x_grid else "x")


def order_present(df):
    """MODEL_ORDER restricted to configs actually in the data, plus extras."""
    present = list(dict.fromkeys(df["model"]))
    ordered = [m for m in MODEL_ORDER if m in present]
    return ordered + [m for m in present if m not in ordered]


def colors_for(models):
    return {m: PALETTE[i % len(PALETTE)] for i, m in enumerate(
        [m for m in MODEL_ORDER if m in models] + [m for m in models if m not in MODEL_ORDER])}


def save(fig, outdir, name):
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  {name}.png / .pdf")


def plot_throughput(df, outdir):
    models = order_present(df)
    cmap = colors_for(models)
    fig, ax = plt.subplots(figsize=(7, 4))
    data = [df.loc[df["model"] == m, "tokens_per_second"].dropna() for m in models]
    boxes = ax.boxplot(
        data, vert=False, patch_artist=True, widths=0.55, showfliers=False,
        medianprops={"color": INK, "linewidth": 1.4},
        whiskerprops={"color": BASELINE}, capprops={"color": BASELINE},
    )
    for patch, m in zip(boxes["boxes"], models):
        patch.set_facecolor(cmap[m])
        patch.set_edgecolor(SURFACE)
        patch.set_alpha(0.9)
    for i, (m, vals) in enumerate(zip(models, data), start=1):
        med = vals.median()
        ax.annotate(f"{med:.1f}", (med, i + 0.38), ha="center", fontsize=10,
                    color=INK, fontweight="bold")
        ax.annotate(f"n={len(vals)}", (ax.get_xlim()[1], i), ha="left",
                    fontsize=9, color=MUTED, annotation_clip=False)
    ax.set_yticklabels(models)
    ax.set_xlabel("output tokens per second")
    style_axes(ax, x_grid=True)
    save(fig, outdir, "throughput")


def plot_gpu_memory(df, outdir):
    models = order_present(df)
    cmap = colors_for(models)
    # Median of per-request peaks: the typical steady-state footprint. The max
    # is dominated by single long-context outlier requests and reorders the
    # configs misleadingly.
    peak = df.groupby("model")["peak_gpu_memory_mb"].median().reindex(models) / 1024
    fig, ax = plt.subplots(figsize=(7, 3.8))
    bars = ax.barh(range(len(models)), peak.values, height=0.55,
                   color=[cmap[m] for m in models])
    for bar in bars:
        bar.set_edgecolor(SURFACE)
    for i, v in enumerate(peak.values):
        ax.annotate(f"{v:.1f} GB", (v, i), xytext=(6, 0),
                    textcoords="offset points", va="center",
                    color=INK, fontsize=10, fontweight="bold")
    ax.set_yticks(range(len(models)), models)
    ax.invert_yaxis()
    ax.set_xlabel("peak GPU memory (GB, median over requests)")
    ax.set_xlim(0, peak.max() * 1.15)
    style_axes(ax, x_grid=True)
    save(fig, outdir, "gpu_memory")


def plot_time_vs_tokens(df, outdir):
    models = order_present(df)
    cmap = colors_for(models)
    fig, ax = plt.subplots(figsize=(7, 4.6))
    for m in models:
        sub = df[df["model"] == m]
        ax.scatter(sub["output_tokens"], sub["total_generation_time_s"],
                   s=22, color=cmap[m], alpha=0.55, edgecolors="none", label=m)
    ax.set_xlabel("output tokens (per request)")
    ax.set_ylabel("total generation time (s)")
    leg = ax.legend(frameon=False, title="model", loc="upper left",
                    labelcolor=INK, fontsize=10)
    leg.get_title().set_color(INK_2)
    style_axes(ax)
    save(fig, outdir, "time_vs_tokens")


def plot_agent_loop(df, outdir):
    # Security runs only: the sole agentic workload all configs ran. Pooling
    # experiments would compare e.g. 32B (security-only agentic records)
    # against 7B configs dominated by the agentic accuracy sweep.
    agent = df[(df["tools"].fillna("") != "") & (df["experiment"] == "security")]
    if agent.empty:
        print("  (no agentic security runs, skipping agent_loop)")
        return
    models = order_present(agent)
    cmap = colors_for(models)
    # No forced-final-answer panel: the rate is 0 for every config (no request
    # ever exhausted max_tool_iterations) -- state that in the caption instead.
    stats = agent.groupby("model").agg(
        model_calls=("model_calls", "mean"),
        tool_calls=("tool_calls", "mean"),
    ).reindex(models)
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.6), sharey=True)
    panels = [
        ("model_calls", "model calls / request", "{:.2f}", None),
        ("tool_calls", "tool calls / request", "{:.2f}", None),
    ]
    for ax, (col, label, fmt, min_xlim) in zip(axes, panels):
        vals = stats[col].values.astype(float)
        bars = ax.barh(range(len(models)), vals, height=0.55,
                       color=[cmap[m] for m in models])
        for bar in bars:
            bar.set_edgecolor(SURFACE)
        for i, v in enumerate(vals):
            ax.annotate(fmt.format(v), (v, i), xytext=(5, 0),
                        textcoords="offset points", va="center",
                        color=INK, fontsize=9.5, fontweight="bold")
        ax.set_xlim(0, max(vals.max() * 1.25, min_xlim or vals.max() * 1.25, 0.01))
        if fmt.endswith("%}"):
            ax.xaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(xmax=1, decimals=0))
        ax.set_xlabel(label, fontsize=10)
        style_axes(ax, x_grid=True)
    axes[0].set_yticks(range(len(models)), models)
    axes[0].invert_yaxis()
    counts = agent.groupby("model").size().reindex(models)
    axes[0].set_yticklabels([f"{m}  (n={counts[m]})" for m in models], fontsize=10)
    fig.tight_layout()
    save(fig, outdir, "agent_loop")


def plot_tradeoff(df, outdir):
    """Throughput vs. memory, one point per config: the 'which config wins'
    figure. Up and to the left dominates; IQR whiskers show throughput spread."""
    models = order_present(df)
    cmap = colors_for(models)
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    for m in models:
        sub = df[df["model"] == m]
        mem = sub["peak_gpu_memory_mb"].median() / 1024
        tps = sub["tokens_per_second"]
        ax.plot([mem, mem], [tps.quantile(0.25), tps.quantile(0.75)],
                color=cmap[m], linewidth=2, alpha=0.5, solid_capstyle="round")
        ax.scatter([mem], [tps.median()], s=90, color=cmap[m], zorder=3,
                   edgecolors=SURFACE, linewidths=1.5)
        ax.annotate(m, (mem, tps.median()), xytext=(10, 4),
                    textcoords="offset points", color=INK, fontsize=11,
                    fontweight="bold")
    ax.set_xlabel("peak GPU memory (GB, median over requests)")
    ax.set_ylabel("output tokens per second (median, IQR)")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    style_axes(ax)
    ax.grid(True, axis="x")
    save(fig, outdir, "tradeoff")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics_csv", type=Path)
    parser.add_argument("-o", "--outdir", type=Path, default=Path("plots"))
    args = parser.parse_args()

    df = pd.read_csv(args.metrics_csv)
    df["forced_final_answer"] = df["forced_final_answer"].astype(bool)
    args.outdir.mkdir(parents=True, exist_ok=True)
    print(f"{len(df)} records, models: {sorted(df['model'].unique())}")
    plot_throughput(df, args.outdir)
    plot_gpu_memory(df, args.outdir)
    plot_time_vs_tokens(df, args.outdir)
    plot_agent_loop(df, args.outdir)
    plot_tradeoff(df, args.outdir)


if __name__ == "__main__":
    main()
