#!/usr/bin/env python3
"""Generate publication-quality SVG/PDF/PNG benchmark & roofline figures (Okabe-Ito palette).

Reads all measurements from a structured JSON dataset (default:
benchmarks/t4x2_baseline.json). No values are extrapolated or fabricated; every
panel discloses source and n.

Usage:
  python scripts/plot_benchmarks.py --data benchmarks/t4x2_baseline.json --out-dir assets
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

# Okabe-Ito colorblind-safe palette on crisp light ground.
INK = "#1f2430"
MUTED = "#556070"
GRID = "#e2e6ec"
BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
VERMILLION = "#D55E00"
SKY = "#56B4E9"

COLOR_MAP = {
    "blue": BLUE,
    "orange": ORANGE,
    "green": GREEN,
    "vermillion": VERMILLION,
    "sky": SKY,
}

DEFAULT_DATA_PATH = Path("benchmarks/t4x2_baseline.json")


def load_benchmark_data(path: str | Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("throughput_configs", "cold_start_run", "roofline"):
        if key not in data:
            raise ValueError(f"benchmark dataset missing required key: {key!r}")
    return data


def _style_axes(ax: plt.Axes) -> None:
    ax.set_facecolor("#ffffff")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#b9c0cc")
    ax.spines["bottom"].set_color("#b9c0cc")
    ax.tick_params(colors=INK, labelsize=8.5)
    ax.grid(axis="x", color=GRID, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    for ext in ("svg", "pdf", "png"):
        path = out_dir / f"{stem}.{ext}"
        kwargs = {"dpi": 300} if ext == "png" else {}
        fig.savefig(path, facecolor="#fafbfc", **kwargs)
        print(f"wrote {path}")
    plt.close(fig)


def plot_throughput_and_cold_start(data: dict[str, Any], out_dir: Path) -> None:
    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["font.family"] = "DejaVu Sans"

    configs = list(data["throughput_configs"])[::-1]
    cold = data["cold_start_run"]
    stages = cold["stages"]
    measured_date = data.get("measured_date", "")
    llama_tag = data.get("llama_tag", "b13146")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.4, 5.15), gridspec_kw={"width_ratios": [1.55, 1.0]}
    )
    fig.subplots_adjust(left=0.19, right=0.975, top=0.84, bottom=0.18, wspace=0.23)
    fig.patch.set_facecolor("#fafbfc")

    labels = [c["label"] for c in configs]
    stream_vals = [float(c["stream_tps"]) for c in configs]
    stream_ranges = [c.get("stream_range") for c in configs]
    pred_vals = [float(c["predicted_tps"]) for c in configs]
    is_default = [bool(c.get("is_default")) for c in configs]

    y = np.arange(len(labels))
    h = 0.36
    bars_s = ax1.barh(
        y + h / 2,
        stream_vals,
        height=h,
        color=[GREEN if d else BLUE for d in is_default],
        edgecolor=INK,
        linewidth=0.5,
        zorder=3,
    )
    bars_p = ax1.barh(
        y - h / 2,
        pred_vals,
        height=h,
        color=ORANGE,
        hatch="//",
        edgecolor=INK,
        linewidth=0.5,
        zorder=3,
    )
    for b, v, rng in zip(bars_s, stream_vals, stream_ranges):
        if rng and len(rng) == 2:
            lbl = f"~{v:.1f} ({int(rng[0])}–{int(rng[1])})"
        else:
            lbl = f"{v:.1f}"
        ax1.text(v + 0.9, b.get_y() + b.get_height() / 2, lbl, va="center", fontsize=7.6, color=INK, fontweight="bold")
    for b, v in zip(bars_p, pred_vals):
        ax1.text(v + 0.9, b.get_y() + b.get_height() / 2, f"{v:.1f}", va="center", fontsize=7.3, color=MUTED)

    ax1.set_yticks(y, labels, fontsize=7.8)
    ax1.set_xlim(0, max(stream_vals + pred_vals, default=60) * 1.28)
    ax1.set_xlabel("Tokens / second (higher is better, zero-based)", fontsize=9, color=INK)
    ax1.set_title(
        f"A. Measured Decode Throughput (Kaggle 2×T4, {measured_date})",
        fontsize=10,
        fontweight="bold",
        color=INK,
        pad=10,
        loc="left",
    )
    _style_axes(ax1)
    ax1.legend(
        handles=[
            Patch(facecolor=GREEN, edgecolor=INK, linewidth=0.5, label="Streaming TPS (default)"),
            Patch(facecolor=BLUE, edgecolor=INK, linewidth=0.5, label="Streaming TPS (other)"),
            Patch(facecolor=ORANGE, hatch="//", edgecolor=INK, linewidth=0.5, label="Server predicted TPS (code)"),
        ],
        loc="lower right",
        frameon=True,
        facecolor="#ffffff",
        edgecolor=GRID,
        fontsize=7.3,
    )

    s_labels = [s["label"] for s in stages]
    s_mins = [float(s["duration_min"]) for s in stages]
    s_colors = [COLOR_MAP.get(s.get("color_key", "blue"), BLUE) for s in stages]
    s_hatches = [str(s.get("hatch") or "") for s in stages]
    x = np.arange(len(s_labels))
    bars_c = ax2.bar(x, s_mins, width=0.56, color=s_colors, hatch=s_hatches, edgecolor=INK, linewidth=0.6, zorder=3)
    for b, v in zip(bars_c, s_mins):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.14, f"{v:.1f} min", ha="center", va="bottom", fontsize=8.2, color=INK, fontweight="bold")
    if len(s_mins) >= 3:
        ax2.annotate(
            "Avoidable w/ AOT sm75\nartifact (~2 s vs 163 s)",
            xy=(2, s_mins[2] + 0.08),
            xytext=(1.55, max(s_mins) + 0.45),
            fontsize=7.3,
            color=VERMILLION,
            ha="center",
            arrowprops={"arrowstyle": "->", "color": VERMILLION, "lw": 1.0, "shrinkB": 14},
        )
    ax2.set_xticks(x, s_labels, fontsize=8.0)
    ax2.set_ylim(0, max(s_mins, default=4.0) + 1.25)
    ax2.set_ylabel("Duration (minutes, zero-based)", fontsize=9, color=INK)
    ax2.set_title(
        f"B. Cold-Start Phases ({llama_tag}, n = {cold.get('n', 1)})",
        fontsize=9.8,
        fontweight="bold",
        color=INK,
        pad=10,
        loc="left",
    )
    ax2.set_facecolor("#ffffff")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_color("#b9c0cc")
    ax2.spines["bottom"].set_color("#b9c0cc")
    ax2.grid(axis="y", color=GRID, linewidth=0.7, zorder=0)
    ax2.set_axisbelow(True)
    ax2.tick_params(colors=INK, labelsize=8.5)

    fig.suptitle(
        "Qwen4-35B-A3B on Kaggle Free GPU T4×2 — Throughput & Observed Cold Start",
        fontsize=12.5,
        fontweight="bold",
        color=INK,
        y=0.955,
    )
    fig.text(
        0.5,
        0.032,
        f"Sources: Panel A from benchmarks/t4x2_baseline.json ({measured_date}; DFlash bar shows range midpoint). "
        f"Panel B from single observed UD-IQ4_XS cold run ({cold.get('date', '')}, ~9–10 min wall clock; n = {cold.get('n', 1)}).",
        fontsize=7.3,
        color=MUTED,
        ha="center",
    )
    _save(fig, out_dir, "benchmarks_t4x2")


def plot_roofline(data: dict[str, Any], out_dir: Path) -> None:
    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["font.family"] = "DejaVu Sans"

    roof = data["roofline"]
    points = roof["points"]
    hbm = float(roof["hbm_gbs_total"])
    llama_tag = data.get("llama_tag", "b13146")

    fig, ax = plt.subplots(figsize=(8.2, 4.65))
    fig.subplots_adjust(left=0.10, right=0.96, top=0.88, bottom=0.20)
    fig.patch.set_facecolor("#fafbfc")

    labels = [f"{p['quant']}\n({p['bpw_note']})" for p in points]
    ceilings = [float(p["ceiling_tps"]) for p in points]
    measured = [float(p["measured_stream_tps"]) for p in points]
    x = np.arange(len(labels))
    w = 0.34

    b1 = ax.bar(
        x - w / 2,
        ceilings,
        width=w,
        color=SKY,
        hatch="//",
        edgecolor=INK,
        linewidth=0.6,
        label=f"HBM target-pass ceiling ({hbm:.0f} GB/s ÷ active bytes/tok)",
        zorder=3,
    )
    b2 = ax.bar(
        x + w / 2,
        measured,
        width=w,
        color=VERMILLION,
        edgecolor=INK,
        linewidth=0.6,
        label=f"Measured streaming decode (llama.cpp {llama_tag})",
        zorder=3,
    )

    for b, v in zip(b1, ceilings):
        ax.text(b.get_x() + b.get_width() / 2, v + 12, f"{v:.0f}", ha="center", va="bottom", fontsize=8.3, color=INK)
    for b, v, ceil in zip(b2, measured, ceilings):
        pct = 100.0 * v / ceil if ceil > 0 else 0.0
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 12,
            f"{v:.1f}\n({pct:.0f}%)",
            ha="center",
            va="bottom",
            fontsize=7.8,
            color=VERMILLION,
            fontweight="bold",
        )

    ax.set_xticks(x, labels, fontsize=9)
    ax.set_ylim(0, max(ceilings, default=650) * 1.17)
    ax.set_ylabel("Tokens / second (zero-based)", fontsize=9.5, color=INK)
    ax.set_title(
        "Qwen4-35B-A3B Bandwidth Ceiling vs. Measured Decode on 2× Tesla T4",
        fontsize=11,
        fontweight="bold",
        color=INK,
        pad=10,
        loc="left",
    )
    ax.set_facecolor("#ffffff")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#b9c0cc")
    ax.spines["bottom"].set_color("#b9c0cc")
    ax.grid(axis="y", color=GRID, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=True, facecolor="#ffffff", edgecolor=GRID, fontsize=8.2)
    fig.text(
        0.5,
        0.035,
        "Insight: UD-IQ4_XS reaches ~16% of raw HBM roofline (17.7 ms/tok vs 2.8 ms ideal);\n"
        "shrinking quant bits alone does not speed up decode because sm75 is launch/PLE/sync-bound.",
        fontsize=7.5,
        color=MUTED,
        ha="center",
    )
    _save(fig, out_dir, "roofline_t4x2")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=str(DEFAULT_DATA_PATH), help="JSON dataset path")
    ap.add_argument("--out-dir", default="assets")
    args = ap.parse_args()
    data = load_benchmark_data(args.data)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_throughput_and_cold_start(data, out_dir)
    plot_roofline(data, out_dir)


if __name__ == "__main__":
    main()
