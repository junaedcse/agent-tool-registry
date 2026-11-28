"""Shared chart styling for harness reports."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PALETTE = ["#94A3B8", "#60A5FA", "#818CF8", "#34D399", "#F59E0B", "#F472B6", "#22D3EE"]


def _style(ax: plt.Axes, title: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=13, fontweight="bold", loc="left", pad=12)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)


def grouped_bars(
    data: Mapping[str, Mapping[str, float]],
    metrics: Sequence[str],
    title: str,
    out: Path,
    ylabel: str = "score",
    ylim: tuple[float, float] | None = (0.0, 1.05),
) -> None:
    configs = list(data)
    width = 0.8 / len(configs)
    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=140)
    for i, cfg in enumerate(configs):
        xs = [m + (i - (len(configs) - 1) / 2) * width for m in range(len(metrics))]
        vals = [data[cfg][k] for k in metrics]
        bars = ax.bar(xs, vals, width, label=cfg, color=PALETTE[i % len(PALETTE)])
        ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=2)
    ax.set_xticks(range(len(metrics)), metrics)
    if ylim:
        ax.set_ylim(*ylim)
    _style(ax, title, ylabel)
    ax.legend(
        frameon=False,
        fontsize=8,
        ncols=min(5, len(configs)),
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
    )
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def bars(
    values: Mapping[str, float], title: str, out: Path, ylabel: str, highlight_last: bool = True
) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=140)
    names = list(values)
    colors = [PALETTE[0]] * len(names)
    if highlight_last and names:
        colors[-1] = PALETTE[3]
    b = ax.bar(names, [values[n] for n in names], color=colors)
    ax.bar_label(b, fmt="%.2f", fontsize=8, padding=2)
    _style(ax, title, ylabel)
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def line_chart(
    xs: Sequence[float],
    series: Mapping[str, Sequence[float]],
    title: str,
    xlabel: str,
    out: Path,
    marker_x: float | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=140)
    for i, (name, ys) in enumerate(series.items()):
        ax.plot(xs, ys, marker="o", ms=4, lw=2, label=name, color=PALETTE[(i + 1) % len(PALETTE)])
    if marker_x is not None:
        ax.axvline(marker_x, ls="--", color="#475569", lw=1)
        ax.annotate(
            "default",
            (marker_x, 1.0),
            xytext=(4, -10),
            textcoords="offset points",
            fontsize=8,
            color="#475569",
        )
    ax.set_xlabel(xlabel)
    if max(xs) / max(min(xs), 1e-9) > 8:
        ax.set_xscale("log", base=2)
        ax.set_xticks(list(xs), [str(x) for x in xs])
    ax.set_ylim(-0.02, 1.05)
    _style(ax, title, "rate")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
