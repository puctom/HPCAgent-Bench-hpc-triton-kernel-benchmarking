# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from hpcagent_bench.stats import palette, style

IMPLEMENTATIONS = ("NumPy (CPU)", "Numba (CPU)", "Naive Triton (GPU)", "Optimized Triton (GPU)")
BATCHES = {"S": 1024, "M": 32768, "L": 181525}


def figure(table: pd.DataFrame, caption: str, *, baseline: str | None = None) -> Figure:
    presets = [preset for preset in BATCHES if preset in set(table["preset"])]
    expected = {(mode, preset, impl) for mode in ("dense", "pattern") for preset in presets for impl in IMPLEMENTATIONS}
    keys = list(zip(table["mode"], table["preset"], table["implementation"], strict=True))
    if not presets or set(keys) != expected or len(keys) != len(expected):
        raise ValueError("Need one measured row per coefficient mode, preset, and implementation.")
    if not np.isfinite(table[["median_ms", "q25_ms", "q75_ms"]]).all().all() or (table["q25_ms"] <= 0).any():
        raise ValueError("Runtime estimates and quartiles must be finite and positive.")
    if baseline is not None and baseline not in IMPLEMENTATIONS:
        raise ValueError("Unknown baseline.")
    style.apply()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    colors = [palette.framework_color(name) for name in ("numpy", "numba", "triton", "triton")]
    colors[-1] = palette.darken(colors[-1], 2)
    handles = []
    for ax, mode in zip(axes, ("dense", "pattern"), strict=True):
        for i, impl in enumerate(IMPLEMENTATIONS):
            rows = table[(table["mode"] == mode) & (table["implementation"] == impl)].set_index("preset").loc[presets]
            values = rows["median_ms"].to_numpy()
            if baseline is not None:
                reference = table[(table["mode"] == mode) & (table["implementation"] == baseline)]
                values = reference.set_index("preset").loc[presets, "median_ms"].to_numpy() / values
            x = np.arange(len(presets)) + (i - 1.5) * 0.19
            bars = ax.bar(x, values, width=0.17, color=colors[i], label=impl, hatch="//" if i == 2 else None)
            if baseline is None:
                ax.errorbar(
                    x,
                    values,
                    yerr=[values - rows["q25_ms"], rows["q75_ms"] - values],
                    fmt="none",
                    ecolor=style.INK,
                    capsize=2,
                    linewidth=0.7,
                )
            for position, value in zip(x, values, strict=True):
                ax.text(
                    position,
                    value * 1.12,
                    f"{value:.2f}" + ("\u00d7" if baseline else ""),
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                )
            if mode == "dense":
                bars[0].set_label(impl)
                handles.append(bars[0])
        ax.set_title("Fully dense coefficients" if mode == "dense" else "Original sparse coefficients")
        ax.set_xticks(np.arange(len(presets)), [f"{p}: batch {BATCHES[p]:,}" for p in presets], fontsize=8)
        ax.set_yscale("log")
        ax.grid(axis="y", which="major", alpha=0.3)
        ax.margins(y=0.25)
        if baseline is not None:
            ax.axhline(1, color=style.MUTED, linewidth=0.8, linestyle="--")
        style.minor_ticks(ax.yaxis, style.MinorKind.TOKEN)
    axes[0].set_ylabel(
        "Whole-call runtime (ms, log scale)" if baseline is None else f"Speedup over {baseline} (\u00d7, log scale)"
    )
    title = "SeisSol tensor contraction · float64"
    if baseline is not None:
        title += f" · speedup over {baseline.split()[0]}"
    fig.suptitle(title, fontsize=12)
    style.legend_below(fig, handles, ncol=4, y=0.14, fontsize=8)
    fig.text(0.5, 0.03, caption, ha="center", va="bottom", fontsize=7)
    fig.subplots_adjust(bottom=0.28, top=0.85, wspace=0.10)
    return fig
