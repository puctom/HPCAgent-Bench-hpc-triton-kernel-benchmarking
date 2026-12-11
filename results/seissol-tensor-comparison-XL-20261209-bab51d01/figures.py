"""Regenerate the SeisSol figures from the coefficient fixture and archived CLI exports."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import ScalarFormatter
from numpy.typing import NDArray

from hpcagent_bench.benchmarks.scientific_computing.dense_linear_algebra.seissol_tensor_contraction import (
    seissol_tensor_contraction as generator,
)
from hpcagent_bench.stats import palette, style

OUT = Path(__file__).resolve().parent
ABLATION = OUT.parent / "seissol-cumulative-ablation-XL-20261209-0ahjokft"
L_PROFILE = OUT.parent / "seissol-stiffness-ablation-L-20261207"
TRITON = palette.framework_color("triton")
INK = "#1d2c39"
SECOND = "#97602b"


def read(name: Path) -> list[dict[str, str]]:
    with name.open() as stream:
        return list(csv.DictReader(stream))


def masks() -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    _, _, stiffness, flux = generator.initialize(1, datatype=np.float32)
    k, star = stiffness != 0, flux != 0
    assert list(k.sum(axis=(1, 2))) == [686, 1554, 1680]
    assert star[0].sum() == 24 and (star == star[0]).all()
    tiles = [direction[i : i + 32, j : j + 16] for direction in k for i in range(0, 84, 32) for j in range(0, 84, 16)]
    for threshold, expected in [(0, (54, 3920, 17248, 6480)), (1, (30, 3920, 9136, 2304)), (256, (4, 1238, 810, 0))]:
        selected = [tile for tile in tiles if tile.sum() >= threshold]
        live = sum(tile.sum() for tile in selected)
        size = sum(tile.size for tile in selected)
        assert (len(selected), live, size - live, 512 * len(selected) - size) == expected
    return k, star[0]


def plot_masks(fig: Figure, boxes: list[tuple[float, float, float, float]]) -> None:
    k, star = masks()
    for i, box in enumerate(boxes):
        ax = fig.add_axes(box)
        matrix = k[i] if i < 3 else star
        title = f"Stiffness {'xyz'[i]}  ·  {matrix.sum():,} live" if i < 3 else "Flux  ·  24 live"
        ax.imshow(matrix, cmap=ListedColormap(["#f3f5f6", TRITON]), interpolation="nearest", vmin=0, vmax=1)
        if i < 3:
            for x in range(16, 84, 16):
                ax.axvline(x - 0.5, color="#66757c", lw=0.48)
            for y in range(32, 84, 32):
                ax.axhline(y - 0.5, color="#66757c", lw=0.48)
        ax.grid(False)
        ax.set(xticks=[0, len(matrix) - 1], yticks=[0, len(matrix) - 1], title=title)
        ax.tick_params(labelsize=8, length=2)
        ax.title.set_fontsize(10)


def sparsity() -> None:
    fig = plt.figure(figsize=(9.5, 3))
    plot_masks(fig, [(0.035 + i * 0.247, 0.185, 0.215, 0.67) for i in range(4)])
    fig.text(
        0.029,
        0.04,
        "Colored entries are live. Grid lines mark 32 × 16 stiffness tiles. Flux uses the same mask in x, y and z.",
        size=10,
    )
    fig.savefig(OUT / "sparsity.png", dpi=200)
    plt.close(fig)


def roofline() -> None:
    fig, ax = plt.subplots(figsize=(7.35, 4.25))
    fig.subplots_adjust(left=0.125, bottom=0.17, top=0.89, right=0.97)
    x = np.geomspace(1, 130, 220)
    peak = 4608 * 2 * 2.57e9 / 1e12
    ax.loglog(x, np.minimum(peak, 0.448 * x), color=INK, label="Nominal scalar FP32 roof")
    ax.loglog(x, np.minimum(peak, 0.85 * 0.448 * x), color=SECOND, ls="--", label="85% bandwidth scenario")
    useful_per_cell = 2 * (3920 * 9 + 72 * 84)
    # CLI timings and hardware counters come from separate runs of the same L control.
    counters = [row for row in read(L_PROFILE / "counters-summary.csv") if row["variant"] == "scalar"]
    dram = sum(int(row["read_bytes"]) + int(row["write_bytes"]) for row in counters)
    rows = read(L_PROFILE / "whole-summary.csv")
    times = [float(r["median_ms"]) for r in rows if r["variant"] == "scalar" and r["timer"] == "device"]
    work = useful_per_cell * 90762
    ax.scatter(work / dram, work / np.mean(times) / 1e9, c=TRITON, s=58, zorder=4)
    ax.annotate(
        "L scalar control\nmeasured DRAM bytes",
        (work / dram, work / np.mean(times) / 1e9),
        xytext=(12, -10),
        textcoords="offset points",
        size=9,
    )
    for intensity, label, offset in [
        (useful_per_cell / (9 * 84 * 4 * 9), "XL · scratch streams", (-64, 24)),
        (useful_per_cell / (3 * 84 * 9 * 4), "XL · scratch cached", (12, -16)),
    ]:
        ax.scatter(intensity, 0.448 * intensity, marker="D", facecolor="white", edgecolor=INK, s=45, zorder=3)
        ax.annotate(label, (intensity, 0.448 * intensity), xytext=offset, textcoords="offset points", size=9)
    ax.set(
        xlim=(1, 130),
        ylim=(0.34, 40),
        xticks=[1, 2, 4, 8, 16, 32, 64, 128],
        yticks=[0.5, 1, 2, 4, 8, 16, 32],
        xlabel="Useful FP32 FLOP per byte of DRAM traffic",
        ylabel="Useful FP32 TFLOP/s",
    )
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.set_title("Two XL traffic assumptions and one profiled L control", fontsize=13, loc="left")
    ax.legend(loc="upper left", fontsize=9)
    fig.savefig(OUT / "roofline.png", dpi=200)
    plt.close(fig)


def summary_page() -> None:
    rows = read(OUT / "whole-summary.csv")
    validated = read(OUT / "status.csv")
    assert len(validated) == 8 and all(
        r["status"] == "ok" and r["validated"] == "1" and r["samples"] == "20" for r in validated
    )
    timings = {(r["variant"], r["round"]): r for r in rows if r["timer"] == "device"}
    ab = {(r["variant"], r["round"]): r for r in read(ABLATION / "whole-summary.csv") if r["timer"] == "device"}
    fig = plt.figure(figsize=(8.27, 11.69))

    def line(y: float, s: str, size: float = 11, **kw: str) -> None:
        fig.text(0.075, y, s, va="top", fontsize=size, color=INK, **kw)

    line(0.955, "How Triton runs the SeisSol volume update", 21, weight="bold")
    line(0.91, "Q[cell] += sum_d (K[d] @ I[cell]) @ star[d]", 12, family="monospace")
    line(
        0.874,
        "Each of 442,500 cells holds 84 basis functions × 9 elastic quantities. Three shared\nstiffness matrices mix basis functions. Three flux matrices couple stress and velocity.",
        10.8,
    )
    plot_masks(fig, [(0.075 + i * 0.218, 0.66, 0.177, 0.155) for i in range(4)])
    line(0.647, "Only 3,920 of 21,168 stiffness coefficients are live. Grid lines mark 32 × 16 tiles.", 10)
    line(0.608, "Pack coefficients  →  stiffness  →  tiled scratch  →  flux  →  Q += update", 12, weight="bold")
    line(
        0.578,
        "Two warps compute four stiffness rows × 128 cell–quantity positions. Shared columns\nlet one input load feed four sums. Chunks of 2,560 cells reuse 22.15 MiB of scratch.",
        10.8,
    )
    line(0.516, "Two comparisons at XL", 16, weight="bold")
    line(0.489, "Median whole-update GPU time in ms, with within-round 95% bootstrap intervals", 10.2)
    ax = fig.add_axes([0.325, 0.254, 0.57, 0.211])
    names = [
        ("Original dense", ab, "original", 5.6),
        ("Combined sparse", ab, "columnruns", 4.6),
        ("Sparse control", timings, "scalar", 3),
        ("Dense tensor", timings, "densegemm", 2),
        ("Block-sparse tensor", timings, "blockgemm", 1),
        ("Hybrid", timings, "hybrid", 0),
    ]
    for r, delta, marker, c in [("r1", 0.12, "o", TRITON), ("r2", -0.12, "x", SECOND)]:
        for i, (label, data, n, y) in enumerate(names):
            row = data[n, r]
            m, lo, hi = [float(row[k]) for k in ("median_ms", "ci95_low_ms", "ci95_high_ms")]
            ax.errorbar(
                m,
                y + delta,
                xerr=[[m - lo], [hi - m]],
                fmt=marker,
                color=c,
                markersize=5,
                capsize=2,
                label=("Forward" if r == "r1" else "Reverse") if i == 0 else None,
            )
    ax.axhline(3.8, color="#a9b1b6", lw=0.7)
    ax.set(
        xlim=(0, 260),
        ylim=(-0.6, 6.1),
        yticks=[n[3] for n in names],
        yticklabels=[n[0] for n in names],
        xlabel="GPU time (ms)",
    )
    ax.tick_params(labelsize=10)
    ax.legend(loc="lower right", fontsize=9)
    style.despine(ax, keep=("bottom",))
    scalar_times = [float(timings["scalar", r]["median_ms"]) for r in ("r1", "r2")]
    block_times = [float(timings["blockgemm", r]["median_ms"]) for r in ("r1", "r2")]
    slow = [100 * (b / s - 1) for b, s in zip(block_times, scalar_times, strict=True)]
    line(0.197, "The combined sparse update ran 7.22× faster than the original (7.33× and 7.12× by round).", 10.6)
    line(
        0.174,
        f"Block-sparse tensor stiffness made the whole XL update {min(slow):.0f}–{max(slow):.0f}% slower than its scalar control.",
        10.6,
    )
    line(
        0.151,
        "Triton emitted FP32 FFMA for the sparse loops and HMMA for the grouped TF32 dots.\nThe programmer chose which coefficients to visit, which inputs to share, and how to tile\nscratch. Even after empty tiles were skipped, the tensor path covered 3.92× the live work\nbefore the three products needed for accuracy. At L it executed 73.5 M tensor instructions.",
        10.6,
    )
    line(
        0.078,
        "RTX 5060 Ti · FP32 · ordinary calls · seed 0 · one warmup + 20 samples per variant per round.\nTop pair and lower four arms are separate matched allocations. L profiles use 90,762 cells.\nSources, validation, measured intervals and reproducible commands accompany CASE_STUDY.md.",
        8.6,
    )
    fig.savefig(OUT / "seissol-case-study.pdf")
    fig.savefig(OUT / "seissol-case-study.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-only", action="store_true")
    args = parser.parse_args()
    style.apply()
    sparsity()
    roofline()
    if not args.models_only:
        summary_page()
