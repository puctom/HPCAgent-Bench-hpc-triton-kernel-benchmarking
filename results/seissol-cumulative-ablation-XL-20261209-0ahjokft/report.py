"""Plot the two reversed-order rounds from the repository CLI's retained timings."""

import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from hpcagent_bench.stats import palette, style
from hpcagent_bench.stats.summary import rep_interval, rep_replicates


STEPS = (
    ("original", "Original Triton"),
    ("stiffnessfma", "+ Stiffness FMA"),
    ("sparsestiffness", "+ Sparse stiffness"),
    ("blocked", "+ Cell chunks and tile tuning"),
    ("fourrows", "+ Four-row input reuse"),
    ("sparseflux", "+ Contiguous sparse flux"),
    ("tiledscratch", "+ 16-cell scratch layout"),
    ("columnruns", "+ Consecutive column runs"),
)
ROUNDS = ("r1", "r2")


def ratio_bounds(point, samples, reference):
    draws = rep_replicates([(samples, reference)], draws=9999, seed=0)
    result = rep_interval(point, draws, confidence=0.95)
    return result.low, result.high


def summary(root):
    with (root / "status.csv").open() as stream:
        statuses = {row["run"]: row for row in csv.DictReader(stream)}
    expected = {f"{name}-XL-{round_id}" for name, _ in STEPS for round_id in ROUNDS}
    assert statuses.keys() == expected
    assert all(row["status"] == "ok" and row["validated"] == "1" and row["samples"] == "20"
               for row in statuses.values())

    samples = defaultdict(list)
    with (root / "samples.csv").open() as stream:
        for row in csv.DictReader(stream):
            assert row["run"] in expected
            variant, _, round_id = row["run"].split("-")
            samples[variant, round_id].append(float(row["device_ms"]))
    with (root / "whole-summary.csv").open() as stream:
        timings = {(row["variant"], row["round"]): row for row in csv.DictReader(stream)
                   if row["timer"] == "device"}
    assert len(timings) == len(samples) == len(expected)
    assert all(len(times) == 20 for times in samples.values())

    records = []
    for index, (name, label) in enumerate(STEPS):
        for round_id in ROUNDS:
            row = timings[name, round_id]
            median = float(row["median_ms"])
            speedup = float(timings["original", round_id]["median_ms"]) / median
            low, high = (1.0, 1.0) if index == 0 else ratio_bounds(
                speedup, samples[name, round_id], samples["original", round_id]
            )
            saved, saved_low, saved_high = None, None, None
            if index:
                previous = STEPS[index - 1][0]
                relative = float(timings[previous, round_id]["median_ms"]) / median
                low_relative, high_relative = ratio_bounds(
                    relative, samples[name, round_id], samples[previous, round_id]
                )
                saved = 100 * (1 - 1 / relative)
                saved_low = 100 * (1 - 1 / low_relative)
                saved_high = 100 * (1 - 1 / high_relative)
            records.append(dict(
                step=index, variant=name, label=label, round=round_id, median_ms=median,
                runtime_ci_low_ms=float(row["ci95_low_ms"]), runtime_ci_high_ms=float(row["ci95_high_ms"]),
                variance_ms2=float(row["variance_ms2"]), speedup=speedup,
                speedup_ci_low=low, speedup_ci_high=high, saved_pct_vs_previous=saved,
                saved_ci_low_pct=saved_low, saved_ci_high_pct=saved_high,
            ))

    with (root / "ablation-summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    return records


def plot(root, records):
    style.apply()
    color = palette.framework_color("triton")
    fig, (axis, numbers) = plt.subplots(1, 2, sharey=True, figsize=(11.2, 5.6), dpi=style.SAVE_DPI,
                                       gridspec_kw={"width_ratios": (1.55, 1.0)})
    fig.subplots_adjust(left=0.238, right=0.978, bottom=0.155, top=0.76, wspace=0.05)
    fig.text(0.035, 0.945, "SeisSol volume update at XL", fontsize=21, weight="bold", va="top")
    fig.text(0.035, 0.876, "442,500 cells  ·  FP32  ·  RTX 5060 Ti  ·  1 warmup and 20 timed calls per variant per round",
             fontsize=11, va="top")

    end = math.ceil(max(row["speedup_ci_high"] for row in records) * 2) / 2
    axis.set(xlim=(0.75, max(2.0, end + 0.15)), ylim=(len(STEPS) - 0.48, -0.52),
             yticks=range(len(STEPS)), yticklabels=[label for _, label in STEPS],
             xlabel="Whole-update speedup vs. original Triton")
    axis.xaxis.label.set_size(12)
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}×"))
    axis.tick_params(axis="both", labelsize=11)
    axis.tick_params(axis="y", length=0, pad=9)
    axis.grid(axis="x", linewidth=0.6)
    axis.axvline(1, color=style.REFERENCE, linewidth=0.9, linestyle="--", zorder=1)
    style.despine(axis, keep=("bottom",))

    numbers.set_xlim(0, 1)
    numbers.set_axis_off()
    numbers.text(0.17, 1.045, "GPU time (ms)", transform=numbers.transAxes, ha="center", fontsize=11, weight="bold")
    numbers.text(0.17, 1.0, "Mean of medians", transform=numbers.transAxes, ha="center", fontsize=9, color=style.MUTED)
    numbers.text(0.70, 1.045, "Time saved vs. prior", transform=numbers.transAxes, ha="center", fontsize=11, weight="bold")
    for position, label in ((0.55, "Forward"), (0.85, "Reverse")):
        numbers.text(position, 1.0, label, transform=numbers.transAxes, ha="center", fontsize=9, color=style.MUTED)
    for index in range(len(STEPS)):
        pair = records[index * 2:index * 2 + 2]
        if index % 2 == 0:
            for panel in (axis, numbers):
                panel.axhspan(index - 0.47, index + 0.47, color=style.RULE, alpha=0.18, zorder=0)
        numbers.text(0.17, index, f"{mean(row['median_ms'] for row in pair):.2f}",
                     va="center", ha="center", fontsize=11)
        for column, row in zip((0.55, 0.85), pair, strict=True):
            delta = row["saved_pct_vs_previous"]
            display = "—" if delta is None else f"{delta:+.1f}%"
            numbers.text(column, index, display.replace("-", "−"),
                         va="center", ha="center", fontsize=10.5)

    for round_id, offset, marker, face, label in (
        ("r1", -0.13, "o", color, "Forward order"),
        ("r2", 0.13, "D", "white", "Reverse order"),
    ):
        rows = [row for row in records if row["round"] == round_id]
        centers = [row["speedup"] for row in rows]
        axis.errorbar(centers, [row["step"] + offset for row in rows],
                      xerr=[[max(0, row["speedup"] - row["speedup_ci_low"]) for row in rows],
                            [max(0, row["speedup_ci_high"] - row["speedup"]) for row in rows]],
                      fmt=marker, color=color, markerfacecolor=face, markeredgewidth=1.1,
                      elinewidth=1.1, capsize=2.5, markersize=5.5, label=label, zorder=3)
    fig.legend(*axis.get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(0.977, 0.947),
               frameon=False, ncol=2, fontsize=10, handletextpad=0.35, columnspacing=1.2)
    fig.text(0.035, 0.035, "Dots show each round’s ratio of medians. Whiskers show within-round 95% bootstrap intervals.",
             fontsize=10, color=style.MUTED)
    style.save(fig, root / "seissol-xl-ablation", fixed=True)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    plot(root, summary(root))
