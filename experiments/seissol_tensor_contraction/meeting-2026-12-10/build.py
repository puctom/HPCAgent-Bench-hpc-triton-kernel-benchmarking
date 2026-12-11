"""Build the December 10 slides, standalone figures, and example paper page."""

import csv
import json
import sqlite3
from argparse import ArgumentParser
from collections.abc import Callable
from pathlib import Path
from statistics import mean, median, variance
from textwrap import fill

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, NullFormatter, ScalarFormatter

from hpcagent_bench.stats import palette, style
from hpcagent_bench.stats.summary import median_ci, rep_interval, rep_replicates

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
RESULTS = ROOT / "results"
ABLATION = RESULTS / "seissol-cumulative-ablation-XL-20261209-0ahjokft"
FUSION = RESULTS / "seissol-warp-fusion-XL-20261209-vlWvNuke"
TENSOR = RESULTS / "seissol-tensor-comparison-XL-20261209-bab51d01"
FLUX_FMA = RESULTS / "seissol-final-flux-fma-XL-20261209-jeo5o0at"
FOLLOWUP = RESULTS / "seissol-triton-followup-20261203"
CPU = ROOT / "dense-numba-results"
INK = "#162638"
MUTED = "#4a5c6b"
GRID = "#e1e7eb"
BLUE = "#007283"
GOLD = "#a05514"
ROUNDS = (("r1", -0.15, "o", BLUE, "Series 1"), ("r2", 0.15, "s", GOLD, "Series 2"))
PORTS = {
    "comet_int4_gemm": "CoMet INT4 tally",
    "gaussian": "Gaussian elimination",
    "householder_qr": "Householder QR · FP64",
    "ls3df_kleinman_bylander_nonlocal": "LS3DF nonlocal",
    "mixed_precision_ir": "Iterative refinement · FP64",
    "portfolio_optimization": "Portfolio optimization",
    "reduce_2d": "Row reduction",
    "seissol_batched_gemm": "SeisSol batched GEMM",
    "seissol_tensor_contraction": "SeisSol contraction",
}


def read(path: Path) -> list[dict[str, str]]:
    with path.open() as stream:
        return list(csv.DictReader(stream))


def setup_axis(ax: Axes, size: float = 11) -> None:
    style.despine(ax, keep=("bottom", "left"))
    ax.grid(axis="x", color=GRID, linewidth=0.7)
    ax.tick_params(labelsize=size, length=3, colors=INK)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    ax.set_axisbelow(True)


def whisker(
    ax: Axes,
    x: float,
    lo: float,
    hi: float,
    y: float,
    marker: str,
    color: str,
    label: str | None = None,
    size: float = 6,
) -> None:
    ax.hlines(y, lo, hi, color=color, linewidth=1.4, zorder=3)
    ax.plot(x, y, marker, color=color, markersize=size, label=label, zorder=4)


def ablation(ax: Axes, size: float = 11, compact: bool = False) -> None:
    rows = read(ABLATION / "ablation-summary.csv")
    labels = [
        "Original port",
        "+ Stiffness FMA",
        "+ Skip zero stiffness",
        "+ Chunk and tune tile",
        "+ Share four rows",
        "+ Sparse flux",
        "+ 16-cell scratch",
        "+ Column runs",
    ]
    setup_axis(ax, size)
    ax.set_xscale("log")
    ticks = [30, 50, 100, 240] if compact else [30, 40, 50, 75, 100, 150, 240]
    ax.set_xticks(ticks, [str(v) for v in ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())
    for row in rows:
        i = int(row["step"])
        _, offset, marker, color, _ = next(item for item in ROUNDS if item[0] == row["round"])
        values = [float(row[k]) for k in ("median_ms", "runtime_ci_low_ms", "runtime_ci_high_ms")]
        whisker(ax, *values, i + offset, marker, color, size=size * 0.52)
    ax.set(xlim=(26, 300), ylim=(7.52, -0.52), yticks=range(8), yticklabels=labels)
    ax.set_xlabel("Whole-update GPU time (ms, log scale)", fontsize=size)


def ablation_speedup(ax: Axes, size: float = 11) -> None:
    steps = (
        ("original", "Naive\nport"),
        ("stiffnessfma", "+ Stiff.\nFMA"),
        ("sparsestiffness", "+ Sparse\nstiffness"),
        ("blocked", "+ Chunk\nand tile"),
        ("fourrows", "+ Four-row\nsharing"),
        ("sparseflux", "+ Sparse\nflux"),
        ("tiledscratch", "+ 16-cell\nscratch"),
        ("columnruns", "+ Column\nruns"),
    )
    trials = (
        (FOLLOWUP, "compact128w2", "Compact\nscratch", "tile128w2", "sparseflux", ("r5", "r6")),
        (FOLLOWUP, "eight128w2", "Eight-row\nsharing", "tile128w2", "sparseflux", ("r3", "r4", "r7", "r8")),
        (TENSOR, "densegemm", "Dense\ntensor", "scalar", "tiledscratch", ("r1", "r2")),
        (TENSOR, "blockgemm", "Block-sparse\ntensor", "scalar", "tiledscratch", ("r1", "r2")),
        (TENSOR, "hybrid", "Hybrid\ntensor", "scalar", "tiledscratch", ("r1", "r2")),
        (FUSION, "fused", "Warp-local\nfusion", "columnruns", "columnruns", ("r1", "r2")),
        (FLUX_FMA, "fluxfma", "Flux\nFMA", "control", "columnruns", ("r1", "r2")),
    )
    rng = np.random.default_rng(0)
    raw = {archive: read(archive / "samples.csv") for archive in (ABLATION, FOLLOWUP, TENSOR, FUSION, FLUX_FMA)}
    summaries = {}

    def timing(archive: Path, name: str, rounds: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
        key = archive, name, rounds
        if key not in summaries:
            calls = np.asarray(
                [
                    [float(row["device_ms"]) for row in raw[archive] if row["run"] == f"{name}-XL-{round_id}"]
                    for round_id in rounds
                ]
            )
            assert calls.shape == (len(rounds), 20)
            indices = rng.integers(0, 20, (len(rounds), 9999, 20))
            medians = np.median(calls, axis=1)
            resampled = np.median(np.take_along_axis(calls[:, None, :], indices, axis=2), axis=2).mean(axis=0)
            summaries[key] = (medians, resampled)
        return summaries[key]

    medians, resampled = {}, {}
    for name, _ in steps:
        timing_medians, resampled[name] = timing(ABLATION, name, ("r1", "r2"))
        medians[name] = float(timing_medians.mean())

    speedups = [medians["original"] / medians[name] for name, _ in steps]
    intervals = [
        rep_interval(point, resampled["original"] / resampled[name], confidence=0.95)
        for (name, _), point in zip(steps, speedups, strict=True)
    ]
    style.despine(ax, keep=("bottom", "left"))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.tick_params(axis="both", labelsize=size, colors=INK, length=0, pad=6)
    ax.axhline(1, color=MUTED, linewidth=0.9, linestyle="--", zorder=1)
    ax.axvspan(7.50, 15.2, color="#eef2f5", alpha=0.65, zorder=0)
    positions = range(len(steps))
    ax.errorbar(
        positions,
        speedups,
        yerr=[
            [v - ci.low for v, ci in zip(speedups, intervals, strict=True)],
            [ci.high - v for v, ci in zip(speedups, intervals, strict=True)],
        ],
        fmt="o-",
        color=BLUE,
        linewidth=2.3,
        markersize=5.5,
        capsize=3,
        zorder=3,
        label="Cumulative sequence",
    )
    slower_color = "#a53639"
    scratch = next(i for i, (name, _) in enumerate(steps) if name == "tiledscratch")
    ax.plot(
        scratch,
        speedups[scratch],
        marker="x",
        linestyle="none",
        color=slower_color,
        markersize=9,
        markeredgewidth=2,
        zorder=5,
        label="Slower on average vs its control",
    )
    for i, value in enumerate(speedups):
        label = f"{value:.3f}×" if i == 1 else f"{value:.2f}×"
        offset = -16 if i == scratch else 8
        ax.annotate(
            label,
            (i, value),
            xytext=(0, offset),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=size,
            color=slower_color if i == scratch else INK,
        )

    trial_positions = [8.25 + i for i in range(len(trials))]
    for x, (archive, name, _, control, anchor, rounds) in zip(trial_positions, trials, strict=True):
        assert (archive / "sources" / f"{control}.py").read_bytes() == (
            ABLATION / "sources" / f"{anchor}.py"
        ).read_bytes()
        reference, reference_draws = timing(archive, control, rounds)
        candidate, candidate_draws = timing(archive, name, rounds)
        anchor_speedup = medians["original"] / medians[anchor]
        point = anchor_speedup * float(reference.mean() / candidate.mean())
        if name == "fluxfma":
            low, high = np.sort(anchor_speedup * reference / candidate)
            color, marker, legend = GOLD, "D", "Flux FMA · range across rounds"
        else:
            draws = resampled["original"] / resampled[anchor] * reference_draws / candidate_draws
            ci = rep_interval(point, draws, confidence=0.95)
            low, high = ci.low, ci.high
            color, marker, legend = slower_color, "x", None
        ax.errorbar(
            x,
            point,
            yerr=[[point - low], [high - point]],
            fmt=marker,
            color=color,
            markersize=7,
            markeredgewidth=1.7,
            capsize=3,
            zorder=4,
            label=legend,
        )
        ax.annotate(
            f"{point:.2f}×",
            (x, high),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=size,
            color=color,
        )
    ax.set(xlim=(-0.40, 14.75), ylim=(0, 8.7), yticks=[0, 1, 2, 4, 6, 8])
    ax.set_xticks([*positions, *trial_positions], [label for _, label in steps] + [t[2] for t in trials])
    ax.set_ylabel("Speedup over naive Triton", fontsize=size + 1, color=INK)
    ax.legend(loc="upper left", frameon=False, fontsize=size * 0.86)


def roofline(ax: Axes, size: float = 11) -> None:
    setup_axis(ax, size)
    ax.grid(axis="y", color=GRID, linewidth=0.65)
    ax.set(xscale="log", yscale="log", xlim=(1.4, 118), ylim=(0.55, 35))
    x = np.geomspace(1.4, 118, 300)
    peak = 4608 * 2 * 2.57 / 1000
    ax.plot(x, np.minimum(0.448 * x, peak), color=INK, lw=1.8, label="Nominal scalar FP32")
    ax.plot(x, np.minimum(0.85 * 0.448 * x, peak), color=MUTED, lw=1, ls="--", label="85% of nominal bandwidth")
    ax.axvline(peak / 0.448, color=MUTED, lw=0.65, ls=":")
    work = 2 * (3920 * 9 + 72 * 84) * 442500
    counters = read(FUSION / "counters-summary.csv")
    timings = read(FUSION / "whole-summary.csv")
    for name, label, color, mark, offset in (
        ("columnruns", "Two-stage", BLUE, "o", (-6, 12)),
        ("fused", "Fused", GOLD, "s", (7, -4)),
    ):
        byte_count = sum(int(r["read_bytes"]) + int(r["write_bytes"]) for r in counters if r["variant"] == name)
        intensity = work / byte_count
        for row in (r for r in timings if r["variant"] == name and r["timer"] == "device"):
            med, lo, hi = (float(row[k]) for k in ("median_ms", "ci95_low_ms", "ci95_high_ms"))
            ax.errorbar(
                intensity,
                work / med / 1e9,
                [[work / med / 1e9 - work / hi / 1e9], [work / lo / 1e9 - work / med / 1e9]],
                color=color,
                fmt=mark,
                markersize=size * 0.57,
                capsize=2,
            )
        ax.annotate(
            label,
            (intensity, work / med / 1e9),
            xytext=offset,
            textcoords="offset points",
            color=color,
            fontsize=size,
            ha="right" if name == "columnruns" else "left",
        )
    ax.set_xticks([2, 5, 10, 25, 53, 100])
    ax.set_yticks([1, 2, 4, 8, 16, 32])
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(ScalarFormatter())
        axis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Useful FLOP / measured DRAM byte", fontsize=size)
    ax.set_ylabel("Useful FP32 TFLOP/s", fontsize=size)
    ax.legend(loc="upper left", fontsize=size * 0.78, frameon=False)


def contrasts(ax: Axes) -> None:
    setup_axis(ax, 13)
    trials = [
        (FLUX_FMA, "fluxfma", "Flux FMA"),
        (FUSION, "fused", "Warp-local fusion"),
        (TENSOR, "blockgemm", "Block-sparse tensor"),
        (TENSOR, "hybrid", "Hybrid scalar / tensor"),
        (TENSOR, "densegemm", "Dense compensated tensor"),
    ]
    fma_samples = read(FLUX_FMA / "samples.csv")
    for i, (folder, name, _) in enumerate(trials):
        for rnd, offset, marker, color, label in ROUNDS:
            if name == "fluxfma":
                control, candidate = (
                    [float(r["device_ms"]) for r in fma_samples if r["run"] == f"{arm}-XL-{rnd}"]
                    for arm in ("control", name)
                )
                point = median(candidate) / median(control)
                ci = rep_interval(point, rep_replicates([(control, candidate)], draws=9999, seed=0), confidence=0.95)
                values = (point, ci.low, ci.high)
            else:
                rows = read(folder / "time-relative-to-scalar.csv")
                row = next(r for r in rows if r["variant"] == name and r["round"] == rnd)
                values = tuple(float(row[k]) for k in ("time_over_scalar", "ci95_low", "ci95_high"))
            whisker(ax, *values, i + offset, marker, color, label if i == 0 else None)
    ax.axvline(1, ls="--", lw=1, color=MUTED)
    ax.set(xlim=(0.88, 3.24), ylim=(4.55, -0.55), yticks=range(5), yticklabels=[p[2] for p in trials])
    ax.set_xlabel("Whole-update runtime / matched two-stage scalar runtime (×)", fontsize=13)
    ax.legend(loc="upper right", frameon=False, fontsize=11)


def ledger_runs(
    path: Path,
    framework: str,
    hashes: dict[str, str] | None = None,
) -> dict[str, tuple[str, str, list[float]]]:
    if not path.exists():
        return {}
    parsed = {}
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        for run, kernel, dtype, mid, source_json, metadata_json in db.execute(
            "select run, kernel, datatype, measurement_id, sources, metadata from measurements "
            "where preset='XL' and validated=1 and status='ok' and column=? order by run",
            (framework,),
        ):
            assert json.loads(metadata_json)["warmup"] == 1, run
            if hashes is not None:
                recorded = json.loads(source_json)
                actual = [digest for source, digest in recorded.items() if source.endswith("_triton.py")]
                assert actual == [hashes[kernel]], (kernel, actual, hashes[kernel])
            stored = db.execute(
                "select sample_index, host_ms from timing_samples where measurement_id=? order by sample_index", (mid,)
            ).fetchall()
            if [idx for idx, _ in stored] == list(range(20)):
                parsed[run] = (kernel, dtype, [v for _, v in stored])
    return parsed


def portfolio_rows(gpu_folder: Path) -> list[dict[str, float | int | str]]:
    manifest = json.loads((gpu_folder / "sources.json").read_text())
    hashes = {row["kernel"]: row["sha256"] for row in manifest}
    gpu_samples = ledger_runs(gpu_folder / "ledger.db", "triton", hashes)
    gpu_by_round = {
        (name, run.rsplit("-", 1)[-1]): (run, dtype, values) for run, (name, dtype, values) in gpu_samples.items()
    }
    for rnd in ("r1", "r2"):
        values = [float(r["host_ms"]) for r in read(ABLATION / "samples.csv") if r["run"] == f"original-XL-{rnd}"]
        assert len(values) == 20
        gpu_by_round["seissol_tensor_contraction", rnd] = (f"original-XL-{rnd}", "float32", values)
    full = []
    for name in PORTS:
        cpu_path = (
            CPU / "seissol-gemm-pilot-job-23123094"
            if name == "seissol_batched_gemm"
            else CPU / "eight-kernels-job-23128477" / name
        ) / "ledger.db"
        cpu_runs = list(ledger_runs(cpu_path, "numba").items())
        assert len(cpu_runs) == 2, (name, cpu_runs)
        for i, (cpu_run, (_, dtype, cpu)) in enumerate(cpu_runs):
            cpu_med, cpu_lo, cpu_hi, _ = median_ci(cpu, drop=False, method="percentile", seed=0, n_resamples=9999)
            row = dict(
                kernel=name,
                series=i + 1,
                dtype=dtype,
                cpu_run=cpu_run,
                cpu_median_ms=cpu_med,
                cpu_ci95_low_ms=cpu_lo,
                cpu_ci95_high_ms=cpu_hi,
                cpu_variance_ms2=variance(cpu),
                gpu_run="",
                gpu_median_ms="",
                gpu_variance_ms2="",
                gpu_ci95_low_ms="",
                gpu_ci95_high_ms="",
                ratio="",
                ci95_low="",
                ci95_high="",
                status="XL GPU result unavailable",
            )
            match = gpu_by_round.get((name, f"r{i + 1}"))
            if match:
                gpu_run, gpu_dtype, gpu = match
                assert dtype == gpu_dtype, (name, dtype, gpu_dtype)
                gpu_med, gpu_lo, gpu_hi, _ = median_ci(gpu, drop=False, method="percentile", seed=0, n_resamples=9999)
                point = cpu_med / gpu_med
                draws = rep_replicates([(gpu, cpu)], draws=9999, seed=0)
                ci = rep_interval(point, draws, confidence=0.95)
                row.update(
                    gpu_run=gpu_run,
                    gpu_median_ms=gpu_med,
                    gpu_variance_ms2=variance(gpu),
                    gpu_ci95_low_ms=gpu_lo,
                    gpu_ci95_high_ms=gpu_hi,
                    ratio=point,
                    ci95_low=ci.low,
                    ci95_high=ci.high,
                    status="validated",
                )
            full.append(row)
    with (OUT / "dense-ports-values.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(full[0]))
        writer.writeheader()
        writer.writerows(full)
    return full


def portfolio_bars(ax: Axes, rows: list[dict[str, float | int | str]], size: float = 11) -> None:
    cases = (
        ("reduce_2d", "Row\nreduction"),
        ("portfolio_optimization", "Portfolio\noptimization"),
        ("seissol_tensor_contraction", "SeisSol\ncontraction"),
        ("comet_int4_gemm", "CoMet\nINT4 tally"),
        ("seissol_batched_gemm", "SeisSol\nbatched GEMM"),
        ("householder_qr", "Householder\nQR · FP64"),
        ("mixed_precision_ir", "Iterative\nrefinement · FP64"),
        ("gaussian", "Gaussian\nelimination"),
        ("ls3df_kleinman_bylander_nonlocal", "LS3DF\nnonlocal"),
    )
    style.despine(ax, keep=("bottom", "left"))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.tick_params(axis="both", labelsize=size, length=0, pad=5, colors=INK)
    ax.set(ylim=(0, 10000), xlim=(-0.55, len(cases) - 0.45))
    ax.set_yticks(range(0, 10001, 2000))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(range(len(cases)), [label for _, label in cases])
    ax.set_ylabel("Whole-call time (ms)", fontsize=size + 1, color=INK)
    for key, framework, label, offset in (
        ("cpu_median_ms", "numba", "48-core Euler Numba", -0.2),
        ("gpu_median_ms", "triton", "RTX 5060 Ti Triton", 0.2),
    ):
        positions, values = [], []
        for i, (name, _) in enumerate(cases):
            series = [float(row[key]) for row in rows if row["kernel"] == name and row[key] != ""]
            if series:
                positions.append(i + offset)
                values.append(mean(series))
            elif key == "gpu_median_ms":
                ax.annotate(
                    "n/a",
                    (i + offset, 0),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=size,
                    color=MUTED,
                )
        bars = ax.bar(
            positions,
            values,
            width=0.35,
            color=palette.framework_color(framework),
            label=label,
        )
        ax.bar_label(
            bars, labels=[f"{v:,.1f}" if v < 100 else f"{v:,.0f}" for v in values], padding=3, fontsize=size, color=INK
        )
    ax.legend(loc="upper left", frameon=False, ncols=2, fontsize=size + 1)


def portfolio_runtime(ax: Axes, rows: list[dict[str, float | int | str]], size: float = 11) -> None:
    setup_axis(ax, size)
    ax.set_xscale("log")
    values = []
    for i, name in enumerate(PORTS):
        for row in (r for r in rows if r["kernel"] == name):
            _, offset, marker, _, _ = ROUNDS[row["series"] - 1]
            for name_key, framework, gap in (("cpu", "numba", -0.22), ("gpu", "triton", 0.22)):
                med, lo, hi = (row[f"{name_key}_{suffix}"] for suffix in ("median_ms", "ci95_low_ms", "ci95_high_ms"))
                if med == "":
                    continue
                values.extend((lo, hi))
                whisker(ax, med, lo, hi, i + gap + offset * 0.72, marker, palette.framework_color(framework), size=5)
    lo, hi = min(values) * 0.78, max(values) * 1.22
    ax.set(xlim=(lo, hi), ylim=(len(PORTS) - 0.5, -0.55), yticks=range(len(PORTS)), yticklabels=list(PORTS.values()))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Whole-call host time (ms, log scale)", fontsize=size)
    for framework, label in (("numba", "48-core Euler Numba"), ("triton", "RTX 5060 Ti Triton")):
        ax.plot([], [], color=palette.framework_color(framework), marker="o", ls="", label=label)
    ax.legend(loc="lower right", fontsize=8, frameon=False)


def line(
    fig: Figure,
    x: float,
    y: float,
    message: str,
    size: float = 17,
    color: str = INK,
    **kwargs: object,
) -> None:
    fig.text(x, y, message, fontsize=size, color=color, va="top", **kwargs)


def slide(title: str, sub: str = "") -> Figure:
    fig = plt.figure(figsize=(13.333, 7.5), facecolor="white")
    line(fig, 0.055, 0.936, title, 29, weight="bold")
    if sub:
        line(fig, 0.057, 0.844, sub, 15, color=MUTED)
    return fig


def round_key(fig: Figure, x: float = 0.77, y: float = 0.79) -> None:
    for i, (_, _, mark, color, label) in enumerate(ROUNDS):
        line(fig, x + 0.092 * i, y, f"{'●' if mark == 'o' else '■'} {label}", 10, color=color, weight="bold")


def save_figure(
    name: str,
    plot: Callable[..., None],
    box: list[float],
    footer: str,
    figsize: tuple[float, float] = (8.5, 5.5),
    **kwargs: object,
) -> None:
    fig = plt.figure(figsize=figsize)
    plot(fig.add_axes(box), **kwargs)
    if footer:
        line(fig, 0.055, 0.072, footer, 8, color=MUTED)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=190)
    plt.close(fig)


def paper_page() -> None:
    fig = plt.figure(figsize=(8.27, 11.69), facecolor="white")
    line(fig, 0.075, 0.951, "SeisSol volume update and GPU mapping", 21, weight="bold")
    line(fig, 0.075, 0.910, "Q[cell] += Σd (K[d] @ I[cell]) @ star[d]", 13, family="monospace")
    intro = (
        "For each of three spatial directions, stiffness mixes 84 basis functions and the flux Jacobian "
        "mixes nine elastic quantities. The coefficient matrices are shared across cells. Only 3,920 of "
        "21,168 stiffness entries are live. We use the order-seven HPCAgent-Bench fixture at FP32 XL "
        "(442,500 cells) and measure the full resident update on one RTX 5060 Ti. Each scheduling order "
        "retains 20 timings after one warmup. All timed variants pass the compiled reference and the FP32 NumPy checks."
    )
    line(fig, 0.075, 0.875, fill(intro, 98), 10.7, linespacing=1.35)
    line(fig, 0.075, 0.720, "A. Cumulative optimization", 11, weight="bold")
    line(fig, 0.563, 0.720, "B. Scalar FP32 roofline at XL", 11, weight="bold")
    ablation(fig.add_axes([0.242, 0.465, 0.247, 0.225]), size=7.3, compact=True)
    roofline(fig.add_axes([0.606, 0.465, 0.303, 0.225]), size=7.3)
    line(
        fig,
        0.075,
        0.417,
        fill(
            "A shows both order medians and 95% within-round bootstrap intervals. B combines separate XL DRAM profiles with CLI timings. Work counts live multiply/adds and omits the final Q additions.",
            109,
        ),
        9,
        color=MUTED,
        linespacing=1.25,
    )
    for y, heading, body in [
        (
            0.360,
            "Skipping zeros and sharing loads",
            "The combined scalar mapping went from 238.6 ms to 32.6–33.5 ms (7.12–7.33×). Skipping zero stiffness coefficients produced the largest step. Grouping four rows let one load serve several accumulators.",
        ),
        (
            0.270,
            "Instruction selection and numerical cost",
            "Triton lowered the scalar loops to FFMA and the TF32 tiles to HMMA. Plain TF32 failed accuracy probes. Three-product compensation passed, but block-sparse tensor stiffness was 36–40% slower than its matched scalar control. The programmer chose the sparse layout, tiling and precision strategy.",
        ),
        (
            0.159,
            "Data movement and the cost of fusion",
            "Both scalar mappings lie on the bandwidth side of the nominal roofline. Register-resident fusion cut DRAM traffic from 7.58 to 3.58 GB but was 19–20% slower. Its output ownership constrained row sharing and drove 18.5% more executed stiffness FMAs. Separate mappings gave the best measured whole-update time.",
        ),
    ]:
        line(fig, 0.075, y, heading, 10.8, weight="bold")
        line(fig, 0.075, y - 0.023, fill(body, 98), 10.1, linespacing=1.32)
    fig.savefig(OUT / "example-seissol-paper-page.pdf")
    plt.close(fig)


def hardware_mapping_slide() -> Figure:
    fig = slide(
        "Same SeisSol equation, two ways to use the GPU",
        "Stiffness applies a mostly-zero coefficient table to the field in each cell.",
    )
    for x, title, subtitle, body in (
        (
            0.06,
            "Scalar cores",
            "FFMA · one multiply-add per lane",
            "Walk only the nonzero coefficients.\nReuse a field load across four output rows.",
        ),
        (
            0.53,
            "Tensor cores",
            "HMMA · a matrix tile across a warp",
            "Group the work into matrix tiles.\nSkip empty tiles. Occupied tiles still have zeros and padding.",
        ),
    ):
        line(fig, x, 0.715, title, 23, weight="bold", color=BLUE)
        line(fig, x, 0.633, subtitle, 15, weight="bold")
        line(fig, x, 0.572, body, 13, linespacing=1.38)

    full_width = 0.36
    useful_width = full_width * 3920 / 15360
    for x, width, color in ((0.06, useful_width, BLUE), (0.53, full_width, GRID), (0.53, useful_width, BLUE)):
        fig.add_artist(
            Rectangle((x, 0.395), width, 0.034, transform=fig.transFigure, facecolor=color, edgecolor="none")
        )
    line(fig, 0.06, 0.366, "3,920 live coefficient positions", 13, color=MUTED)
    line(fig, 0.53, 0.366, "15,360 tile slots per product · 3,920 are live", 13, color=MUTED)
    line(fig, 0.53, 0.295, "Plain TF32 failed the accuracy checks.", 13)
    line(fig, 0.53, 0.251, "Three dot products per tile met FP32 tolerance.", 13)

    line(
        fig,
        0.06,
        0.152,
        "The validated block-sparse tensor version took 36–40% longer than its matched scalar control at XL.",
        14,
        weight="bold",
        color=BLUE,
    )
    line(
        fig,
        0.06,
        0.079,
        "Stiffness counts cover all three directions for one cell–quantity position. RTX 5060 Ti.",
        10,
        color=MUTED,
    )
    return fig


def case_study_point_slide() -> Figure:
    fig = slide(
        "The paper result is about how we map the work",
        "Three controlled comparisons explain why sparse scalar execution won for this operator.",
    )
    for i, (question, result, interpretation) in enumerate(
        (
            (
                "Does skipping work help?",
                "7.22× faster · original vs optimized scalar",
                "Skipping zero stiffness entries produced the largest gain.",
            ),
            (
                "Does faster math hardware help?",
                "36–40% longer · block-sparse tensor vs matched scalar",
                "The compiler emitted tensor instructions. Tile padding and accuracy added work.",
            ),
            (
                "Does removing scratch help?",
                "53% fewer DRAM bytes · 19–20% longer with fusion",
                "Separate stages could use different tile layouts and reuse more field loads.",
            ),
        )
    ):
        y = 0.724 - i * 0.170
        line(fig, 0.06, y, question, 15.5, weight="bold")
        line(fig, 0.405, y, result, 16, weight="bold", color=BLUE)
        line(fig, 0.405, y - 0.046, interpretation, 12, color=MUTED)
    line(
        fig,
        0.06,
        0.155,
        "Triton chose the instructions for the mapping we expressed.",
        15,
        weight="bold",
    )
    line(
        fig,
        0.06,
        0.106,
        "We chose which coefficients to visit, which data to share, and how to meet the accuracy target.",
        13,
    )
    return fig


def optimization_summary() -> Figure:
    fig = slide(
        "Why the fastest SeisSol mapping stayed scalar",
        "Sparse stiffness and sparse flux in separate stages · 238.6 → 33.0 ms · 7.22× at FP32 XL",
    )
    line(fig, 0.06, 0.75, "Cumulative changes", 17, weight="bold", color=BLUE)
    for i, (change, result) in enumerate(
        (
            ("Stiffness FMA", "≈0.2% faster"),
            ("Skip zero stiffness entries", "238 → 49 ms"),
            ("Chunk cells and tune tiles", "49 → 43 ms"),
            ("Share loads across four rows", "43 → 35 ms"),
            ("Sparse flux", "35 → 33 ms"),
            ("16-cell scratch layout", "1–2% slower"),
            ("Consecutive column runs", "0.5–2.9% faster"),
        )
    ):
        y = 0.676 - i * 0.068
        line(fig, 0.06, y, change, 14, weight="bold" if i in (1, 4) else "normal")
        line(fig, 0.355, y, result, 14, color=GOLD if i == 5 else INK)

    for y, title, body in (
        (
            0.75,
            "Tensor cores executed the kernel",
            "Plain TF32 failed FP32 checks. Compensated TF32\n"
            "passed, but used three products per tile, including\n"
            "zeros and padding. Block-sparse tensor stiffness\n"
            "took 36–40% longer than its scalar control.",
        ),
        (
            0.545,
            "Sparse flux stayed in",
            "Only 24 of 81 coefficients per direction are live.\n"
            "Skipping the zeros saved 4–5%. Flux FMA changed\n"
            "sign across rounds, so we kept it off.",
        ),
        (
            0.34,
            "The other rewrites lost time",
            "Fusion cut DRAM traffic by 53% and ran 19–20%\n"
            "slower. Scratch compaction and eight-row sharing\n"
            "also lost overall to their controls.",
        ),
    ):
        line(fig, 0.545, y, title, 16, weight="bold", color=BLUE)
        line(fig, 0.545, y - 0.049, body, 13.5, linespacing=1.35)
    line(
        fig,
        0.06,
        0.087,
        "442,500 cells · RTX 5060 Ti · Whole-update GPU timings · Changes compared with the preceding step or their matched scalar control",
        9.5,
        color=MUTED,
    )
    return fig


def port_analysis_slide() -> Figure:
    fig = slide(
        "Why three original Triton ports lost to Numba",
        "Validated XL runtimes on RTX 5060 Ti and 48-core EPYC 9654 · same workloads and precision",
    )
    line(fig, 0.06, 0.754, "What the sources show", 17, weight="bold", color=BLUE)
    line(fig, 0.545, 0.754, "What transfers from SeisSol", 17, weight="bold", color=BLUE)
    for x, entries in (
        (
            0.06,
            (
                (
                    "LS3DF · 8.12 s vs 0.55–0.57 s",
                    "Numba calls BLAS. The original GPU port uses scalar\n"
                    "reductions for three dense products. Two products\n"
                    "dominate the work and offer reuse across outputs.",
                ),
                (
                    "Gaussian elimination · 2.16 s vs 0.95 s",
                    "12,612 launches across 6,306 pivots. The update grid\n"
                    "stays full-size while the active matrix shrinks. About\n"
                    "two-thirds of the update positions are masked.",
                ),
                (
                    "Iterative refinement · 1.86 s vs 1.09–1.10 s",
                    "17,999 launches before the first solve. The update\n"
                    "grid also stays full-size. Each refinement step reads\n"
                    "the convergence flag on the host.",
                ),
            ),
        ),
        (
            0.545,
            (
                (
                    "Reuse tiled operands and narrow the work",
                    "LS3DF: test tiled GEMM against GPU BLAS. Gaussian\n"
                    "and refinement: shrink the trailing grids first, then\n"
                    "block several pivots with a tiled matrix update.",
                ),
                (
                    "Skip known zeros in batched SeisSol GEMM",
                    "Reuse sparse flux traversal for the 24 live weights.\n"
                    "The ideal full-field traffic time is 9.2 ms, close to\n"
                    "the measured 10.7 ms, so expect limited headroom.",
                ),
                (
                    "Model data movement before changing tiles",
                    "Row reduction and portfolio each read a 2.15 GB\n"
                    "matrix. One pass costs 4.8 ms at nominal bandwidth,\n"
                    "versus about 5.4–5.5 ms for the full call.",
                ),
            ),
        ),
    ):
        for i, (heading, body) in enumerate(entries):
            y = 0.684 - i * 0.184
            line(fig, x, y, heading, 14, weight="bold")
            line(fig, x, y - 0.045, body, 13, linespacing=1.3)
    line(
        fig,
        0.06,
        0.105,
        "Times are whole-call medians. Source counts describe the mapping. Stage profiles would quantify how much each mechanism costs.",
        10,
        color=MUTED,
    )
    return fig


def deck(rows: list[dict[str, float | int | str]]) -> None:
    complete = sum(all(r["status"] == "validated" for r in rows if r["kernel"] == name) for name in PORTS)
    gpu_wins = sum(
        all(r["status"] == "validated" and float(r["ci95_low"]) > 1 for r in rows if r["kernel"] == name)
        for name in PORTS
    )
    cpu_wins = sum(
        all(r["status"] == "validated" and float(r["ci95_high"]) < 1 for r in rows if r["kernel"] == name)
        for name in PORTS
    )
    portfolio_subtitle = (
        f"{gpu_wins} favor Triton, {cpu_wins} favor Numba, and {complete - gpu_wins - cpu_wins} are near parity."
        if complete == len(PORTS)
        else f"{complete} of {len(PORTS)} workloads have two validated XL Triton series."
    )
    measurement = "FP32 XL · 442,500 cells · RTX 5060 Ti · 20 retained calls per arm and series after one warmup."
    with PdfPages(
        OUT / "team-update.pdf", metadata={"Title": "Triton for scientific computing | SeisSol team update"}
    ) as pdf:

        def finish(fig: Figure) -> None:
            pdf.savefig(fig)
            plt.close(fig)

        fig = slide(
            "What makes Triton useful for scientific computing?",
            "Five case studies can answer one question with a common experiment design.",
        )
        for i, (case, role) in enumerate(
            [
                ("SeisSol", "Instruction selection, sparsity, and numerical accuracy"),
                ("LavaMD", "Optimization gains and development effort"),
                ("Sparse computation", "Implementation effort and practical value"),
                ("Quantum ESPRESSO", "Triton stages around FFT library calls"),
                ("CloudSC", "Sequential dependencies and temporary state"),
            ]
        ):
            y = 0.71 - i * 0.09
            line(fig, 0.060, y, case, 17, weight="bold")
            line(fig, 0.33, y, role, 17)
        line(
            fig,
            0.06,
            0.20,
            "Shared methods → matched evidence within each case → conclusions across cases",
            19,
            color=BLUE,
            weight="bold",
        )
        line(fig, 0.06, 0.115, "Eliisabet · team discussion · 10 December 2026", 11, color=MUTED)
        finish(fig)

        fig = slide(
            "SeisSol is a mapping problem",
            "One volume update applies three shared directional operators to every mesh cell.",
        )
        line(fig, 0.07, 0.72, "Q[cell] += Σd (K[d] @ I[cell]) @ star[d]", 23, family="monospace")
        line(
            fig,
            0.07,
            0.58,
            "84 basis functions × 9 physical quantities  ·  3 directions  ·  3,920 of 21,168 stiffness entries live",
            15,
        )
        line(
            fig,
            0.07,
            0.435,
            "Pack coefficients  →  sparse stiffness  →  chunk scratch  →  sparse flux  →  Q += update",
            17,
            weight="bold",
            color=BLUE,
        )
        line(fig, 0.07, 0.315, "One stiffness program shares I loads across four rows. A chunk holds 2,560 cells.", 15)
        line(fig, 0.07, 0.215, "Compiler  ·  scalar FFMA or tensor HMMA for the expressed mapping and precision", 15)
        line(
            fig,
            0.07,
            0.145,
            "Programmer  ·  sparse traversal, row grouping, tiles, layout, and precision compensation",
            15,
        )
        finish(fig)

        finish(hardware_mapping_slide())
        finish(case_study_point_slide())

        fig = slide(
            "Skipping zero stiffness drove the largest gain",
            "The combined stack moves the whole update from 238.6 ms to 32.6–33.5 ms.",
        )
        ablation_speedup(fig.add_axes([0.087, 0.245, 0.876, 0.51]), 10)
        line(
            fig,
            0.057,
            0.095,
            measurement
            + "\nSeparate trials use the speedup of their matched control × control time / trial time. Whiskers show 95% bootstrap intervals or the flux-FMA round range.",
            10,
            color=MUTED,
        )
        finish(fig)

        finish(optimization_summary())

        fig = slide(
            "The faster mapping moves more bytes",
            "The XL fusion experiment adds measured DRAM traffic to the roofline.",
        )
        roofline(fig.add_axes([0.11, 0.19, 0.57, 0.57]), 13)
        line(fig, 0.71, 0.72, "53 FLOP/byte", 24, weight="bold")
        line(fig, 0.71, 0.655, "Scalar compute / bandwidth crossover", 11, color=MUTED)
        line(fig, 0.71, 0.54, "7.58 → 3.58 GB", 23, weight="bold")
        line(fig, 0.71, 0.475, "Measured DRAM traffic after fusion", 11, color=MUTED)
        line(fig, 0.71, 0.37, "33 → 40 ms", 23, weight="bold")
        line(fig, 0.71, 0.305, "Whole-update runtime", 11, color=MUTED)
        line(
            fig,
            0.055,
            0.082,
            "RTX 5060 Ti · FP32 XL · useful FLOPs count live products and accumulations.\nPoints use separate XL counter and timing runs. The dashed roof is a bandwidth sensitivity estimate.",
            10,
            color=MUTED,
        )
        finish(fig)

        fig = slide(
            "Tensor execution and fusion both ran slower",
            "Each rewrite is compared with its own matched scalar control.",
        )
        contrasts(fig.add_axes([0.27, 0.25, 0.66, 0.49]))
        line(
            fig,
            0.06,
            0.155,
            "Three TF32 products recovered accuracy. Fusion removed scratch. Flux FMA changed direction between rounds.",
            12,
        )
        line(fig, 0.06, 0.087, measurement + "  95% within-series ratio intervals.", 9.7, color=MUTED)
        finish(fig)

        fig = slide(
            "The original ports against 48-core Euler Numba",
            portfolio_subtitle + " LU was retired upstream.",
        )
        portfolio_bars(fig.add_axes([0.112, 0.235, 0.825, 0.52]), rows, size=11)
        line(
            fig,
            0.058,
            0.092,
            "RTX 5060 Ti vs Euler AMD EPYC 9654 (EPYC 7742 for SeisSol batched GEMM) · 48 physical CPU cores · XL\nBars average the two series medians. Upload and preparation are outside timing. All bars share a linear axis starting at zero.",
            9.7,
            color=MUTED,
        )
        finish(fig)

        finish(port_analysis_slide())

        fig = slide(
            "How this becomes a paper contribution",
            "Use the SeisSol evidence to connect operator structure, compiler decisions, and runtime.",
        )
        for i, (head, body) in enumerate(
            [
                (
                    "Keep the main claim local",
                    "The fastest validated SeisSol mapping exposed sparse work and kept separate tiles for stiffness and flux.",
                ),
                (
                    "Test transfer as a hypothesis",
                    "Batched SeisSol GEMM shares the sparse flux pattern. LS3DF has rectangular dense products with a different tile tradeoff.",
                ),
                (
                    "Agree on the common protocol",
                    "Use common captions, timing boundaries and validation. Keep the nine-port chart as breadth evidence.",
                ),
                (
                    "Agree on the common discussion",
                    "Distinguish algorithm choices, compiler behavior, numerical constraints and programming work across the five cases.",
                ),
            ]
        ):
            y = 0.725 - i * 0.149
            line(fig, 0.06, y, head, 17, weight="bold", color=BLUE)
            line(fig, 0.06, y - 0.050, body, 14)
        finish(fig)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("gpu_archive", type=Path, help="Dense XL Triton archive containing ledger.db")
    args = parser.parse_args()
    style.apply()
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.grid": False, "pdf.fonttype": 42, "savefig.bbox": None})
    rows = portfolio_rows(args.gpu_archive)
    save_figure(
        "xl-cumulative-ablation",
        ablation,
        [0.285, 0.22, 0.64, 0.69],
        "FP32 XL · RTX 5060 Ti · circles forward, squares reverse · 20 samples each · 95% bootstrap intervals",
    )
    save_figure(
        "xl-cumulative-speedup",
        ablation_speedup,
        [0.087, 0.245, 0.876, 0.63],
        "FP32 XL · RTX 5060 Ti · Separate trials use the speedup of their matched control × control time / trial time.\n20 retained calls per arm and round · 95% bootstrap intervals except the flux-FMA range across rounds",
        figsize=(13, 5.6),
        size=10,
    )
    save_figure(
        "xl-roofline",
        roofline,
        [0.135, 0.21, 0.81, 0.70],
        "FP32 XL · RTX 5060 Ti · measured DRAM bytes from separate runs · theoretical roofs",
    )
    save_figure(
        "xl-matched-rewrites",
        contrasts,
        [0.31, 0.23, 0.62, 0.66],
        "FP32 XL · RTX 5060 Ti · same-round scalar control in each experiment · 95% bootstrap intervals",
    )
    save_figure(
        "xl-dense-ports-vs-numba",
        portfolio_bars,
        [0.105, 0.235, 0.84, 0.57],
        "XL · Bars average the two series medians · Linear scale starting at zero · Lower is faster",
        figsize=(12, 5.5),
        rows=rows,
    )
    save_figure(
        "xl-dense-ports-runtime",
        portfolio_runtime,
        [0.34, 0.23, 0.60, 0.68],
        "XL · circles series 1, squares series 2 · synchronized host clock · 95% bootstrap intervals",
        rows=rows,
    )
    paper_page()
    summary = optimization_summary()
    summary.savefig(OUT / "seissol-optimization-summary.pdf")
    summary.savefig(OUT / "seissol-optimization-summary.png", dpi=180)
    plt.close(summary)
    analysis = port_analysis_slide()
    analysis.savefig(OUT / "xl-port-analysis.pdf")
    analysis.savefig(OUT / "xl-port-analysis.png", dpi=180)
    plt.close(analysis)
    with PdfPages(OUT / "seissol-hardware-and-paper-point.pdf") as pdf:
        for page in (hardware_mapping_slide(), case_study_point_slide()):
            pdf.savefig(page)
            plt.close(page)
    deck(rows)


if __name__ == "__main__":
    main()
