import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hpcagent_bench.stats import style


def runtime_figure(table: pd.DataFrame, out: Path) -> None:
    presets = ["S", "M", "L"]
    variants = ["numpy", "numba", "naive", "optimized"]
    labels = ["NumPy (CPU)", "Numba (CPU)", "Naive Triton (GPU)", "Optimized Triton (GPU)"]
    colors = ["#5596D1", "#47AA86", "#EBA4C4", "#C04E88"]
    data = table[(table.scope == "call") & (table["mode"] == "pattern")].copy()
    keys = list(zip(data.preset, data.variant, strict=True))
    assert len(keys) == 12 and set(keys) == {(p, v) for p in presets for v in variants}
    assert (data.n == 40).all()
    assert np.isfinite(data[["median_ms", "q25_ms", "q75_ms"]]).all().all()
    assert (data.q25_ms > 0).all()
    style.apply()
    fig, ax = plt.subplots(figsize=(11, 5.8))
    for i, (variant, label, color) in enumerate(zip(variants, labels, colors, strict=True)):
        rows = data[data.variant == variant].set_index("preset").loc[presets]
        x = np.arange(3) + (i - 1.5) * 0.20
        ax.bar(x, rows.median_ms, width=0.18, color=color, label=label)
        ax.errorbar(
            x, rows.median_ms,
            yerr=[rows.median_ms - rows.q25_ms, rows.q75_ms - rows.median_ms],
            fmt="none", ecolor=style.INK, capsize=2, linewidth=0.7,
        )
        for position, value, high in zip(x, rows.median_ms, rows.q75_ms, strict=True):
            ax.text(position, high * 1.13, f"{value:,.2f}", ha="center", va="bottom", fontsize=9)
    assert len(ax.patches) == 12
    ax.set_xticks(np.arange(3), ["S\nbatch 1,024", "M\nbatch 32,768", "L\nbatch 181,525"], fontsize=11)
    ax.set_yscale("log")
    ax.set_ylim(data.q25_ms.min() * 0.6, data.q75_ms.max() * 2.2)
    ax.set_ylabel("Call runtime (ms, log scale)")
    ax.grid(axis="y", alpha=0.2)
    fig.suptitle("SeisSol tensor contraction · Original coefficients", fontsize=15)
    handles, legend_labels = ax.get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="lower center", bbox_to_anchor=(0.5, 0.14), ncol=4, fontsize=9, frameon=False)
    fig.text(
        0.5, 0.025,
        "GPU: RTX 5060 Ti · CPU: Xeon E5-2680 v4, 3 threads · float64\n"
        "Original coefficient sparsity. Median + IQR, 40 samples per case.\n"
        "Call includes internal allocations and launches; input setup/transfers, compilation and output download excluded.",
        ha="center", fontsize=8,
    )
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.30, top=0.89)
    style.save(fig, out / "runtimes_original_pattern", fixed=True)
    plt.close(fig)
    data.to_csv(out / "runtimes_original_pattern.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime-only", action="store_true")
    args = parser.parse_args()
    out = Path(__file__).resolve().parent
    table = pd.read_csv(out / "runtimes.csv")
    assert len(table) == 48
    assert (table.n == 40).all()
    runtime_figure(table, out)
    if args.runtime_only:
        return
    presets = ["S", "M", "L"]
    variants = ["naive", "optimized"]
    labels = ["Naive Triton", "Optimized Triton"]
    colors = ["#5596D1", "#DE79AA"]
    ratios = []
    style.apply()
    for scope in ["call", "setup_and_call"]:
        for mode in ["pattern", "dense"]:
            data = table[(table.scope == scope) & (table["mode"] == mode)].set_index(["preset", "variant"])
            assert len(data) == 12
            fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.8), sharey=True)
            handles = []
            for ax, baseline, name in zip(axes, ["numpy", "numba"], ["NumPy", "Numba"], strict=True):
                for i, variant in enumerate(variants):
                    values = [
                        data.loc[(p, baseline), "median_ms"] / data.loc[(p, variant), "median_ms"] for p in presets
                    ]
                    positions = np.arange(3) + (i - 0.5) * 0.34
                    bars = ax.bar(positions, values, width=0.31, color=colors[i])
                    if baseline == "numpy":
                        bars[0].set_label(labels[i])
                        handles.append(bars[0])
                    for p, x, value in zip(presets, positions, values, strict=True):
                        ax.text(x, value * 1.10, f"{value:.2f}x", ha="center", va="bottom", fontsize=10)
                        ratios.append(
                            dict(scope=scope, mode=mode, preset=p, baseline=baseline, variant=variant, speedup=value)
                        )
                ax.set_title(f"Speedup over {name}", fontsize=14)
                ax.set_xticks(np.arange(3), ["S\nbatch 1,024", "M\nbatch 32,768", "L\nbatch 181,525"], fontsize=10)
                ax.set_yscale("log")
                ax.axhline(1, color=style.MUTED, linestyle="--", linewidth=0.8)
                ax.grid(axis="y", alpha=0.2)
                ax.margins(y=0.25)
                assert len(ax.patches) == 6
            axes[0].set_ylabel("Speedup (x, log scale)")
            title = "Original sparse coefficients" if mode == "pattern" else "Fully dense coefficients"
            fig.suptitle(f"SeisSol tensor contraction · {title}", fontsize=14)
            style.legend_below(fig, handles, ncol=2, y=0.14, fontsize=10)
            boundary = (
                "Call only; input setup/transfers excluded."
                if scope == "call"
                else "Input setup/copies/transfers + call."
            )
            caption = (
                "GPU: RTX 5060 Ti · CPU: Xeon E5-2680 v4, 3 threads · float64\n"
                f"Ratios of median host-clock runtimes, 40 samples each. {boundary} "
                "Compilation and output download excluded."
            )
            fig.text(0.5, 0.025, caption, ha="center", fontsize=7)
            fig.subplots_adjust(left=0.09, right=0.98, bottom=0.29, top=0.82, wspace=0.13)
            stem = "speedups_original_pattern" if mode == "pattern" else "speedups_fully_dense"
            if scope != "call":
                stem += "_with_setup"
            style.save(fig, out / stem, fixed=True)
            plt.close(fig)
    pd.DataFrame(ratios).to_csv(out / "speedups.csv", index=False)
    (out / "layout.json").write_text(
        json.dumps({"panels": ["NumPy baseline", "Numba baseline"], "series": labels, "presets": presets}, indent=2)
        + "\n"
    )


if __name__ == "__main__":
    main()
