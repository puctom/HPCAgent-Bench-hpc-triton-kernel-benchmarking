import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hpcagent_bench.stats import palette, style


def main() -> None:
    out = Path(__file__).resolve().parent
    table = pd.read_csv(out / "runtimes.csv")
    assert len(table) == 48
    assert (table.n == 40).all()
    presets = ["S", "M", "L"]
    variants = ["naive", "optimized"]
    labels = ["Naive Triton", "Optimized Triton"]
    colors = [palette.framework_color("triton"), palette.darken(palette.framework_color("triton"), 2)]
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
                    bars = ax.bar(positions, values, width=0.31, color=colors[i], hatch="//" if i == 0 else None)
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
