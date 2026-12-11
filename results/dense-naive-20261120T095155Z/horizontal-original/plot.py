import argparse
import json
import sqlite3
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hpcagent_bench.stats import palette, style


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("preset")
    args = parser.parse_args()
    per_round = 20 if args.preset == "S" else 10
    count = 2 * per_round
    names = json.loads((args.out / "kernels.json").read_text())
    c = sqlite3.connect(f"file:{args.out / 'ledger.db'}?mode=ro", uri=True)
    c.row_factory = sqlite3.Row
    raw = []
    hashes = {}
    for row in c.execute("select * from measurements where preset=? order by started_at", (args.preset,)):
        assert row["status"] == "ok"
        assert row["validated"] == 1
        meta = json.loads(row["metadata"])
        key = (row["kernel"], row["preset"])
        assert hashes.setdefault(key, meta["options"]["input_hashes"]) == meta["options"]["input_hashes"]
        raw.extend(
            dict(
                kernel=row["kernel"],
                preset=row["preset"],
                variant=row["impl"],
                run=row["run"],
                sample_index=sample["sample_index"],
                host_ms=sample["host_ms"],
                device_ms=sample["device_ms"],
                cpu=meta["cpu"],
                gpu=row["gpu"],
            )
            for sample in c.execute("select * from timing_samples where measurement_id=?", (row["measurement_id"],))
        )
    samples = pd.DataFrame(raw)
    samples.to_csv(args.out / f"raw_samples_{args.preset}.csv", index=False)
    samples = samples[samples.sample_index < per_round].copy()
    samples.to_csv(args.out / f"samples_{args.preset}.csv", index=False)
    table = []
    for (kernel, variant), g in samples.groupby(["kernel", "variant"]):
        assert len(g) == count, (kernel, variant, len(g))
        assert g["run"].nunique() == 2, (kernel, variant)
        table.append(
            dict(
                kernel=kernel,
                variant=variant,
                n=len(g),
                median_ms=g.host_ms.median(),
                q25_ms=g.host_ms.quantile(0.25),
                q75_ms=g.host_ms.quantile(0.75),
            )
        )
    table = pd.DataFrame(table)
    assert len(table) == 30, "Need all ten ports and all three implementations."
    table.to_csv(args.out / f"runtimes_{args.preset}.csv", index=False)
    style.apply()
    variants = ["numpy", "numba", "triton"]
    labels = ["NumPy (CPU)", "Numba (CPU)", "Naive Triton (GPU)"]
    colors = [palette.framework_color(v) for v in variants]
    fig, ax = plt.subplots(figsize=(13, 7))
    y = np.arange(10)
    for i, variant in enumerate(variants):
        rows = table[table.variant == variant].set_index("kernel").loc[names]
        pos = y + (i - 1) * 0.23
        ax.barh(pos, rows.median_ms, height=0.21, color=colors[i], label=labels[i])
        ax.errorbar(
            rows.median_ms,
            pos,
            xerr=[rows.median_ms - rows.q25_ms, rows.q75_ms - rows.median_ms],
            fmt="none",
            ecolor=style.INK,
            capsize=2,
            lw=0.7,
        )
        for p, v, high in zip(pos, rows.median_ms, rows.q75_ms, strict=True):
            ax.text(high * 1.15, p, f"{v:.3g}", va="center", fontsize=8)
    ax.set_yticks(y, names, fontfamily="DejaVu Sans Mono", fontsize=10)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(table.q25_ms.min() * 0.55, table.q75_ms.max() * 4)
    ax.set_xlabel("Call runtime (ms, log scale)")
    ax.grid(axis="x", alpha=0.2)
    fig.suptitle(f"Ten naive Triton ports vs NumPy / Numba · {args.preset} preset", fontsize=15)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=3, fontsize=10)
    hardware = f"CPU: {samples.iloc[0].cpu} (3 threads) · GPU: {next(x for x in samples.gpu if x)}"
    footer = (
        hardware
        + f"\nOriginal inputs; fp64 request (CoMet integer / refinement mixed precision). Median + IQR, {count} warm samples.\nCompilation, input setup/transfers and output download excluded."
    )
    fig.text(0.5, 0.015, footer, ha="center", fontsize=8)
    fig.subplots_adjust(left=0.29, right=0.97, top=0.90, bottom=0.24)
    style.save(fig, args.out / f"runtimes_{args.preset}", fixed=True)
    plt.close(fig)
    ratio = []
    fig, ax = plt.subplots(figsize=(13, 7))
    for i, base in enumerate(["numpy", "numba"]):
        reference = table[table.variant == base].set_index("kernel").loc[names].median_ms
        gpu = table[table.variant == "triton"].set_index("kernel").loc[names].median_ms
        values = reference / gpu
        pos = y + (i - 0.5) * 0.28
        ax.barh(pos, values, height=0.25, color=colors[i], label=f"Naive Triton speedup over {labels[i]}")
        for p, v, name in zip(pos, values, names, strict=True):
            ax.text(v * 1.12, p, f"{v:.3g}x", va="center", fontsize=8)
            ratio.append(
                dict(
                    kernel=name,
                    preset=args.preset,
                    baseline=base,
                    speedup=v,
                    baseline_ms=reference[name],
                    naive_ms=gpu[name],
                )
            )
    ratios = pd.DataFrame(ratio)
    ratios.to_csv(args.out / f"speedups_{args.preset}.csv", index=False)
    ax.set_yticks(y, names, fontfamily="DejaVu Sans Mono", fontsize=10)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.axvline(1, color=style.MUTED, ls="--", lw=1)
    ax.set_xlim(ratios.speedup.min() * 0.5, ratios.speedup.max() * 4)
    ax.set_xlabel("Baseline runtime / naive Triton runtime (x, log scale)")
    ax.grid(axis="x", alpha=0.2)
    fig.suptitle(f"Ten naive Triton ports · speedup over NumPy / Numba · {args.preset}", fontsize=15)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2, fontsize=9)
    fig.text(
        0.5,
        0.015,
        hardware
        + f"\nRatio of median host-clock runtimes; {count} samples per implementation.\nOriginal inputs; compilation, setup/transfers and output download excluded. Below 1x means slower than the CPU baseline.",
        ha="center",
        fontsize=8,
    )
    fig.subplots_adjust(left=0.29, right=0.97, top=0.9, bottom=0.24)
    style.save(fig, args.out / f"speedups_{args.preset}", fixed=True)
    plt.close(fig)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
