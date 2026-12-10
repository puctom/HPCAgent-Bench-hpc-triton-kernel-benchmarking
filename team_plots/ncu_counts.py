"""Flops and DRAM bytes of one call from an Nsight Compute export, as a row for roofline.py.

Profile ONE call of your kernel (all its GPU kernels) with the counters the roofline needs, export them as CSV,
then sum them here:

    ncu --metrics dram__bytes_op_read.sum,dram__bytes_op_write.sum,gpu__time_duration.sum,\
sm__sass_thread_inst_executed_op_fadd_pred_on.sum,sm__sass_thread_inst_executed_op_fmul_pred_on.sum,\
sm__sass_thread_inst_executed_op_ffma_pred_on.sum,sm__sass_thread_inst_executed_op_dadd_pred_on.sum,\
sm__sass_thread_inst_executed_op_dmul_pred_on.sum,sm__sass_thread_inst_executed_op_dfma_pred_on.sum \
        -o myrun python my_one_call.py
    ncu --import myrun.ncu-rep --csv --page raw > myrun.csv
    python team_plots/ncu_counts.py myrun.csv --label v3 --precision fp64 [--ms 765.0]

Prints ``label,flops,bytes,ms``. flops = add + mul + 2 * fma thread instructions of the precision; bytes = DRAM
read + write; ms = ``--ms`` (use the harness median: the profiled run is slowed down by ncu) or else the summed
kernel time (GPU time only, without launch gaps).

WARNING: these are EXECUTED flops. ncu counts every fp instruction any thread ran, including lanes that redo the
same work as other lanes, padded / masked elements and recomputation, each as often as it ran. Compare them with
the useful flops counted by hand from the algorithm before plotting (see team_plots/README.md, "Roofline"): a big
gap means wasted work, and a roofline of executed flops can put a slow memory-bound kernel next to the compute roof.
"""

import argparse
import csv
import pathlib

UNIT = {
    "": 1,
    "byte": 1,
    "Kbyte": 1e3,
    "Mbyte": 1e6,
    "Gbyte": 1e9,
    "Tbyte": 1e12,
    "KB": 1e3,
    "MB": 1e6,
    "GB": 1e9,
    "inst": 1,
    "Kinst": 1e3,
    "Minst": 1e6,
    "Ginst": 1e9,
    "nsecond": 1e-9,
    "ns": 1e-9,
    "usecond": 1e-6,
    "us": 1e-6,
    "msecond": 1e-3,
    "ms": 1e-3,
    "second": 1,
    "s": 1,
}


def totals(path: str, precision: str) -> dict:
    """Sum the counters over every kernel row of the export (ncu --csv --page raw: header, units, one row per
    kernel), converted to flops, bytes and seconds."""
    lines = [ln for ln in pathlib.Path(path).read_text().splitlines() if ln.startswith('"')]  # skip ncu log lines
    head, units, *data = list(csv.reader(lines))
    col = {name: i for i, name in enumerate(head)}

    def total(metric: str) -> float:
        i = col[metric]
        scale = UNIT.get(units[i].strip())
        if scale is None:
            raise ValueError(f"unknown unit {units[i]!r} of {metric}")
        return sum(float(r[i].replace(",", "")) * scale for r in data if r[i].strip() not in ("", "n/a"))

    p = "sm__sass_thread_inst_executed_op_" + ("d" if precision == "fp64" else "f")
    flops = total(p + "add_pred_on.sum") + total(p + "mul_pred_on.sum") + 2 * total(p + "fma_pred_on.sum")
    return {
        "kernels": len(data),
        "flops": flops,
        "bytes": total("dram__bytes_op_read.sum") + total("dram__bytes_op_write.sum"),
        "seconds": total("gpu__time_duration.sum"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", help="ncu --csv --page raw export")
    ap.add_argument("--label", required=True)
    ap.add_argument("--precision", choices=("fp32", "fp64"), required=True)
    ap.add_argument("--ms", type=float, help="time of one call (default: summed kernel time)")
    a = ap.parse_args()
    t = totals(a.csv, a.precision)
    ms = a.ms if a.ms is not None else t["seconds"] * 1e3
    print(f"{a.label},{t['flops']:.0f},{t['bytes']:.0f},{ms:.4f}")


if __name__ == "__main__":
    main()
