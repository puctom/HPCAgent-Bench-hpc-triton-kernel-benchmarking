"""Roofline CSVs for the QE kernels (input of team_plots/roofline.py): USEFUL flops counted by hand, DRAM bytes from
Nsight Compute (profile.sh counts, one timed call through the harness path), times from canon.db.

    uv run python <this folder>/dwarf_roofline.py        # writes figures/vexx_roofline.csv, figures/dwarf_roofline.csv

Useful flops per call (complex arithmetic: add 2, multiply 6 flop; a 3-D complex FFT of N points 5 N log2 N):
  vloc_psi_k_acc: m * (2 * 5 N log2 N + 6 N)                       (2 FFTs and the V multiply per band)
  vexx_k:         (2 m nbnd + 2 m) * 5 N log2 N + m nbnd * 20 N     (2 FFTs per pair, 1 per band before and after;
                  pair density 8 N, Coulomb factor 4 N, accumulate 8 N per pair)
cegterg is left out: it is latency-bound (host syncs, 72 x 72 eigenproblems), a roofline says nothing about it.
"""

import json
import math
import pathlib
import sqlite3
import sys

VDIR = pathlib.Path(__file__).resolve().parent
REPO = VDIR.parents[5]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(VDIR))
import slides as S  # noqa: E402
from team_plots import stats  # noqa: E402

SIZE = {"qe_vexx_k": {"M": (48, 16, 16), "L": (78, 33, 33), "XL": (80, 34, 34)},
        "qe_vloc_psi_k_acc": {"M": (27, 27), "L": (60, 145), "XL": (132, 225)}}


def useful(kernel, preset):
    if kernel == "qe_vloc_psi_k_acc":
        g, m = SIZE[kernel][preset]
        n = g**3
        return m * (2 * 5 * n * math.log2(n) + 6 * n)
    g, nb, m = SIZE[kernel][preset]
    n = g**3
    return (2 * m * nb + 2 * m) * 5 * n * math.log2(n) + m * nb * 20 * n


def dram(prof, v, preset):
    r = S.ncu_rows(REPO / f"results/{prof}/ncu_counts_{v}_{preset}_fp64.csv", lambda n: "x")
    return sum(S.val(x, "dram__bytes_op_read.sum") + S.val(x, "dram__bytes_op_write.sum") for x in r) if r else None


def main():
    out = VDIR / "figures"
    rows_v = ["label,flops,bytes,ms,ms_lo,ms_hi,group"]
    ctv = S.canon("qe_vexx_k")
    for v, p in (("v0_baseline", "M"), ("v3_bandblock", "M"), ("v3_bandblock", "L"), ("v3_bandblock", "XL")):
        b = dram("qe_vexx_k_prof", v, p)
        run = v.split("_")[0]
        if b and (run, p) in ctv:
            t = ctv[(run, p)]
            rows_v.append(f"{run} {p},{useful('qe_vexx_k', p):.6g},{b:.6g},{t[0]:.6g},{t[1]:.6g},{t[2]:.6g},{p}")
    (out / "vexx_roofline.csv").write_text("\n".join(rows_v) + "\n")
    # dwarf: best versions, times from canon.db (median + CI), group = kernel
    rows = ["label,flops,bytes,ms,ms_lo,ms_hi,group"]
    pts = [("qe_vloc_psi_k_acc", "vloc_prof", "v5_lean", "v5", ("M", "L")),
           ("qe_vexx_k", "qe_vexx_k_prof", "v3_bandblock", "v3", ("M", "L", "XL"))]
    for k, prof, v, run, presets in pts:
        ct = S.canon(k)
        for p in presets:
            b = dram(prof, v, p)
            if b is None or (run, p) not in ct:
                continue
            t = ct[(run, p)]
            name = "vloc" if "vloc" in k else "vexx_k"
            rows.append(f"{name} {p},{useful(k, p):.6g},{b:.6g},{t[0]:.6g},{t[1]:.6g},{t[2]:.6g},{name}")
    (out / "dwarf_roofline.csv").write_text("\n".join(rows) + "\n")
    print("\n".join(rows_v), "\n", "\n".join(rows))


if __name__ == "__main__":
    main()
