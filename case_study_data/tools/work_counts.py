"""Useful work of one call per kernel at XL, for the roofline's x and y axes. CPU only (builds the harness's own XL
inputs); runs inside the profile job.

For every kernel, two kinds of quantity:
* io_bytes: every array argument of the entry function read once, every output written once. The same simple model
  for every kernel; it ignores re-reads an algorithm cannot avoid (an iterative solver reads its matrix every step).
* useful_flops and compulsory_bytes: the algorithm's own count, per kernel (formulas below, with their sources).
  These are what a roofline of "useful" performance plots; executed counts come from the profiles instead.

    python case_study_data/tools/work_counts.py --out raw/work/work_counts.json
"""

import argparse
import importlib
import inspect
import json
import math
import sys

import numpy as np

from manifest import load


def entry_arrays(kernel: str, datatype: str) -> tuple[dict, dict, tuple]:
    """(inputs by name, the entry's array args by name, output arg names) from the harness's own XL draw."""
    from hpcagent_bench.categories import Preset
    from hpcagent_bench.frameworks.benchmark import Benchmark

    bench = Benchmark(kernel)
    data = bench.get_data(Preset.XL, datatype)
    module = importlib.import_module(bench.impl_module("numpy"))
    params = inspect.signature(getattr(module, bench.spec.func_name)).parameters
    arrays = {n: data[n] for n in params if n in data and isinstance(data[n], np.ndarray)}
    return data, arrays, tuple(bench.spec.output_args)


def io_bytes(arrays: dict, outputs: tuple) -> float:
    return float(sum(a.nbytes for a in arrays.values()) + sum(arrays[o].nbytes for o in outputs if o in arrays))


def lavamd(d: dict) -> list:
    ppb = int(d["particles_per_box"])
    pairs = ppb * ppb * int(np.sum(1 + np.asarray(d["neighbor_counts"], dtype=np.int64)))
    return [
        ("pairs", pairs, "pair", "particles_per_box^2 * sum over boxes of (1 + neighbor_count): home box included"),
        ("useful_flops", 21 * pairs, "flop",
         "21 per pair, from lavamd_numpy.lavamd: r2 = 7 (3 mul + 4 add/sub), u2 1, fs 1, dx/dy/dz 3, q*vij 1, "
         "q*fs once + 3 mul, 4 sums; the exp counted separately (special_ops)"),
        ("special_ops", pairs, "exp", "one exp per pair"),
    ]


def vloc(d: dict) -> list:
    m, n, nnr = int(d["m"]), int(d["n"]), int(d["nnr"])
    fft = 5 * nnr * math.log2(nnr)
    return [
        ("useful_flops", m * (2 * fft + 2 * nnr + 2 * n), "flop",
         f"per band (m={m}): 2 complex 3-D FFTs of nnr={nnr} points at 5 N log2 N each, the multiply by real v "
         f"(2 per point), hpsi += psi (2 per plane wave, n={n}); scatter/gather and zero fill counted as no flops"),
        ("compulsory_bytes", float(sum(np.asarray(d[k]).nbytes for k in ("psi", "v")) + 2 * np.asarray(d["hpsi"]).nbytes
                                   + np.asarray(d["nl"]).nbytes + np.asarray(d["igk_k"]).nbytes), "byte",
         "psi, v, nl and igk_k read once, hpsi read and written once; the FFT grid itself stays on chip (perfect cache)"),
    ]


# minife: Jan's model (jan/reproducibility, profiling/tools/roofline_minife.py), measured on his runs at XL:
# 2 CG solves (nsteps) with 101 iterations in total, 99 of them with k >= 2. Inputs are redrawn per timed call;
# the iteration count did not change across his runs (CLI spread of v8: 764.7-765.3 ms).
MINIFE_ITERS, MINIFE_ITERS_K2 = 101, 99


def minife(d: dict) -> list:
    ro = np.asarray(d["row_offsets"])
    n, nnz = ro.size - 1, int(ro[-1])
    solves = int(d.get("nsteps", 2))
    it, it2, b = MINIFE_ITERS, MINIFE_ITERS_K2, 8
    spmv = nnz * (b + 8) + (n + 1) * 8 + 2 * n * b
    nbytes = (it + solves) * spmv + solves * 5 * n * b + solves * n * b + (it * 6 + it2 * 3) * n * b
    flops = (it + solves) * 2 * nnz + (it + it2 + solves) * 2 * n + (it * 2 + it2) * 2 * n + solves * n
    return [
        ("rows", n, "row", "len(row_offsets) - 1"),
        ("nnz", nnz, "nonzero", "row_offsets[-1]"),
        ("useful_flops", flops, "flop",
         f"Jan's count: (iters + solves) SpMVs x 2 nnz, dots 2n, axpy-type updates 2n, residual n; iters={it}, "
         f"iters with k>=2={it2}, solves={solves} (his XL runs)"),
        ("compulsory_bytes", nbytes, "byte",
         "Jan's model for the fused kernel sequence with the given int64 columns and no cast: per SpMV the matrix, "
         "row offsets, x once and y; setup, the one remaining dot and the vector updates once per use"),
    ]


def sptrsv(d: dict) -> list:
    ip = np.asarray(d["L_indptr"])
    n, nnz = ip.size - 1, int(ip[-1])
    return [
        ("rows", n, "row", "len(L_indptr) - 1"),
        ("nnz", nnz, "nonzero", "L_indptr[-1]"),
        ("useful_flops", 2 * (nnz - n) + n, "flop", "Jan's count: a multiply and a subtract per off-diagonal entry, a division per row"),
        ("compulsory_bytes", (n + 1) * 8 + nnz * 16 + n * 8 + n * 8, "byte",
         "Jan's count: row pointer, int64 columns + fp64 values, b read, x written; the level schedule not counted "
         "(an input some versions read and others do not)"),
    ]


def seissol(d: dict) -> list:
    Q, I, k, s = (np.asarray(d[x]) for x in ("Q", "I", "kDivM", "star"))
    batch, nb, nq = Q.shape
    stiff = 2 * int(np.count_nonzero(k)) * nq * batch
    flux = 2 * int(np.count_nonzero(s)) * nb * batch
    return [
        ("useful_flops", stiff + flux, "flop",
         f"Eliisabet's count (CASE_STUDY.md): coefficient-live multiply-adds only, 2 flops each: stiffness "
         f"{int(np.count_nonzero(k))} live kDivM entries x NQ={nq} x batch={batch}, flux {int(np.count_nonzero(s))} "
         f"live star entries x NB={nb} x batch; the final Q additions excluded"),
        ("compulsory_bytes", float(I.nbytes + 2 * Q.nbytes), "byte",
         "Eliisabet's model: I read once, Q read and written once (the small matrices not counted)"),
    ]


FORMULAS = {"lavamd": lavamd, "qe_vloc_psi_k_acc": vloc, "minife": minife, "sptrsv_level": sptrsv,
            "seissol_tensor_contraction": seissol}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    kernels, _ = load()
    rows = []
    for name, k in kernels.items():
        if args.only and name not in args.only:
            continue
        data, arrays, outputs = entry_arrays(name, k.datatype)
        rows.append({"kernel": name, "quantity": "io_bytes", "value": io_bytes(arrays, outputs), "unit": "byte",
                     "how_counted": f"every array argument of the entry read once ({', '.join(arrays)}), every "
                                    f"output written once ({', '.join(outputs)}); {k.datatype}"})
        if name in FORMULAS:
            for q, v, unit, how in FORMULAS[name](data):
                rows.append({"kernel": name, "quantity": q, "value": float(v), "unit": unit, "how_counted": how})
        print(name, [(r["quantity"], f"{r['value']:.4g}") for r in rows if r["kernel"] == name], flush=True)
        del data, arrays
    with open(args.out, "w") as f:
        json.dump(rows, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
