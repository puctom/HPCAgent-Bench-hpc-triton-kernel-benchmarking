"""Run the fp64 and fp32 Triton kernels on the same inputs and compare their outputs.

    python precision_check.py --fp64 FILE --fp32 FILE [--preset M] [--csv FILE]

The error of a field is measured against the largest value of that field, the same metric as the numba check.
"""

import argparse
import csv
import importlib
import importlib.util
import os
import time

import torch

BASE = "hpcagent_bench.benchmarks.scientific_computing.structured_grids.cloudsc_monolith"
PRESETS = {"S": 4, "M": 829, "L": 2902, "XL": 4975}
KLEV = 90
PTSPHY = 50.0
NAMES = [
    "pt", "pq", "tendency_tmp_t", "tendency_tmp_q", "tendency_tmp_a", "tendency_tmp_cld", "tendency_loc_t",
    "tendency_loc_q", "tendency_loc_a", "tendency_loc_cld", "pvfl", "pvfi", "phrsw", "phrlw", "pvervel", "pap",
    "paph", "plsm", "ldcum", "ktype", "plu", "plude", "psnde", "pmfu", "pmfd", "pa", "pclv", "psupsat", "picrit_aer",
    "pre_ice", "pnice", "pcovptot", "prainfrac_toprfz", "pfsqlf", "pfsqif", "pfcqnng", "pfcqlng", "pfsqrf", "pfsqsf",
    "pfcqrng", "pfcqsng", "pfsqltur", "pfsqitur", "pfplsl", "pfplsn", "pfhpsl", "pfhpsn", "pextra",
]  # fmt: skip
OUT = [
    "tendency_loc_t", "tendency_loc_q", "tendency_loc_a", "tendency_loc_cld", "plude", "pcovptot", "prainfrac_toprfz",
    "pfsqlf", "pfsqif", "pfcqnng", "pfcqlng", "pfsqrf", "pfsqsf", "pfcqrng", "pfcqsng", "pfsqltur", "pfsqitur",
    "pfplsl", "pfplsn", "pfhpsl", "pfhpsn",
]  # fmt: skip


def load(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, os.path.expanduser(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp64", required=True)
    ap.add_argument("--fp32", required=True)
    ap.add_argument("--preset", default="M", choices=list(PRESETS))
    ap.add_argument("--nblocks", type=int, default=None, help="overrides --preset")
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()

    m64, m32 = load(a.fp64, "cloudsc_fp64"), load(a.fp32, "cloudsc_fp32")
    init = importlib.import_module(f"{BASE}.cloudsc_monolith")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    nblocks = a.nblocks or PRESETS[a.preset]

    arrays = init.initialize(KLEV, nblocks)
    assert len(arrays) == len(NAMES), (len(arrays), len(NAMES))
    host = [torch.from_numpy(x) for x in arrays]
    x64 = [h.to(dev, copy=True) for h in host]
    x32 = [h.to(dev, dtype=torch.float32, copy=True) if h.is_floating_point() else h.to(dev, copy=True) for h in host]

    t = time.time()
    m64.cloudsc_monolith(*x64, PTSPHY, KLEV, nblocks)
    m32.cloudsc_monolith(*x32, PTSPHY, KLEV, nblocks)
    if dev == "cuda":
        torch.cuda.synchronize()
    print(f"{nblocks * 64} columns on {dev}, both versions ran in {time.time() - t:.0f}s (incl. compile)\n")

    rows = []
    print(f"{'output':18s} {'max |fp64|':>11s} {'max error':>11s} {'rel. L2':>10s}")
    for n in OUT:
        i = NAMES.index(n)
        ref, got = x64[i].double(), x32[i].double()
        scale = float(ref.abs().max())
        diff = (got - ref).abs()
        max_err = float(diff.max()) / scale if scale > 0 else 0.0
        l2 = float(torch.linalg.vector_norm(got - ref) / torch.linalg.vector_norm(ref)) if scale > 0 else 0.0
        nan = bool(torch.isnan(got).any()) != bool(torch.isnan(ref).any())
        rows.append({"output": n, "max_abs_fp64": scale, "max_err_rel_to_max": max_err, "rel_l2": l2, "nan_mismatch": nan})
        print(f"{n:18s} {scale:11.3e} {max_err:11.3e} {l2:10.2e}{'   NaN mismatch' if nan else ''}")
    worst = max(rows, key=lambda r: r["max_err_rel_to_max"])
    print(f"\nworst field: {worst['output']} (max error {worst['max_err_rel_to_max']:.2e} of the field's largest value)")
    if a.csv:
        with open(os.path.expanduser(a.csv), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
