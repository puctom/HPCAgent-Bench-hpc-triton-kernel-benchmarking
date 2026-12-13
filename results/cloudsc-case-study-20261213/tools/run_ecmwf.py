"""Run a Triton cloudsc_monolith file on ECMWF's own input data and check it against ECMWF's reference output.

    python run_ecmwf.py --data DIR --module FILE [FILE ...] [--columns 131072] [--reps 5] [--csv FILE]

DIR holds input.h5.d/ and reference.h5.d/ (raw files from convert_h5.py, as in cudacmp/data). The 100 input columns
are repeated to --columns, exactly as ECMWF's driver does; 137 levels, PTSPHY from the input (3600 s). The check
compares the first 100 columns with ECMWF's reference.
"""

import argparse
import csv
import importlib.util
import os
import pathlib
import statistics
import time

import numpy as np
import torch

from precision_check import NAMES, OUT

KLON = 64
NCLDTOP = 15


def read(folder: pathlib.Path, name: str) -> np.ndarray:
    files = {f.stem.upper(): f for f in folder.glob("*.bin")}
    raw = files[name.upper()].read_bytes()
    kind = int(np.frombuffer(raw[:4], np.int32)[0])
    dtype = {0: np.float64, 1: np.int64, 2: np.int32, 3: np.bool_}[kind]
    return np.frombuffer(raw[12:], dtype)


def load(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, os.path.expanduser(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def blocked(a: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """ECMWF layout (..., klon) -> benchmark layout (nblocks, ..., KLON), columns repeated by idx."""
    a = a[..., idx]
    nb = idx.size // KLON
    a = a.reshape(*a.shape[:-1], nb, KLON)
    return np.ascontiguousarray(np.moveaxis(a, -2, 0))


def columns(a: np.ndarray, n: int) -> np.ndarray:
    """Benchmark layout (nblocks, ..., KLON) -> (..., first n columns)."""
    a = np.moveaxis(a, 0, -2)
    return a.reshape(*a.shape[:-2], -1)[..., :n]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--module", required=True, nargs="+")
    ap.add_argument("--columns", type=int, default=131072)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()
    assert a.columns % KLON == 0
    data = pathlib.Path(os.path.expanduser(a.data))
    inp, ref = data / "input.h5.d", data / "reference.h5.d"
    klev, klon = int(read(inp, "KLEV")[0]), int(read(inp, "KLON")[0])
    ptsphy = float(read(inp, "PTSPHY")[0])
    nblocks = a.columns // KLON
    idx = np.arange(a.columns) % klon

    shapes = {"2d": (klev, klon), "2dh": (klev + 1, klon), "3d": (5, klev, klon), "1d": (klon,)}
    kinds = {}
    for n in NAMES:
        if n in ("paph",) or n.startswith("pf"):
            kinds[n] = "2dh"
        elif n.endswith("_cld") or n == "pclv":
            kinds[n] = "3d"
        elif n in ("plsm", "ldcum", "ktype", "prainfrac_toprfz"):
            kinds[n] = "1d"
        else:
            kinds[n] = "2d"
    host = []
    for n in NAMES:
        shape = shapes[kinds[n]]
        files = {f.stem.upper() for f in inp.glob("*.bin")}
        if n.upper() in files:
            src = read(inp, n).reshape(shape)
        else:  # outputs that are not inputs start at zero
            src = np.zeros(shape)
        if n in ("ldcum", "ktype"):
            src = src.astype(np.int32)
        else:
            src = src.astype(np.float64)
        host.append(torch.from_numpy(blocked(src, idx)))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    work = [h.to(dev, copy=True) for h in host]
    print(f"ECMWF input: {a.columns} columns (100 repeated), {klev} levels, PTSPHY {ptsphy:g} s, on {dev}")

    def reset() -> None:
        for w, h in zip(work, host):
            w.copy_(h)

    for path in a.module:
        mod = load(path, os.path.basename(path).replace(".py", ""))
        reset()
        t = time.time()
        mod.cloudsc_monolith(*work, ptsphy, klev, nblocks)
        if dev == "cuda":
            torch.cuda.synchronize()
        first = time.time() - t
        # check the first 100 columns against ECMWF's reference
        worst = (0.0, "")
        lines = []
        for n in OUT:
            if n.upper() not in {f.stem.upper() for f in ref.glob("*.bin")}:
                continue
            r = read(ref, n).reshape(shapes[kinds[n]])
            got = columns(work[NAMES.index(n)].cpu().numpy(), klon)
            err = np.abs(got - r).max()
            scale = np.abs(r).max()
            rel = err / scale if scale > 0 else 0.0
            worst = max(worst, (rel, n))
            lines.append(f"    {n:18s} max |ref| {scale:10.3e}  max error {err:10.3e}  ({rel:.1e} of max |ref|)")
        times = []
        for _ in range(a.reps):
            reset()
            if dev == "cuda":
                s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s.record()
                mod.cloudsc_monolith(*work, ptsphy, klev, nblocks)
                e.record()
                torch.cuda.synchronize()
                times.append(s.elapsed_time(e))
            else:
                t0 = time.perf_counter()
                mod.cloudsc_monolith(*work, ptsphy, klev, nblocks)
                times.append((time.perf_counter() - t0) * 1e3)
        med = statistics.median(times)
        ns = med * 1e6 / (a.columns * (klev - NCLDTOP + 1))
        name = os.path.basename(path)
        print(f"\n{name}: median {med:.1f} ms over {a.reps} runs = {ns:.2f} ns per column-level "
              f"(first call {first:.1f}s incl. compile)")
        print(f"  against ECMWF's reference (first {klon} columns): worst field {worst[1]}, {worst[0]:.1e} of its max")
        print("\n".join(lines))
        if a.csv:
            row = {"module": name, "columns": a.columns, "levels": klev - NCLDTOP + 1, "median_ms": round(med, 2),
                   "min_ms": round(min(times), 2), "ns_per_column_level": round(ns, 3),
                   "worst_field": worst[1], "worst_rel_err": f"{worst[0]:.2e}", "first_call_s": round(first, 1)}
            path_csv = os.path.expanduser(a.csv)
            fresh = not os.path.exists(path_csv)
            with open(path_csv, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(row))
                if fresh:
                    w.writeheader()
                w.writerow(row)


if __name__ == "__main__":
    main()
