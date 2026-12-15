"""cuFFT time per grid point against the cubic grid edge n: how much the prime factors of n cost.

    uv run python <this folder>/fft_sizes.py [--nmin 24] [--nmax 140] [--fp32] --out results/fft_sizes.json

A library microbenchmark, not a kernel time: one batched complex 3-D transform (torch.fft.fftn, i.e. cuFFT, as the
variants call it) of B grids of n^3 points, B chosen so a batch holds ~128 MiB (several bands, as vloc's chunks),
CUDA events around 10 calls after 3 warm-up calls, median per call divided by B * n^3. cuFFT's documentation
(https://docs.nvidia.com/cuda/archive/12.6.0/cufft/index.html, "Accuracy and Performance") says it is optimized
for sizes 2^a 3^b 5^c 7^d and that smaller prime factors are faster; this measures by how much on the RTX 5060 Ti.
"""

import argparse
import json
import pathlib
import statistics

import torch


def largest_prime(n: int) -> int:
    p, best = 2, 1
    while n > 1:
        while n % p == 0:
            best, n = p, n // p
        p += 1
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nmin", type=int, default=24)
    ap.add_argument("--nmax", type=int, default=140)
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--mib", type=int, default=128)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args()
    dt = torch.complex64 if a.fp32 else torch.complex128
    item = 8 if a.fp32 else 16
    rows = []
    for n in range(a.nmin, a.nmax + 1):
        b = max(1, (a.mib << 20) // (n**3 * item))
        x = torch.randn((b, n, n, n), dtype=dt, device="cuda")
        for _ in range(3):
            torch.fft.fftn(x, dim=(1, 2, 3))
        ts = []
        for _ in range(10):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            torch.fft.fftn(x, dim=(1, 2, 3))
            e.record()
            e.synchronize()
            ts.append(s.elapsed_time(e))
        med = statistics.median(ts)
        rows.append(dict(n=n, batch=b, ms=med, ns_per_point=med * 1e6 / (b * n**3), largest_prime=largest_prime(n)))
        print(f"n {n:4d} p {largest_prime(n):3d} batch {b:4d}: {med:8.3f} ms, {rows[-1]['ns_per_point']:.4f} ns/pt",
              flush=True)
        del x
        torch.cuda.empty_cache()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(dict(dtype=str(dt), rows=rows), indent=1))


if __name__ == "__main__":
    main()
