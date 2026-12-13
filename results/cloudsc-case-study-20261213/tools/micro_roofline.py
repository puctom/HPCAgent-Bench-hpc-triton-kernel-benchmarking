"""Measure the GPU's real ceilings for the roofline: FP64 and FP32 FMA throughput, and DRAM bandwidth.

    python micro_roofline.py [--reps 5]

FMA: every thread runs 8 independent chains of fused multiply-adds (enough parallel work to hide the latency), on
enough programs to fill every SM; FLOP/s counts an FMA as 2. Bandwidth: a large device-to-device copy (read + write).
Prints the median of --reps timed runs after one warm-up, and the SM clock the driver reports.
"""
import argparse
import statistics
import subprocess

import torch
import triton
import triton.language as tl


@triton.jit
def fma_chains(out, n_iter, BLOCK: tl.constexpr, F64: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    dt = tl.float64 if F64 else tl.float32
    x0 = offs.to(dt) * 1e-9
    x1, x2, x3 = x0 + 0.1, x0 + 0.2, x0 + 0.3
    x4, x5, x6, x7 = x0 + 0.4, x0 + 0.5, x0 + 0.6, x0 + 0.7
    a = tl.full([BLOCK], 0.999999, dt)
    b = tl.full([BLOCK], 1e-7, dt)
    for _ in range(n_iter):
        x0 = tl.fma(x0, a, b)
        x1 = tl.fma(x1, a, b)
        x2 = tl.fma(x2, a, b)
        x3 = tl.fma(x3, a, b)
        x4 = tl.fma(x4, a, b)
        x5 = tl.fma(x5, a, b)
        x6 = tl.fma(x6, a, b)
        x7 = tl.fma(x7, a, b)
    tl.store(out + offs, (x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7).to(tl.float64))


def timed(fn, reps):
    fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) / 1e3)
    return statistics.median(ts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    props = torch.cuda.get_device_properties(0)
    sms = props.multi_processor_count
    print(f"{props.name}: {sms} SMs")
    BLOCK, WARPS = 256, 8
    grid = sms * 8                       # 8 programs of 8 warps per SM: 64 warps worth of work queued per SM
    threads = grid * BLOCK
    out = torch.empty(threads, dtype=torch.float64, device="cuda")
    for f64, n_iter in ((True, 4096), (False, 65536)):
        def run():
            fma_chains[(grid,)](out, n_iter, BLOCK=BLOCK, F64=f64, num_warps=WARPS)
        t = timed(run, a.reps)
        flops = 2 * 8 * n_iter * threads
        print(f"{'FP64' if f64 else 'FP32'} FMA: {flops / t / 1e9:9.1f} GFLOP/s  ({t * 1e3:.1f} ms)")
    n = 2**27                            # 1 GiB of float64 per buffer
    x = torch.rand(n, dtype=torch.float64, device="cuda")
    y = torch.empty_like(x)
    t = timed(lambda: y.copy_(x), a.reps)
    print(f"DRAM copy: {2 * n * 8 / t / 1e9:9.1f} GB/s (read + write, {2 * n * 8 / 2**30:.0f} GiB moved, {t * 1e3:.1f} ms)")
    try:
        clk = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,clocks.max.sm", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout.strip()
        print(f"SM clock now / max (MHz): {clk}")
    except OSError:
        pass


if __name__ == "__main__":
    main()
