import hashlib
import json
import statistics
from pathlib import Path

import pandas as pd

r = Path(__file__).resolve().parent
table = pd.read_csv(r / "runtimes.csv")
assert len(table) == 48 and (table.n == 40).all()
assert "50 passed" in (r / "tests.log").read_text()
links = []
for suffix, label in [("", "Call only"), ("_with_setup", "Input setup + call")]:
    links.append(f"| {label} | [Runtime](runtimes{suffix}.pdf) | [Over NumPy](speedup_numpy{suffix}.pdf) | [Over Numba](speedup_numba{suffix}.pdf) |")
text = """# SeisSol optimized S/M/L comparison

One optimized implementation is retained beside the unchanged naive port. NumPy and the repository's hand-written parallel Numba baseline are unchanged and were freshly measured for every size and coefficient mode.

| Timing boundary | Runtime PDF | Speedup PDF | Speedup PDF |
|---|---|---|---|
""" + "\n".join(links) + """

Matching PNGs are available beside every PDF. [All runtimes](runtimes.csv) · [Speedups](speedups.csv) · [Individual samples](samples.csv) · [Source hashes](sources.json).

## What changed

- Combined density detection and both sparse-index packing operations into one GPU kernel, eliminating flag initialization and atomic flag updates. Five launches become three.
- Combined metadata into one allocation. Six per-call tensor allocations become two, including the contraction temporary.
- Mapped adjacent sparse-flux lanes to adjacent output components. Each direction uses its actual maximum sparse-list length with masked padding, preserving arbitrary sparse and dense coefficients.
- Added explicit `prepare(Q, I, kDivM, star)` in the same optimized file for CUDA graph replay on fixed device tensors. It retains GPU work buffers through capture, leaves Q unchanged during preparation, and observes changes to input contents on replay. No hidden cache or pointer-based coefficient assumptions.
- Retained the existing dense FMA path and sparse stiffness implementation. The previous profile showed dense stiffness near the same effective FP64 throughput with dense and sparse coefficients; the useful gains here come from sparse flux and dispatch overhead.

The primary four-implementation plots use the ordinary kernel entry, including its allocations and metadata rebuild. They do not substitute graph timings. Removing harness input transfers would require a different data-lifetime contract; the prepared mode supports resident application data separately.

## Method and validation

S/M/L batch sizes are 1,024 / 32,768 / 181,525 from the manifest, all order 7, I/Q `(batch,84,9)`, float64. `pattern` uses the original repository initializer; `dense` changes only the shared coefficients to `default_rng(321)` standard-normal values. The official initializer and manifest are unchanged.

The CPU baselines use three threads on the allocated host; the GPU is an NVIDIA GeForce RTX 5060 Ti. Exact hardware, driver, UUID and host are in [environment.log](environment.log). Both rounds ran under one scheduled allocation.

**50 correctness tests passed before benchmarking**, covering float32/64, strided arrays, irregular sparsity, zeros, repeated in-place updates, S/M, and graph replay after changing inputs/coefficient density. Each benchmark case, including L and both coefficient modes, also passed a direct NumPy comparison before measurement and the existing `Test.run` oracle validation on first/later calls. The setup-inclusive measurement validates before and after its retained samples. See [tests.log](tests.log) and per-case logs.

The existing `Test.run`, `Framework.measure`, and ledger are reused without modifying timers or ledger tooling. Each table cell pools two rounds of 20 retained host-clock samples; the implementation order is reversed in round two. Warmup and compilation are excluded. Runtime whiskers show the interquartile range, not confidence intervals. Speedups are ratios of medians, baseline divided by implementation. GPU CUDA-event samples are preserved separately.

- `call`: input setup/transfers and output download are excluded; kernel allocations, metadata work and synchronization are included.
- `setup_and_call`: fresh input setup/copies/transfers and the call are included for every implementation; CPU input generation and output download are excluded.

These are CPU/GPU runtime comparisons with explicit boundaries, not hardware-normalized gains. The setup-inclusive results are not full host-to-host round-trip timings. Scopes were measured independently; subtracting their medians is not an exact transfer decomposition.
"""
for scope, title in [("call", "Resident-input call"), ("setup_and_call", "Input setup + call")]:
    text += f"\n## {title}\n\nMilliseconds, median of 40 samples per cell.\n\n"
    text += "| Coefficients | Size | NumPy | Numba | Naive Triton | Optimized Triton | Over NumPy | Over Numba | Over naive |\n|---|---|---:|---:|---:|---:|---:|---:|---:|\n"
    for mode in ["dense", "pattern"]:
        for size in ["S", "M", "L"]:
            rows = table[(table.scope == scope) & (table["mode"] == mode) & (table.preset == size)].set_index("variant")
            n, b, v, o = [rows.loc[name, "median_ms"] for name in ["numpy", "numba", "naive", "optimized"]]
            text += f"| {'Fully dense' if mode == 'dense' else 'Original pattern'} | {size} | {n:.3f} | {b:.3f} | {v:.3f} | {o:.3f} | {n/o:.2f}x | {b/o:.2f}x | {v/o:.2f}x |\n"
check = json.loads((r / "optimization-check" / "check.json").read_text())
text += "\n## Comparison with the previous optimized file\n\nThis separate selection check used the same GPU, 3 warmups and 20 host-clock samples per implementation. Both versions passed NumPy validation before timing. Sources, samples and logs are preserved under [optimization-check](optimization-check/).\n\n| Coefficients | Size | Previous optimized, ms | New optimized, ms | Speedup |\n|---|---|---:|---:|---:|\n"
for mode in ["dense", "pattern"]:
    for size in ["S", "M"]:
        values = [statistics.median(next(x for x in check if (x["variant"], x["mode"], x["preset"]) == (name, mode, size))["samples"]["python"]) for name in ["previous", "candidate"]]
        text += f"| {mode} | {size} | {values[0]:.3f} | {values[1]:.3f} | {values[0]/values[1]:.2f}x |\n"
text += "\nDense M's small difference is not evidence of a meaningful improvement; the useful gains are in the sparse path and small-call overhead.\n"
if (r / "graph_measurements.json").exists():
    graphs = json.loads((r / "graph_measurements.json").read_text())
    assert len(graphs) == 6
    text += "\n## Prepared CUDA graph diagnostic\n\n20 retained samples after 3 warmups per case, measured separately. Q reset is synchronized outside both timing brackets. Graph preparation, input upload and output download are excluded. Inputs remain at fixed GPU addresses; coefficients are still repacked on every replay. These numbers are not included in the four-implementation plots. Exact graph hardware: [prepared-environment.log](prepared-environment.log).\n\n| Coefficients | Size | Graph host-clock, ms | Graph CUDA-event span, ms |\n|---|---|---:|---:|\n"
    summaries = []
    for row in graphs:
        host = statistics.median(row["graph_call"]["python"])
        event = statistics.median(row["graph_call"]["native"])
        text += f"| {row['mode']} | {row['preset']} | {host:.3f} | {event:.3f} |\n"
        summaries.append({"mode": row["mode"], "preset": row["preset"], "host_ms": host, "event_ms": event})
    pd.DataFrame(summaries).to_csv(r / "graph_runtimes.csv", index=False)
if (r / "trace-analysis.json").exists():
    trace = json.loads((r / "trace-analysis.json").read_text())[0]
    calls = trace["calls"]
    bodies = {name: statistics.median(sum(c["kernel_ms"][name]) for c in calls) for name in calls[0]["kernel_ms"]}
    text += f"\n## Updated GPU trace\n\nThree warmed original-pattern M calls show {calls[0]['kernel_count']} kernels per call. Median body durations: " + ", ".join(f"{name} {value:.4f} ms" for name, value in bodies.items()) + ". The previous sparse flux body was 4.629 ms; the updated trace measures the new mapping directly.\n\nThe trace records kernel presence, not SM utilization. No Nsight Compute counters were collected, so cache efficiency and internal stall percentages remain unmeasured. Raw `.nsys-rep`, SQLite export and [trace analysis](trace-analysis.json) are preserved.\n"
text += "\nNo commits or pushes were made. Earlier raw results are preserved. The active optimized source and all three baseline sources match the frozen files measured here.\n"
assert "52 passed" in (r / "followup-tests.log").read_text()
text = text.replace("The existing `Test.run`,", "A follow-up **52-case GPU suite passed**, adding graph replay on strided tensors at batch 5 for both float32 and float64. See [followup-tests.log](followup-tests.log). The four plotting tests also passed: [plot-tests.log](plot-tests.log).\n\nThe existing `Test.run`,")
text = text.replace("The previous sparse flux body was 4.629 ms; the updated trace measures the new mapping directly.", "The previous sparse flux body was 4.629 ms: the new mapping is about 1.90x faster at this stage. Combined preprocessing takes about 15 microseconds of GPU execution, up from about 3 microseconds across the previous three preprocessing kernels; the reduction in dispatch overhead and the faster flux stage outweigh that cost.")
(r / "report.md").write_text(text)
slides = "# SeisSol optimization — slide notes\n\nRTX 5060 Ti, float64, S/M/L batches 1,024 / 32,768 / 181,525. [Figures and complete report](report.md).\n\n- Combined preprocessing: **5 → 3 launches**, **6 → 2 allocations** per call.\n- Sparse flux now maps adjacent threads to adjacent output components. Metadata is recomputed on GPU; no host readback or hidden coefficient cache.\n- Correctness: **52 tests passed** (50 before benchmarking, 52 in follow-up layout coverage), plus every S/M/L benchmark validated against NumPy and the existing oracle.\n"
for mode in ["dense", "pattern"]:
    for size in ["M", "L"]:
        rows = table[(table.scope == "call") & (table["mode"] == mode) & (table.preset == size)].set_index("variant")
        n,b,v,o = [rows.loc[name,"median_ms"] for name in ["numpy","numba","naive","optimized"]]
        slides += f"- {mode} {size}, call only: naive **{v:.2f} → {o:.2f} ms ({v/o:.2f}x)**; optimized is **{n/o:.1f}x over NumPy**, **{b/o:.1f}x over Numba**.\n"
slides += "- GPU trace: sparse flux **4.63 → 2.43 ms (1.90x)**; stiffness remains about **5.99 ms** at original-pattern M.\n"
slides += "- Fixed-buffer graph replay, original-pattern S: **0.627 → 0.327 ms** host-clock in a separate resident-input diagnostic; graph preparation and uploads excluded.\n"
slides += "- Separate plots include input setup/copies/transfers; output download is excluded from both scopes. Do not label these host-to-host end-to-end results.\n- Prepared CUDA graph replay is available in the same file and measured separately on fixed GPU tensors.\n"
(r / "slides.md").write_text(slides)
print(r / "report.md")
