# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Static PTX of minife's SpMV kernels (v5, v7, v8): instructions and warp shuffles per matrix row.

Compiles each version's SpMV kernel for the RTX 5060 Ti (sm_120) without a GPU, with the launch parameters the
version uses (ROWS rows per program, num_warps), and counts the PTX instructions of the kernel body. The kernels have
no loop (v7/v8 unroll their nonzero loop with ``tl.static_range``), which this script checks: then every warp
executes every instruction exactly once, so

    warp instructions per row = static instructions x num_warps / ROWS

(and the same for ``shfl.sync``; an fp64 value takes two 32-bit ``shfl.sync``, so one reduction step of a row's sum
is two shuffles). The table also gives static instructions / ROWS (the code's length per row of the tile, without
the num_warps factor), the metric of the 2026-12-02 LOG entries (v5 13.8, v7 5.8, v8 7.1).

Counted: every PTX instruction line of the kernel body; not counted: directives (``.reg``, ``.loc``, ...), labels,
braces, comments. This is a static count of the generated code, not a measurement: it shows how much work the code
does per row, not how long it takes.

Writes profiling/minife/ptx/spmv_<case>.ptx and profiling/minife/ptx/spmv.md. Login node, no GPU:

    python profiling/tools/ptx_spmv.py
"""

import importlib
import pathlib
import re

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

PACKAGE = "hpcagent_bench.benchmarks.scientific_computing.sparse_linear_algebra.minife"
OUT = pathlib.Path("profiling/minife/ptx")
#: Pointers: 16-byte aligned, as Triton specializes them at a real launch (torch allocations are 256-byte aligned).
POINTER = [["tt.divisibility", 16]]
#: cols are int32 from v4 on (the call casts them once); row_offsets stay int64.
BASE_SIGNATURE = {"row_offsets": "*i64", "cols": "*i32", "values": "*fp64", "x": "*fp64", "y": "*fp64"}


def cases() -> list[tuple[str, object, dict, dict, int, int]]:
    """(name, kernel, signature, constexprs, num_warps, rows per program) per SpMV kernel, from the version modules."""
    out = []
    for version, kernel_name in (("v5", "spmv_kernel"), ("v7", "spmv_kernel"), ("v8", "spmv_dot_kernel")):
        mod = importlib.import_module(f"{PACKAGE}.minife_triton_{version}")
        sig = dict(BASE_SIGNATURE)
        if kernel_name == "spmv_dot_kernel":
            sig["partials"] = "*fp64"
        sig["n"] = "i64"
        if version == "v5":
            const = {"ROWS": mod.ROWS, "ROW_BLOCK": mod.ROW_BLOCK}
        else:
            const = {"ROWS": mod.ROWS, "LANES": mod.LANES, "STEPS": mod.STEPS}
        sig.update(dict.fromkeys(const, "constexpr"))
        out.append((f"{version}_{kernel_name}", getattr(mod, kernel_name), sig, const, mod.SPMV_WARPS, mod.ROWS))
    return out


def instructions(ptx: str) -> list[str]:
    """The instruction lines of the kernel body (first .entry): no directives, labels, braces or comments."""
    body = ptx[ptx.index(".entry"):]
    body = body[body.index("{") + 1:]
    lines = []
    for raw in body.splitlines():
        line = raw.split("//")[0].strip()
        if not line or line.startswith((".", "}", "{", "$")) or line.endswith(":"):
            continue
        lines.append(line)
    return lines


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [
        "| Kernel | num_warps | rows per program | static instructions | of them shfl.sync | static / row | "
        "warp instructions per row | warp shuffles per row |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, fn, sig, const, warps, nrows in cases():
        attrs = {(i,): POINTER for i, t in enumerate(sig.values()) if t.startswith("*")}
        src = ASTSource(fn=fn, signature=sig, constexprs=const, attrs=attrs)
        ptx = triton.compile(src, target=GPUTarget("cuda", 120, 32), options={"num_warps": warps}).asm["ptx"]
        (OUT / f"spmv_{name}.ptx").write_text(ptx)
        ins = instructions(ptx)
        # A loop would need a branch back to an earlier label; then the static count is not what a warp executes.
        labels = [m.group(1) for m in re.finditer(r"^\s*(\$L__\w+):", ptx, re.M)]
        for line in ins:
            target = re.search(r"\bbra(?:\.uni)?\s+(\$L__\w+)", line)
            if target and target.group(1) in labels:
                before = ptx[: ptx.index(line)]
                if f"{target.group(1)}:" in before:
                    raise SystemExit(f"{name}: backward branch to {target.group(1)} (a loop): static count invalid")
        shfl = sum(1 for line in ins if line.startswith("shfl.sync"))
        rows.append(
            f"| `{name}` | {warps} | {nrows} | {len(ins)} | {shfl} | {len(ins) / nrows:.1f} | "
            f"{len(ins) * warps / nrows:.1f} | "
            f"{shfl * warps / nrows:.2f} |"
        )
    header = [
        "# Static PTX of minife's SpMV kernels (generated by `profiling/tools/ptx_spmv.py`)",
        "",
        f"Triton {triton.__version__}, target sm_120 (RTX 5060 Ti), int32 column indices, pointers 16-byte aligned. "
        "No kernel has a loop, so every warp runs every instruction once: per row = static x num_warps / rows per "
        "program (warp instructions).",
        "",
    ]
    (OUT / "spmv.md").write_text("\n".join(header + rows) + "\n")
    print((OUT / "spmv.md").read_text())


if __name__ == "__main__":
    main()
