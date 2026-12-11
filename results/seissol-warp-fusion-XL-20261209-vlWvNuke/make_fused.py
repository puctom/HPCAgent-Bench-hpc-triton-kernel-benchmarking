"""Build the standalone fused variant from the archived two-stage source."""
import ast
from itertools import combinations
from pathlib import Path
import re

import numpy as np

out = Path(__file__).resolve().parent
fixture = next((out / "tree" / "hpcagent_bench").rglob("kdivm_order7_pattern.npz"))
with np.load(fixture) as data:
    mask = data["kdivm_mask"].astype(bool)


def common(rows):
    masks = mask[:, rows, :]
    same = np.all(masks == masks[:, :1, :], axis=1)
    return int((np.logical_and.accumulate(same, axis=1) & masks[:, 0, :]).sum())


def group_rows(items, score):
    remaining = list(items)
    groups = []
    while remaining:
        a, b = max(combinations(remaining, 2), key=lambda pair: score(*pair))
        remaining.remove(a)
        remaining.remove(b)
        groups.append(a + b)
    return groups


pairs = group_rows([(r,) for r in range(84)], lambda a, b: common(a + b))
groups = group_rows(pairs, lambda a, b: common(a + b))
rows = tuple(d * 84 + r for d in range(3) for group in groups for r in group)
assert sorted(rows) == list(range(3 * 84))

source = (out / "sources" / "columnruns.py").read_text()
start = source.index("@triton.jit\ndef _sum_pair")
stop = source.index("@triton.jit\ndef _weights", start)
pair = source[start:stop].replace("@triton.jit", "@gluon.jit").replace("tl.", "gl.")
pair = pair.replace("_sum_pair", "_project_pair")
start = source.index("    cols = indices", source.index("def _stiffness"))
stop = source.index("    dst = tmp", start)
project = source[start:stop].replace("tl.", "gl.").replace("_sum_pair", "_project_pair")
project = project.replace("gl.zeros((128,), tmp.dtype.element_ty)", "gl.full((128,), 0, gl.float32, layout)")
# Explicit stiffness FMA. The fused launch disables automatic fusion for flux.
record = re.compile(r"(?m)^( +)(a[0-3]|value[01]) \+= (gl\.load\(w[^\n]*?\)) \* ([^\n]+)$")


def fma(text):
    return record.sub(r"\1\2 = gl.fma(\3, \4, \2)", text)


project_header = """@gluon.jit
def _project(field, valid, matrix, indices, counts, group,
             r0, r1, r2, r3, NB: gl.constexpr, I1: gl.constexpr,
             K1: gl.constexpr, K2: gl.constexpr, layout: gl.constexpr):
    w0 = matrix + r0 * K1
    w1 = matrix + r1 * K1
    w2 = matrix + r2 * K1
    w3 = matrix + r3 * K1
"""
output = (
    source.replace("def kernel(", "def _two_stage(")
    + "\n\nfrom triton.experimental import gluon\nfrom triton.experimental.gluon import language as gl\n"
    + f"\nFUSED_ROWS = {rows!r}\n\n\n"
    + fma(pair)
    + project_header
    + fma(project)
    + "    return a0, a1, a2, a3\n"
    + (out / "fused_kernel.pyfrag").read_text()
)
assert output.count("gl.fma(") == 16
ast.parse(output)
(out / "sources" / "fused.py").write_text(output)
