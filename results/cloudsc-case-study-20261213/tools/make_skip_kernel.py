"""Add a warp-wide skip check to the sink limiter's 25 species blocks.

    python make_skip_kernel.py [SRC] [OUT]      (default: cloudsc_monolith_triton_new.py -> cloudsc_monolith_skip.py)

In the limiter, step k of the order handles species iorder_k. Each of the 25 (step, species) blocks starts with
``sel_N = iorder_k == j`` and only changes values through tl.where(sel_N ..., new, old), so when no column of the
program has species j at step k the block changes nothing. The check wraps each block in

    if tl.max(sel_N.to(tl.int32), axis=0) > 0:

which Triton can branch on (one value per program = one warp here), skipping the block exactly when CUDA would. The
blocks' own temporaries (neg_*, c_*, zrowsum, zmm) are written before they are read and are not used after the
limiter, so the output is bit-identical. Everything else in the kernel is unchanged.
"""
import ast
import re
import sys

SRC = sys.argv[1] if len(sys.argv) > 1 else "cloudsc_monolith_triton_new.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else "cloudsc_monolith_skip.py"
lines = open(SRC).read().split("\n")
tree = ast.parse("\n".join(lines))
kernel = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "cloudsc_monolith_kernel")
main = next(n for n in ast.walk(kernel) if isinstance(n, ast.For) and "NCLDTOP" in ast.unparse(n.iter))

BLOCK_TARGET = re.compile(r"neg_\d+|zrowsum|zsinksum_\d|zmm|zratio_\d|c_\d+|zsolqa_\d_\d")
LOCAL = re.compile(r"neg_\d+|c_\d+|zrowsum|zmm")       # the blocks' own temporaries


def target(stmt):
    if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
        return stmt.targets[0].id
    return None


body = main.body
blocks = []  # (sel name, first stmt after the sel line, last stmt of the block)
i = 0
while i < len(body):
    name = target(body[i])
    if name and re.fullmatch(r"sel_\d+", name) and "iorder_" in ast.unparse(body[i].value):
        j = i + 1
        while j < len(body) and target(body[j]) and BLOCK_TARGET.fullmatch(target(body[j])) \
                and not re.fullmatch(r"sel_\d+", target(body[j])):
            j += 1
        blocks.append((name, body[i + 1], body[j - 1]))
        i = j
    else:
        i += 1
assert len(blocks) == 25, f"expected 25 limiter blocks, found {len(blocks)}"

# the block temporaries must not be read anywhere outside the blocks (otherwise skipping could change results)
inside = set()
for _, first, last in blocks:
    inside.update(range(first.lineno - 1, last.end_lineno))
sel_lines = {b[1].lineno - 2 for b in blocks}
for k, line in enumerate(lines):
    if k not in inside and k not in sel_lines and re.search(r"\b(zrowsum|zmm|neg_\d+)\b", line) \
            and main.lineno - 1 <= k < main.end_lineno:
        sys.exit(f"line {k + 1} reads a block temporary outside the blocks: {line.strip()}")

out = list(lines)
for sel, first, last in reversed(blocks):          # bottom-up keeps the line numbers above valid
    ind = " " * first.col_offset
    for k in range(first.lineno - 1, last.end_lineno):
        out[k] = "    " + out[k]
    out.insert(first.lineno - 1, f"{ind}if tl.max({sel}.to(tl.int32), axis=0) > 0:  # skip when no column needs it")
text = "\n".join(out)
ast.parse(text)
open(OUT, "w").write(text)
print(f"{OUT}: skip check on {len(blocks)} sink-limiter blocks ({sum(l.end_lineno - f.lineno + 1 for _, f, l in blocks)} "
      f"statements)")
