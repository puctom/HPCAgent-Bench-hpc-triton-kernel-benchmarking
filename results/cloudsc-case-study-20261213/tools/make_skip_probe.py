"""Instrument the Triton kernel to count how often a whole program (one warp, 32 columns) needs no column of a condition.

    python make_skip_probe.py [SRC] [OUT]      (default: cloudsc_monolith_triton_new.py -> cloudsc_monolith_skipcount.py)

Every condition the kernel computes in its main level loop (``c_N = ...`` guarding a tl.where, ``sel_N = ...`` choosing
a species in the sink limiter) gets a counter: +1 whenever the condition is false in all 32 columns of the program, i.e.
when a warp-wide check could skip the work that only feeds that condition. Counter 0 counts (tile, level) iterations.
Each program owns one row of counters (plain load/store, no atomics). The results are otherwise unchanged.
Writes OUT and OUT with .json (condition index -> name, line, the comment heading its block).
"""
import ast
import json
import re
import sys

SRC = sys.argv[1] if len(sys.argv) > 1 else "cloudsc_monolith_triton_new.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else "cloudsc_monolith_skipcount.py"
lines = open(SRC).read().split("\n")
tree = ast.parse("\n".join(lines))

kernel = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "cloudsc_monolith_kernel")
main = next(n for n in ast.walk(kernel) if isinstance(n, ast.For) and "NCLDTOP" in ast.unparse(n.iter))
conds = []  # (end line 1-based, indent, name)
for node in ast.walk(main):
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
        name = node.targets[0].id
        if re.fullmatch(r"(c|sel)_\d+", name):
            conds.append((node.end_lineno, node.col_offset, name, node.lineno))
conds.sort()
NCP = len(conds) + 1

meta = []
inserts = {}  # line index (0-based, insert after) -> text
body_indent = " " * main.body[0].col_offset
inserts[main.lineno - 1] = [f"{body_indent}_sp = skipcnt + pid * {NCP}", f"{body_indent}tl.store(_sp, tl.load(_sp) + 1)"]
for i, (end, col, name, start) in enumerate(conds, 1):
    ind = " " * col
    comment = ""
    for j in range(start - 2, main.lineno - 1, -1):
        s = lines[j].strip()
        if s.startswith("#"):
            comment = s.lstrip("# ").strip()
            break
    meta.append({"index": i, "name": name, "src_line": start, "comment": comment})
    inserts.setdefault(end - 1, []).extend([
        f"{ind}_sp = skipcnt + pid * {NCP} + {i}",
        f"{ind}tl.store(_sp, tl.load(_sp) + (tl.max({name}.to(tl.int32), axis=0) == 0).to(tl.int32))",
    ])

out = []
for k, line in enumerate(lines):
    out.append(line)
    out.extend(inserts.get(k, []))
text = "\n".join(out)

# kernel signature and launch: one more pointer after the scratch buffer
sig, n1 = re.subn(r"(def cloudsc_monolith_kernel\((?:.|\n)*?\n    ws,\n)", r"\1    skipcnt,\n", text, count=1)
text = sig
text, n2 = re.subn(r"(cloudsc_monolith_kernel\[\(nprog,\)\]\((?:.|\n)*?\n        ws,\n)", r"\1        SKIPCNT,\n", text, count=1)
text, n3 = re.subn(r"(\n    ws = torch\.empty\([^\n]*\n)",
                   r"\1    global SKIPCNT\n    SKIPCNT = torch.zeros((nprog, " + str(NCP) + r"), dtype=torch.int32, device=ws.device)\n",
                   text, count=1)
assert (n1, n2, n3) == (1, 1, 1), (n1, n2, n3)
text = text.replace("\nMAXNREG = None\n", "\nMAXNREG = None\n#: Per-program skip counters of the last call (see make_skip_probe.py).\nSKIPCNT = None\n", 1)
open(OUT, "w").write(text)
json.dump(meta, open(OUT.replace(".py", ".json"), "w"), indent=1)
print(f"{OUT}: {len(conds)} conditions instrumented in the main level loop")
