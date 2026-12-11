"""Build the three independent variants from the archived two-row source."""
import ast
from pathlib import Path
from textwrap import fill

import numpy as np

out = Path(__file__).resolve().parent
sources = out / "sources"
base = (sources / "pairs128w2.py").read_text()
order_node = next(node for node in ast.parse(base).body
                  if isinstance(node, ast.Assign) and node.targets[0].id == "ORDER7_ROWS")
rows = ast.literal_eval(order_node.value)

def shared_prefix(left, right):
    return next((i for i, (a, b) in enumerate(zip(left, right)) if a != b), min(len(left), len(right)))

with np.load(next((out / "tree").rglob("kdivm_order7_pattern.npz"))) as fixture:
    mask = fixture["kdivm_mask"].reshape(-1, 84)
cols = [np.flatnonzero(row).tolist() for row in mask]
pairs = list(zip(rows[::2], rows[1::2], strict=True))
prefixes = [cols[i][:shared_prefix(cols[i], cols[j])] for i, j in pairs]
ranked = sorted(((shared_prefix(a, b), i, j) for i, a in enumerate(prefixes)
                 for j, b in enumerate(prefixes[:i])), reverse=True)
used, schedule = set(), []
shared = 0
for overlap, i, j in ranked:
    if overlap > 0 and i not in used and j not in used:
        schedule.extend((*pairs[i], *pairs[j]))
        used.update((i, j))
        shared += overlap
for i, pair in enumerate(pairs):
    if i not in used:
        schedule.extend(pair)
assert sorted(schedule) == list(range(252))
print(f"field loads per cell–quantity: {mask.sum() - sum(map(len, prefixes))} -> "
      f"{mask.sum() - sum(map(len, prefixes)) - shared}")

head = base[:base.index("ORDER7_ROWS = ")]
mapping = fill(", ".join(map(str, schedule)), width=109, initial_indent="    ", subsequent_indent="    ")
flux_start = base.index("@triton.jit\ndef _flux(")
allocate_start = base.index("def allocate(")
four_host = (base[allocate_start:].replace("pairs", "groups")
             .replace("cdiv(3 * nb, 2)", "cdiv(3 * nb, 4)").replace("2 * groups", "4 * groups")
             .replace("(groups, 3)", "(groups, 7)"))
(sources / "four.py").write_text(head + f"ORDER7_ROWS = (\n{mapping},\n)\n\n\n"
                                + (out / "four_rows.py").read_text() + base[flux_start:allocate_start] + four_host)

for block, warps in ((64, 2), (64, 4), (128, 4), (256, 2), (256, 4)):
    variant = (base.replace("* 128 + tl.arange(0, 128)", f"* {block} + tl.arange(0, {block})")
               .replace("((128,),", f"(({block},),")
               .replace("cells * nq, 128", f"cells * nq, {block}")
               .replace("num_warps=2", f"num_warps={warps}"))
    (sources / f"pairs{block}w{warps}.py").write_text(variant)

flux_host = base[allocate_start:]
flux_host = flux_host.replace("launch(Q, I, kDivM, star, *allocate(Q, I))", """nq = Q.shape[2]
    columns = torch.empty((3, nq, nq), dtype=torch.int32, device=Q.device)
    weights = torch.empty((3, nq, nq), dtype=star.dtype, device=Q.device)
    lengths = torch.empty((3, nq), dtype=torch.int32, device=Q.device)
    max_counts = torch.empty((3,), dtype=torch.int32, device=Q.device)
    _pack_flux[(3,)](star, columns, weights, lengths, max_counts, nq,
                    triton.next_power_of_2(nq), *star.stride())
    launch(Q, I, kDivM, *allocate(Q, I), columns, weights, lengths, max_counts)""")
flux_host = flux_host.replace("star, order, indices, counts, tmp):", "order, indices, counts, tmp, columns, weights, lengths, max_counts):")
flux_host = flux_host.replace("dst, tmp, star, size, nb, nq, *Q.stride(), *star.stride(),", "dst, tmp, columns, weights, lengths, max_counts, size, nb, nq, *Q.stride(),")
(sources / "sparseflux.py").write_text(base[:flux_start] + (out / "sparse_flux.py").read_text() + flux_host)
