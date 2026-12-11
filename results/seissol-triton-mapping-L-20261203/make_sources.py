"""Build three independent variants from the archived SeisSol winner."""
from pathlib import Path

sources = Path(__file__).resolve().parent / "sources"
winner = (sources / "winner.py").read_text()


def replace(source, old, new):
    assert source.count(old) == 1, old
    return source.replace(old, new)


def section(source, start, end, new):
    first = source.index(start)
    last = source.index(end, first + len(start))
    return source[:first] + new + source[last:]


union = section(winner, "@triton.jit\ndef _common(", "@triton.jit\ndef _weights(", '''@triton.jit
def _pack(matrix, order, indices, masks, counts, NB: tl.constexpr,
          S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr, BLOCK: tl.constexpr):
    group = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    bits = tl.full((BLOCK,), 0, tl.int32)
    for side in tl.static_range(4):
        row = tl.load(order + 4 * group + side)
        bits |= _live(matrix, row, col, NB, S0, S1, S2).to(tl.int32) << side
    live = bits != 0
    slot = tl.cumsum(live.to(tl.int32), 0) - 1
    tl.store(indices + group * NB + slot, col, live)
    tl.store(masks + group * NB + slot, bits, live)
    tl.store(counts + group, tl.sum(live.to(tl.int32), 0))


@triton.jit
def _accumulate(value, x, weight, live):
    coeff = tl.load(weight, live, other=0)
    return tl.where(live, value + coeff * x, value)


''')
union = section(union, "    cols = indices + ", "    dst = tmp + b", '''    cols = indices + group * NB
    membership = masks + group * NB
    a0 = tl.zeros((128,), tmp.dtype.element_ty)
    a1 = tl.zeros((128,), tmp.dtype.element_ty)
    a2 = tl.zeros((128,), tmp.dtype.element_ty)
    a3 = tl.zeros((128,), tmp.dtype.element_ty)
    for entry in range(tl.load(counts + group)):
        col = tl.load(cols + entry)
        bits = tl.load(membership + entry)
        x = tl.load(field + col * I1, valid, other=0)
        a0 = _accumulate(a0, x, w0 + col * K2, (bits & 1) != 0)
        a1 = _accumulate(a1, x, w1 + col * K2, (bits & 2) != 0)
        a2 = _accumulate(a2, x, w2 + col * K2, (bits & 4) != 0)
        a3 = _accumulate(a3, x, w3 + col * K2, (bits & 8) != 0)
''')
union = union.replace("order, indices, counts", "order, indices, masks, counts")
union = replace(union, "    indices = torch.empty((4 * groups, nb), dtype=torch.int32, device=Q.device)\n"
                "    counts = torch.empty((groups, 7), dtype=torch.int32, device=Q.device)",
                "    indices = torch.empty((groups, nb), dtype=torch.int32, device=Q.device)\n"
                "    masks = torch.empty_like(indices)\n"
                "    counts = torch.empty((groups,), dtype=torch.int32, device=Q.device)")

flux = replace(winner, "@triton.jit\ndef _pack_flux(star, columns, weights, counts, max_counts,", '''@triton.jit
def _star_columns(p):
    # Columns for the benchmark's nine-quantity elastic star pattern.
    q0 = tl.where(p < 6, tl.where(p == 4, 7, 6), p - 6)
    q1 = tl.where(p < 4, 7, tl.where(p < 6, 8, tl.where(p == 8, 4, 3)))
    q2 = tl.where(p < 6, 8, tl.where(p == 7, 4, 5))
    return q0, q1, q2


@triton.jit
def _pack_flux(star, columns, weights, counts, max_counts, official,''')
flux = replace(flux, "    live = coeff != 0\n    slot =", '''    live = coeff != 0
    if NQ == 9:
        q0, q1, q2 = _star_columns(p)
        expected = (p < 9) & ((q == q0) | (q == q1) | (((p < 3) | (p >= 6)) & (q == q2)))
        equivalent = tl.min(tl.min((expected == live).to(tl.int32), 0), 0)
        tl.store(official + d, equivalent)
    slot =''')
flux = replace(flux, "def _flux(Q, tmp, columns,", "def _general_flux(Q, tmp, columns,")
special = '''@triton.jit
def _fixed_flux(Q, tmp, star, SIZE: tl.constexpr, NB: tl.constexpr,
                Q0: tl.constexpr, Q1: tl.constexpr, Q2: tl.constexpr,
                S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr):
    # A row consists of the nine quantities for one (cell, basis) pair.
    row = tl.program_id(0) * 32 + tl.arange(0, 32)
    p = tl.arange(0, 16)
    q0, q1, q2 = _star_columns(tl.minimum(p, 8))
    live = (row[:, None] * 9 < SIZE) & (p[None, :] < 9)
    third = (p < 3) | ((p >= 6) & (p < 9))
    value = tl.zeros((32, 16), Q.dtype.element_ty)
    for d in range(3):
        x = tl.load(tmp + d * SIZE + row[:, None] * 9 + p[None, :], live, other=0)
        x0 = tl.gather(x, tl.broadcast_to(q0[None, :], (32, 16)), axis=1)
        x1 = tl.gather(x, tl.broadcast_to(q1[None, :], (32, 16)), axis=1)
        x2 = tl.gather(x, tl.broadcast_to(q2[None, :], (32, 16)), axis=1)
        weights = star + d * S0 + p * S2
        w0 = tl.load(weights + q0 * S1, p < 9, other=0)
        w1 = tl.load(weights + q1 * S1, p < 9, other=0)
        w2 = tl.load(weights + q2 * S1, third, other=0)
        value += x0 * w0[None, :]
        value += x1 * w1[None, :]
        value = tl.where(third[None, :], value + x2 * w2[None, :], value)
    dst = Q + ((row // NB) * Q0 + (row % NB) * Q1)[:, None] + p[None, :] * Q2
    tl.store(dst, tl.load(dst, live, other=0) + value, live)


@triton.jit
def _flux(Q, tmp, star, columns, weights, counts, max_counts, official,
          SIZE: tl.constexpr, NB: tl.constexpr, NQ: tl.constexpr,
          Q0: tl.constexpr, Q1: tl.constexpr, Q2: tl.constexpr,
          S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr):
    if NQ == 9:
        exact = (tl.load(official) & tl.load(official + 1) & tl.load(official + 2)) != 0
        if exact:
            if tl.program_id(0) * (32 * 9) < SIZE:
                _fixed_flux(Q, tmp, star, SIZE, NB, Q0, Q1, Q2, S0, S1, S2)
        else:
            _general_flux(Q, tmp, columns, weights, counts, max_counts, SIZE, NB, NQ, Q0, Q1, Q2)
    else:
        _general_flux(Q, tmp, columns, weights, counts, max_counts, SIZE, NB, NQ, Q0, Q1, Q2)


'''
flux = replace(flux, "\n\n\n\ndef allocate(", "\n\n" + special + "def allocate(")
flux = replace(flux, "    _pack_flux[(3,)](star, columns, weights, lengths, max_counts, nq,",
               "    official = torch.empty((3,), dtype=torch.int32, device=Q.device)\n"
               "    _pack_flux[(3,)](star, columns, weights, lengths, max_counts, official, nq,")
flux = replace(flux, "launch(Q, I, kDivM, *allocate(Q, I), columns, weights, lengths, max_counts)",
               "launch(Q, I, kDivM, *allocate(Q, I), star, columns, weights, lengths, max_counts, official)")
flux = replace(flux, "def launch(Q, I, kDivM, order, indices, counts, tmp, columns, weights, lengths, max_counts):",
               "def launch(Q, I, kDivM, order, indices, counts, tmp, star, columns, weights, lengths, max_counts, official):")
flux = replace(flux, "dst, tmp, columns, weights, lengths, max_counts, size, nb, nq, *Q.stride(), enable_fp_fusion=False",
               "dst, tmp, star, columns, weights, lengths, max_counts, official, size, nb, nq,\n"
               "            *Q.stride(), *star.stride(), enable_fp_fusion=False")

scratch = replace(winner, "    tl.store(dst + ((row // NB) * BATCH * NB + row % NB) * NQ, value, valid & (row < 3 * NB))",
                  "    padded: tl.constexpr = ((BATCH + 15) // 16) * 16\n"
                  "    offset = ((row // NB) * padded * NB + (row % NB) * 16) * NQ\n"
                  "    tl.store(dst + offset, value, valid & (row < 3 * NB))")
scratch = replace(scratch, "    dst = tmp + b * NB * NQ + q",
                  "    dst = tmp + ((b // 16) * NB * 16 + b % 16) * NQ + q")
scratch = replace(scratch, "    value = tl.zeros((256,), Q.dtype.element_ty)\n    for d in range(3):",
                  "    padded: tl.constexpr = ((SIZE // (NB * NQ) + 15) // 16) * 16\n"
                  "    offset = (((b // 16) * NB + k) * 16 + b % 16) * NQ\n"
                  "    value = tl.zeros((256,), Q.dtype.element_ty)\n    for d in range(3):")
scratch = replace(scratch, "tmp + d * SIZE + (idx // NQ) * NQ + q",
                  "tmp + d * padded * NB * NQ + offset + q")
scratch = replace(scratch, "    tmp = torch.empty((3, min(batch, 2560), nb, nq), dtype=I.dtype, device=I.device)",
                  "    padded = triton.cdiv(min(batch, 2560), 16) * 16\n"
                  "    tmp = torch.empty((3, padded, nb, nq), dtype=I.dtype, device=I.device)")

for name, code in (("union", union), ("fixedflux", flux), ("tiledscratch", scratch)):
    compile(code, f"{name}.py", "exec")
    (sources / f"{name}.py").write_text(code)
