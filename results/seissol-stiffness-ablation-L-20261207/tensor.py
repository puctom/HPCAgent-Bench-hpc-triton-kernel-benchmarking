"""Tensor-core kernels appended to the tiled-scratch scalar control."""

@triton.jit
def _classify(A, tiles, NB: tl.constexpr, A0: tl.constexpr, A1: tl.constexpr, A2: tl.constexpr):
    direction, row_tile, col_tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    rows = row_tile * 32 + tl.arange(0, 32)[:, None]
    cols = col_tile * 16 + tl.arange(0, 16)[None, :]
    values = tl.load(A + direction * A0 + rows * A1 + cols * A2,
                     (rows < NB) & (cols < NB), other=0)
    nnz = tl.sum(tl.sum((values != 0).to(tl.int32), 0), 0)
    index = (direction * triton.cdiv(NB, 32) + row_tile) * triton.cdiv(NB, 16) + col_tile
    tl.store(tiles + index, nnz)


@triton.jit
def _round_tf32(x):
    return tl.inline_asm_elementwise(
        "cvt.rna.tf32.f32 $0, $1;", constraints="=f,f", args=[x],
        dtype=tl.float32, is_pure=True, pack=1,
    )


@triton.jit
def _tensor_stiffness(I, A, tmp, tiles, BATCH: tl.constexpr, NB: tl.constexpr, NQ: tl.constexpr,
                      I0: tl.constexpr, I1: tl.constexpr, I2: tl.constexpr,
                      A0: tl.constexpr, A1: tl.constexpr, A2: tl.constexpr,
                      MIN_NNZ: tl.constexpr, ADD_RESIDUAL: tl.constexpr):
    row_tile, direction = tl.program_id(1), tl.program_id(2)
    rows = row_tile * 32 + tl.arange(0, 32)
    fields = tl.program_id(0) * 32 + tl.arange(0, 32)
    b, q = fields // NQ, fields % NQ
    blocks: tl.constexpr = triton.cdiv(NB, 16)
    tile_offset = (direction * triton.cdiv(NB, 32) + row_tile) * blocks
    acc = tl.full((32, 32), 0, tl.float32)
    used_tile = tl.full((), False, tl.int1)
    for block in range(blocks):
        include = True
        if MIN_NNZ > 0:
            include = tl.load(tiles + tile_offset + block) >= MIN_NNZ
        used_tile = used_tile | include
        if include:
            cols = block * 16 + tl.arange(0, 16)
            a = tl.load(A + direction * A0 + rows[:, None] * A1 + cols[None, :] * A2,
                        (rows[:, None] < NB) & (cols[None, :] < NB), other=0)
            x = tl.load(I + b[None, :] * I0 + cols[:, None] * I1 + q[None, :] * I2,
                        (cols[:, None] < NB) & (b[None, :] < BATCH), other=0)
            ah, xh = _round_tf32(a), _round_tf32(x)
            al, xl = _round_tf32(a - ah), _round_tf32(x - xh)
            acc = tl.dot(al, xh, acc, input_precision="tf32")
            acc = tl.dot(ah, xl, acc, input_precision="tf32")
            acc = tl.dot(ah, xh, acc, input_precision="tf32")
    padded: tl.constexpr = triton.cdiv(BATCH, 16) * 16
    offset = (((direction * padded + b[None, :] // 16 * 16) * NB
               + rows[:, None] * 16 + b[None, :] % 16) * NQ + q[None, :])
    mask = (rows[:, None] < NB) & (b[None, :] < BATCH)
    if ADD_RESIDUAL:
        if used_tile:
            acc += tl.load(tmp + offset, mask, other=0)
            tl.store(tmp + offset, acc, mask)
    else:
        tl.store(tmp + offset, acc, mask)


def kernel(Q, I, kDivM, star):
    if I.dtype != torch.float32:
        return scalar_kernel(Q, I, kDivM, star)
    batch, nb, nq = Q.shape
    order, indices, counts, tmp = allocate(Q, I)
    columns = torch.empty((3, nq, nq), dtype=torch.int32, device=Q.device)
    weights = torch.empty((3, nq, nq), dtype=star.dtype, device=Q.device)
    lengths = torch.empty((3, nq), dtype=torch.int32, device=Q.device)
    max_counts = torch.empty((3,), dtype=torch.int32, device=Q.device)
    _pack_flux[(3,)](star, columns, weights, lengths, max_counts, nq,
                    triton.next_power_of_2(nq), *star.stride())
    rows, cols = triton.cdiv(nb, 32), triton.cdiv(nb, 16)
    tiles = None
    if MIN_NNZ:
        tiles = torch.empty((3, rows, cols), dtype=torch.int32, device=Q.device)
        _classify[(3, rows, cols)](kDivM, tiles, nb, *kDivM.stride())
    groups = triton.cdiv(3 * nb, 4)
    if HYBRID:
        _pack[(groups,)](kDivM, order, indices, counts, nb, *kDivM.stride(),
                        triton.next_power_of_2(nb), tiles)
    for start in range(0, batch, 2560):
        end = min(start + 2560, batch)
        field, dst = I[start:end], Q[start:end]
        cells = end - start
        size = cells * nb * nq
        if HYBRID:
            _stiffness[(triton.cdiv(cells * nq, 128) * groups,)](
                field, kDivM, tmp, order, indices, counts, cells, nb, nq,
                *I.stride(), *kDivM.stride(), num_warps=2, enable_fp_fusion=True,
            )
        _tensor_stiffness[(triton.cdiv(cells * nq, 32), rows, 3)](
            field, kDivM, tmp, tiles, cells, nb, nq, *I.stride(), *kDivM.stride(),
            MIN_NNZ, HYBRID, num_warps=4,
        )
        _flux[(triton.cdiv(size, 256),)](
            dst, tmp, columns, weights, lengths, max_counts, size, nb, nq, *Q.stride(), enable_fp_fusion=False,
        )
