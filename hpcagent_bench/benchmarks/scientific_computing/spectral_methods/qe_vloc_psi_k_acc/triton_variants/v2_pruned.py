# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Triton vloc_psi_k_acc (QE), v2: v1 (bands batched) + pruned FFTs on the sphere's bounding box.

The plane waves occupy a sphere of radius R (Miller index units) in a grid of edge nr, R ~ 0.375 nr here, so most
of the input grid is zero and most of the forward output is thrown away by the gather. QE prunes with "sticks".
Here the pruning is done by layout, with plain torch.fft calls:

  * the box [-R_d, R_d] of each axis d is stored SHIFTED to the front, at positions 0 .. W_d-1 (W_d = 2 R_d + 1).
    A frequency shift by R multiplies the real-space function by the phase e^{+2 pi i R x / nr}. After the pointwise
    multiplication by v, the forward transform of e^{+2 pi i R x/nr} f(x) v(x) at position k is the true result at
    frequency k - R: the phase cancels exactly, so the forward output is already in the same shifted box layout
    and no phase is ever applied;
  * backward: three 1-D inverse FFTs, each zero-padded with n= to the full axis (x on W3*W2 lines, then y on
    W3*nr1 lines, then z on the full nr2*nr1 lines); forward: the mirror image, truncating each axis to W_d
    after its transform. FFT lines: W^2 + W nr + nr^2 instead of 3 nr^2 per direction (0.77x at W = 0.75 nr).
  * the scatter writes into the small (W3, W2, W1) box, so the zero-fill shrinks too.

The box radii come from the data (one small Triton reduction over the plane-wave cells, then one device->host
read of three integers: the only host sync, needed because the box sizes are tensor shapes). An axis whose box
would not be smaller than the grid is left unpruned.
"""

import torch
import triton
import triton.language as tl

BLOCK = 1024
CHUNK_BYTES = 512 * 1024 * 1024


@triton.jit
def _coords(c, nr1, nr2, nr3):
    i1 = c % nr1
    t = c // nr1
    i2 = t % nr2
    i3 = t // nr2
    s1 = tl.where(i1 > nr1 // 2, i1 - nr1, i1)
    s2 = tl.where(i2 > nr2 // 2, i2 - nr2, i2)
    s3 = tl.where(i3 > nr3 // 2, i3 - nr3, i3)
    return i1, i2, i3, s1, s2, s3


@triton.jit
def box_kernel(cell, rmax, n, nr1, nr2, nr3, BLOCK: tl.constexpr):
    """rmax[d] = max |signed Miller index| along axis d over the n plane-wave cells (rmax zeroed beforehand)."""
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    c = tl.load(cell + i, mask=mask, other=0).to(tl.int64)
    _, _, _, s1, s2, s3 = _coords(c, nr1, nr2, nr3)
    tl.atomic_max(rmax + 0, tl.max(tl.abs(s1), axis=0).to(tl.int32))
    tl.atomic_max(rmax + 1, tl.max(tl.abs(s2), axis=0).to(tl.int32))
    tl.atomic_max(rmax + 2, tl.max(tl.abs(s3), axis=0).to(tl.int32))


@triton.jit
def _box_offset(c, nr1, nr2, nr3, R1, R2, R3, s3, s2, s1):
    """Offset (in complex elements, without the band term) of cell c in the shifted box; R_d < 0 = axis unpruned."""
    i1, i2, i3, t1, t2, t3 = _coords(c, nr1, nr2, nr3)
    p1 = tl.where(R1 < 0, i1, t1 + R1)
    p2 = tl.where(R2 < 0, i2, t2 + R2)
    p3 = tl.where(R3 < 0, i3, t3 + R3)
    return s1 * p1 + s2 * p2 + s3 * p3


@triton.jit
def scatter_kernel(psi, box, cell, b0, lda, n, nr1, nr2, nr3, R1, R2, R3, sb, s3, s2, s1, BLOCK: tl.constexpr):
    """box[b, p3, p2, p1] = psi[b0 + b, ig] (box zeroed beforehand); strides sb, s3, s2, s1 in complex elements."""
    b = tl.program_id(1).to(tl.int64)
    ig = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = ig < n
    c = tl.load(cell + ig, mask=mask, other=0).to(tl.int64)
    dst = box + 2 * (b * sb + _box_offset(c, nr1, nr2, nr3, R1, R2, R3, s3, s2, s1))
    src = psi + 2 * ((b0 + b) * lda + ig)
    tl.store(dst, tl.load(src, mask=mask), mask=mask)
    tl.store(dst + 1, tl.load(src + 1, mask=mask), mask=mask)


@triton.jit
def multiply_kernel(work, v, nnr, BLOCK: tl.constexpr):
    """work[b, j] *= v[j]."""
    b = tl.program_id(1).to(tl.int64)
    j = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = j < nnr
    f = tl.load(v + j, mask=mask)
    p = work + 2 * (b * nnr + j)
    tl.store(p, tl.load(p, mask=mask) * f, mask=mask)
    tl.store(p + 1, tl.load(p + 1, mask=mask) * f, mask=mask)


@triton.jit
def accumulate_kernel(box, hpsi, cell, b0, lda, n, nr1, nr2, nr3, R1, R2, R3, sb, s3, s2, s1, BLOCK: tl.constexpr):
    """hpsi[b0 + b, i] += box[b, p3, p2, p1] for i < n."""
    b = tl.program_id(1).to(tl.int64)
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    c = tl.load(cell + i, mask=mask, other=0).to(tl.int64)
    src = box + 2 * (b * sb + _box_offset(c, nr1, nr2, nr3, R1, R2, R3, s3, s2, s1))
    dst = hpsi + 2 * ((b0 + b) * lda + i)
    tl.store(dst, tl.load(dst, mask=mask) + tl.load(src, mask=mask), mask=mask)
    tl.store(dst + 1, tl.load(dst + 1, mask=mask) + tl.load(src + 1, mask=mask), mask=mask)


def _box(cell, n, nr):
    """Per axis (x, y, z): (R, W), R = -1 when the axis is left unpruned (W = nr)."""
    rmax = torch.zeros(3, dtype=torch.int32, device=cell.device)
    box_kernel[(triton.cdiv(n, BLOCK),)](cell, rmax, n, nr[0], nr[1], nr[2], BLOCK=BLOCK)
    out = []
    for r, N in zip(rmax.tolist(), nr):  # the one host sync: box sizes are tensor shapes
        out.append((r, 2 * r + 1) if 2 * r + 1 < N else (-1, N))
    return out


def _strides(t):
    """Strides (band, z, y, x) in complex elements: torch.fft may return a permuted layout."""
    return t.stride(0), t.stride(1), t.stride(2), t.stride(3)


def vloc_psi_k_acc(psi, hpsi, v, igk_k, nl, lda, n, m, nnr, nr1, nr2, nr3, ngm, ngw, nks, current_k):
    lda, n, m, nnr = int(lda), int(n), int(m), int(nnr)
    nr1, nr2, nr3 = int(nr1), int(nr2), int(nr3)
    cell = nl[igk_k[int(current_k) - 1, :n].long()]
    (R1, W1), (R2, W2), (R3, W3) = _box(cell, n, (nr1, nr2, nr3))
    psi_ri = torch.view_as_real(psi)
    hpsi_ri = torch.view_as_real(hpsi)
    chunk = max(1, min(m, CHUNK_BYTES // (nnr * psi.element_size())))
    box = torch.empty((chunk, W3, W2, W1), dtype=psi.dtype, device=psi.device)
    gn = triton.cdiv(n, BLOCK)
    geo = (nr1, nr2, nr3, R1, R2, R3)
    for b0 in range(0, m, chunk):
        nb = min(chunk, m - b0)
        x = box[:nb]
        x.zero_()
        scatter_kernel[(gn, nb)](psi_ri, torch.view_as_real(x), cell, b0, lda, n, *geo, *_strides(x), BLOCK=BLOCK)
        # backward (unscaled): x on W3*W2 lines, y on W3*nr1 lines, z on nr2*nr1 lines
        t = torch.fft.ifft(x, n=nr1, dim=3, norm="forward")
        t = torch.fft.ifft(t, n=nr2, dim=2, norm="forward")
        t = torch.fft.ifft(t, n=nr3, dim=1, norm="forward").contiguous()
        multiply_kernel[(triton.cdiv(nnr, BLOCK), nb)](torch.view_as_real(t), v, nnr, BLOCK=BLOCK)
        # forward (1/nnr): z on all lines, keep W3 planes; y, keep W2; x, keep W1
        u = torch.fft.fft(t, dim=1, norm="forward")[:, :W3]
        u = torch.fft.fft(u, dim=2, norm="forward")[:, :, :W2]
        u = torch.fft.fft(u, dim=3, norm="forward")[:, :, :, :W1]
        accumulate_kernel[(gn, nb)](torch.view_as_real(u), hpsi_ri, cell, b0, lda, n, *geo, *_strides(u), BLOCK=BLOCK)
