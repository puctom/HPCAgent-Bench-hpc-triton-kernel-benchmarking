# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Triton vloc_psi_k_acc (QE), v13: v11's fills + in-place cuFFT; the gather runs in the forward transform's store callback.

Measured per-kernel costs (fp32, torch.profiler, dev.py) decided each piece:
  * gather-accumulate as a cuFFT store callback: the forward transform's last pass with the callback costs 61 us
    per band at XL, against 27 (plain pass) + 49 (gather kernel); at L 41 against 24 + 29 per chunk. The
    callback writes only hpsi, never the grid (v12 also wrote zeros to the grid from the callback, to skip the
    zero-fill: that pass then took 129 instead of 41 us at L);
  * grid fill: one band per chunk (XL) -> zero-fill + scatter (the one-pass fill reads a 9 MB inverse map per
    band: 66 against 16 + 38 us); several bands per chunk (L) -> the one-pass fill (one launch fewer per chunk,
    which is what L is short of);
  * load callback (psi read inside cuFFT's first pass) and multiply-by-v store callback: both slower than the
    kernels they replace (v10, v9), so the backward transform stays plain and the multiply a Triton kernel.
Per chunk: fill (or zero + scatter), backward exec, multiply, forward exec. Chunks as in v4 (half the L2);
buffer, plans and the callback's info block cached across calls; the fill / scatter kernel writes the chunk's
first band into the info block.

Library: cupy.fft.config.set_cufft_callbacks (cb_ver="jit") + cupyx.scipy.fft.get_fft_plan: cuFFT plans (the
forward one with an LTO store callback), executed in place
"""

import functools
import os

import cupy
import cupy.cuda.cufft
import cupyx.scipy.fft
import torch
import triton
import triton.language as tl

BLOCK = 1024
L2_DEFAULT = 32 * 1024 * 1024
BIG_CHUNK_BYTES = 512 * 1024 * 1024
FORCE_BANDS = int(os.environ.get("VLOC_BANDS", 0))  # dev sweeps only: bands per chunk
FWD, INV = cupy.cuda.cufft.CUFFT_FORWARD, cupy.cuda.cufft.CUFFT_INVERSE

# info block (int64[8]): hpsi, inv pointers; lda; nnr; b0 (the chunk's first band, written by the scatter kernel)
ACC = r"""
#include <cufftXt.h>
typedef {C} cplx;
struct Info {{ cplx* hpsi; const int* inv; long long lda; long long nnr; long long b0; }};
__device__ void vloc_acc(void* dataOut, unsigned long long offset, cplx e, void* callerInfo, void* sharedPtr) {{
    const Info* p = (const Info*)callerInfo;
    unsigned int nnr = (unsigned int)p->nnr, o = (unsigned int)offset;
    unsigned int b = o / nnr, j = o - b * nnr;
    int k = p->inv[j];
    if (k >= 0) {{
        cplx* h = p->hpsi + (p->b0 + b) * p->lda + k;
        cplx g = *h; g.x += e.x; g.y += e.y; *h = g;
    }}
}}
"""


@functools.cache
def l2_bytes(index: int) -> int:
    return getattr(torch.cuda.get_device_properties(index), "L2_cache_size", 0) or L2_DEFAULT


@functools.cache
def setup(shape, dtype, index):
    """Chunk buffer (CuPy + torch real view), info block (CuPy + torch view), backward plan, forward plan (callback)."""
    fp32 = dtype == torch.complex64
    with cupy.cuda.Device(index):
        x = cupy.zeros(shape, dtype=cupy.complex64 if fp32 else cupy.complex128)
        info = cupy.zeros(8, dtype=cupy.int64)
        bwd = cupyx.scipy.fft.get_fft_plan(x, axes=(1, 2, 3), value_type="C2C")
        src = ACC.format(C="cufftComplex" if fp32 else "cufftDoubleComplex")
        with cupy.fft.config.set_cufft_callbacks(cb_store=src, cb_store_name="vloc_acc", cb_store_data=info.data,
                                                 cb_ver="jit"):
            fwd = cupyx.scipy.fft.get_fft_plan(x, axes=(1, 2, 3), value_type="C2C")
    xt = torch.from_dlpack(x)
    return x, xt, torch.view_as_real(xt), torch.from_dlpack(info), bwd, fwd


@triton.jit
def inverse_kernel(inv, cell, n, BLOCK: tl.constexpr):
    """inv[cell[ig]] = ig for ig < n (inv filled with -1 beforehand; cells are distinct)."""
    ig = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = ig < n
    c = tl.load(cell + ig, mask=mask, other=0).to(tl.int64)
    tl.store(inv + c, ig.to(tl.int32), mask=mask)


@triton.jit(do_not_specialize=["lda", "nnr"])
def info_kernel(info, hpsi, inv, lda, nnr):
    """info[0:5] = hpsi, inv pointers, lda, nnr, 0 (written on the device: no host-to-device copy, no sync)."""
    tl.store(info + 0, hpsi.to(tl.int64))
    tl.store(info + 1, inv.to(tl.int64))
    tl.store(info + 2, lda.to(tl.int64))
    tl.store(info + 3, nnr.to(tl.int64))
    tl.store(info + 4, 0)


@triton.jit(do_not_specialize=["b0"])
def scatter_kernel(psi, work, cell, info, b0, lda, n, nnr, BLOCK: tl.constexpr):
    """work[b, cell[ig]] = psi[b0 + b, ig] for ig < n (work zeroed beforehand); info[4] = b0."""
    b = tl.program_id(1).to(tl.int64)
    ig = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = ig < n
    c = tl.load(cell + ig, mask=mask).to(tl.int64)
    src = psi + 2 * ((b0 + b) * lda + ig)
    dst = work + 2 * (b * nnr + c)
    tl.store(dst, tl.load(src, mask=mask), mask=mask)
    tl.store(dst + 1, tl.load(src + 1, mask=mask), mask=mask)
    if (tl.program_id(0) == 0) & (tl.program_id(1) == 0):
        tl.store(info + 4, b0.to(tl.int64))


@triton.jit(do_not_specialize=["b0"])
def fill_kernel(psi, work, inv, info, b0, lda, nnr, BLOCK: tl.constexpr):
    """work[b, j] = psi[b0 + b, inv[j]] where inv[j] >= 0, else 0: every cell written once; info[4] = b0."""
    b = tl.program_id(1).to(tl.int64)
    j = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = j < nnr
    k = tl.load(inv + j, mask=mask, other=-1).to(tl.int64)
    hit = mask & (k >= 0)
    src = psi + 2 * ((b0 + b) * lda + k)
    dst = work + 2 * (b * nnr + j)
    tl.store(dst, tl.load(src, mask=hit, other=0.0), mask=mask)
    tl.store(dst + 1, tl.load(src + 1, mask=hit, other=0.0), mask=mask)
    if (tl.program_id(0) == 0) & (tl.program_id(1) == 0):
        tl.store(info + 4, b0.to(tl.int64))


@triton.jit
def multiply_kernel(work, v, nnr, BLOCK: tl.constexpr):
    """work[b, j] *= v[j] / nnr."""
    b = tl.program_id(1).to(tl.int64)
    j = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = j < nnr
    f = tl.load(v + j, mask=mask)
    f = f * (1.0 / nnr.to(f.dtype))
    p = work + 2 * (b * nnr + j)
    tl.store(p, tl.load(p, mask=mask) * f, mask=mask)
    tl.store(p + 1, tl.load(p + 1, mask=mask) * f, mask=mask)


def vloc_psi_k_acc(psi, hpsi, v, igk_k, nl, lda, n, m, nnr, nr1, nr2, nr3, ngm, ngw, nks, current_k):
    lda, n, m, nnr = int(lda), int(n), int(m), int(nnr)
    nr1, nr2, nr3 = int(nr1), int(nr2), int(nr3)
    cell = nl[igk_k[int(current_k) - 1, :n].long()]  # grid cell of every (k+G) plane wave, int32
    index = psi.device.index if psi.device.index is not None else torch.cuda.current_device()
    band_bytes = nnr * psi.element_size()
    l2 = l2_bytes(index)
    chunk = max(1, min(m, (l2 // 2 if band_bytes <= l2 else BIG_CHUNK_BYTES) // band_bytes))
    if FORCE_BANDS:
        chunk = min(m, FORCE_BANDS)
    full = setup((chunk, nr3, nr2, nr1), psi.dtype, index)
    last = full if m % chunk == 0 else setup((m % chunk, nr3, nr2, nr1), psi.dtype, index)
    inv = torch.full((nnr,), -1, dtype=torch.int32, device=psi.device)
    inverse_kernel[(triton.cdiv(n, BLOCK),)](inv, cell, n, BLOCK=BLOCK)
    for s in {id(full): full, id(last): last}.values():
        info_kernel[(1,)](s[3], hpsi.data_ptr(), inv.data_ptr(), lda, nnr)
    psi_ri = torch.view_as_real(psi)
    gn, gc = triton.cdiv(n, BLOCK), triton.cdiv(nnr, BLOCK)
    with cupy.cuda.ExternalStream(torch.cuda.current_stream(psi.device).cuda_stream, index):
        for b0 in range(0, m, chunk):
            x, xt, x_ri, info, bwd, fwd = full if b0 + chunk <= m else last
            nb = x.shape[0]
            if chunk == 1:
                xt.zero_()
                scatter_kernel[(gn, nb)](psi_ri, x_ri, cell, info, b0, lda, n, nnr, BLOCK=BLOCK)
            else:
                fill_kernel[(gc, nb)](psi_ri, x_ri, inv, info, b0, lda, nnr, BLOCK=BLOCK)
            bwd.fft(x, x, INV)  # backward, unscaled (QE), in place
            multiply_kernel[(gc, nb)](x_ri, v, nnr, BLOCK=BLOCK)
            fwd.fft(x, x, FWD)  # forward, unscaled; hpsi += sphere cells (store callback)
