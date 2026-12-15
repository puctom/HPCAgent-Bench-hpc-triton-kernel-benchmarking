# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Triton vloc_psi_k_acc (QE), v9 / v10: v8 with two of its three Triton passes moved into cuFFT callbacks.

In fp32 every kernel of v8 runs near the memory limit, so what is left to save is passes over the band grid.
cuFFT LTO (JIT) callbacks run user code inside cuFFT's own first (load) or last (store) pass:
  * forward transform, store callback (both versions): adds the sphere cells into hpsi and writes nothing
    else: the gather pass and the grid write of cuFFT's last pass disappear;
  * MODE "mulv" (v9): backward transform, store callback multiplies by v / nnr while cuFFT writes its last pass:
    the multiply pass disappears; the grid is still filled by v8's one-pass fill kernel;
  * MODE "load" (v10): backward transform, load callback reads psi through the inverse map (cell -> plane wave,
    or 0): the fill pass disappears; the multiply stays a Triton kernel.
Both at once (load + store callback on one plan) fails in CuPy 14.2's JIT callback manager (KeyError 19 when
the plan is made), so each plan carries one callback. The callbacks read a small info block (pointers, lda,
nnr, and the chunk's first band, updated per chunk by an 8-byte device copy). Chunking as in v4 (half the L2);
plans, buffer and info block cached across calls; callbacks compiled once per process by CuPy (NVRTC, LTO).

Library: cupy.fft.config.set_cufft_callbacks (cb_ver="jit") + cupyx.scipy.fft.get_fft_plan: cuFFT plans with
LTO callbacks, executed in place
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
MODE = "load"  # v10; v9 = "mulv"
FORCE_BANDS = int(os.environ.get("VLOC_BANDS", 0))  # dev sweeps only: bands per chunk
FWD, INV = cupy.cuda.cufft.CUFFT_FORWARD, cupy.cuda.cufft.CUFFT_INVERSE
# info block (int64): psi, hpsi, v, inv pointers; lda; nnr; b0 (the chunk's first band, updated per chunk)
I_PSI, I_HPSI, I_V, I_INV, I_LDA, I_NNR, I_B0 = range(7)

SRC = r"""
#include <cufftXt.h>
typedef {C} cplx;
typedef {R} real;
struct Info {{ const cplx* psi; cplx* hpsi; const real* v; const int* inv; long long lda; long long nnr; long long b0; }};
"""
LOAD = SRC + r"""
__device__ cplx vloc_load(void* dataIn, unsigned long long offset, void* callerInfo, void* sharedPtr) {{
    const Info* p = (const Info*)callerInfo;
    unsigned int nnr = (unsigned int)p->nnr, o = (unsigned int)offset;
    unsigned int b = o / nnr, j = o - b * nnr;
    int k = p->inv[j];
    cplx z; z.x = 0; z.y = 0;
    if (k >= 0) z = p->psi[(p->b0 + b) * p->lda + k];
    return z;
}}
"""
MULV = SRC + r"""
__device__ void vloc_mulv(void* dataOut, unsigned long long offset, cplx e, void* callerInfo, void* sharedPtr) {{
    const Info* p = (const Info*)callerInfo;
    unsigned int nnr = (unsigned int)p->nnr, o = (unsigned int)offset;
    real f = p->v[o % nnr] * ((real)1 / (real)nnr);
    e.x *= f; e.y *= f;
    ((cplx*)dataOut)[offset] = e;
}}
"""
ACC = SRC + r"""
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
    """Chunk buffer (CuPy), info block (CuPy int64[8], also as a torch view) and the backward / forward plans."""
    fp32 = dtype == torch.complex64
    t = dict(C="cufftComplex" if fp32 else "cufftDoubleComplex", R="float" if fp32 else "double")
    with cupy.cuda.Device(index):
        x = cupy.empty(shape, dtype=cupy.complex64 if fp32 else cupy.complex128)
        info = cupy.zeros(8, dtype=cupy.int64)
        cb = (dict(cb_load=LOAD.format(**t), cb_load_name="vloc_load", cb_load_data=info.data) if MODE == "load"
              else dict(cb_store=MULV.format(**t), cb_store_name="vloc_mulv", cb_store_data=info.data))
        with cupy.fft.config.set_cufft_callbacks(**cb, cb_ver="jit"):
            bwd = cupyx.scipy.fft.get_fft_plan(x, axes=(1, 2, 3), value_type="C2C")
        with cupy.fft.config.set_cufft_callbacks(
            cb_store=ACC.format(**t), cb_store_name="vloc_acc", cb_store_data=info.data, cb_ver="jit"):
            fwd = cupyx.scipy.fft.get_fft_plan(x, axes=(1, 2, 3), value_type="C2C")
    return x, info, torch.view_as_real(torch.from_dlpack(x)), bwd, fwd


@triton.jit
def inverse_kernel(inv, igk, nl, n, BLOCK: tl.constexpr):
    """inv[nl[igk[ig]]] = ig for ig < n (inv filled with -1 beforehand; nl is injective)."""
    ig = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = ig < n
    c = tl.load(nl + tl.load(igk + ig, mask=mask, other=0), mask=mask, other=0).to(tl.int64)
    tl.store(inv + c, ig.to(tl.int32), mask=mask)


@triton.jit
def fill_kernel(psi, work, inv, b0, lda, nnr, BLOCK: tl.constexpr):
    """work[b, j] = psi[b0 + b, inv[j]] where inv[j] >= 0, else 0: every cell written once (v9)."""
    b = tl.program_id(1).to(tl.int64)
    j = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = j < nnr
    k = tl.load(inv + j, mask=mask, other=-1).to(tl.int64)
    hit = mask & (k >= 0)
    src = psi + 2 * ((b0 + b) * lda + k)
    dst = work + 2 * (b * nnr + j)
    tl.store(dst, tl.load(src, mask=hit, other=0.0), mask=mask)
    tl.store(dst + 1, tl.load(src + 1, mask=hit, other=0.0), mask=mask)


@triton.jit
def multiply_kernel(work, v, nnr, BLOCK: tl.constexpr):
    """work[b, j] *= v[j] / nnr (v10)."""
    b = tl.program_id(1).to(tl.int64)
    j = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = j < nnr
    f = tl.load(v + j, mask=mask)
    f = f * (1.0 / nnr.to(f.dtype))
    p = work + 2 * (b * nnr + j)
    tl.store(p, tl.load(p, mask=mask) * f, mask=mask)
    tl.store(p + 1, tl.load(p + 1, mask=mask) * f, mask=mask)


@triton.jit
def info_kernel(info, b0s, psi, hpsi, v, inv, lda, nnr, chunk, nchunks, BLOCK: tl.constexpr):
    """info[0:7] = pointers, lda, nnr, 0; b0s[k] = k * chunk: no host-to-device copy, no sync."""
    tl.store(info + 0, psi.to(tl.int64))
    tl.store(info + 1, hpsi.to(tl.int64))
    tl.store(info + 2, v.to(tl.int64))
    tl.store(info + 3, inv.to(tl.int64))
    tl.store(info + 4, lda.to(tl.int64))
    tl.store(info + 5, nnr.to(tl.int64))
    tl.store(info + 6, 0)
    k = tl.arange(0, BLOCK)
    for k0 in range(0, nchunks, BLOCK):
        kk = k0 + k
        tl.store(b0s + kk, kk.to(tl.int64) * chunk, mask=kk < nchunks)


def vloc_psi_k_acc(psi, hpsi, v, igk_k, nl, lda, n, m, nnr, nr1, nr2, nr3, ngm, ngw, nks, current_k):
    lda, n, m, nnr = int(lda), int(n), int(m), int(nnr)
    nr1, nr2, nr3 = int(nr1), int(nr2), int(nr3)
    igk = igk_k[int(current_k) - 1]
    index = psi.device.index if psi.device.index is not None else torch.cuda.current_device()
    band_bytes = nnr * psi.element_size()
    l2 = l2_bytes(index)
    chunk = max(1, min(m, (l2 // 2 if band_bytes <= l2 else BIG_CHUNK_BYTES) // band_bytes))
    if FORCE_BANDS:
        chunk = min(m, FORCE_BANDS)
    nchunks = triton.cdiv(m, chunk)
    full = setup((chunk, nr3, nr2, nr1), psi.dtype, index)
    last = full if m % chunk == 0 else setup((m % chunk, nr3, nr2, nr1), psi.dtype, index)
    inv = torch.full((nnr,), -1, dtype=torch.int32, device=psi.device)
    inverse_kernel[(triton.cdiv(n, BLOCK),)](inv, igk, nl, n, BLOCK=BLOCK)
    b0s = torch.empty(nchunks, dtype=torch.int64, device=psi.device)
    for s in {id(full): full, id(last): last}.values():
        info_kernel[(1,)](torch.from_dlpack(s[1]), b0s, psi.data_ptr(), hpsi.data_ptr(), v.data_ptr(), inv.data_ptr(), lda, nnr,
                          chunk, nchunks, BLOCK=128)
    psi_ri = torch.view_as_real(psi)
    gc = triton.cdiv(nnr, BLOCK)
    stream = torch.cuda.current_stream(psi.device).cuda_stream
    with cupy.cuda.ExternalStream(stream, index):
        for k in range(nchunks):
            x, info, x_ri, bwd, fwd = full if k < nchunks - 1 else last
            nb = x.shape[0]
            cupy.cuda.runtime.memcpyAsync(info.data.ptr + 8 * I_B0, b0s.data_ptr() + 8 * k, 8,
                                          cupy.cuda.runtime.memcpyDeviceToDevice, stream)
            if MODE == "load":
                bwd.fft(x, x, INV)  # psi -> grid in the load callback; backward, unscaled (QE)
                multiply_kernel[(gc, nb)](x_ri, v, nnr, BLOCK=BLOCK)
            else:
                fill_kernel[(gc, nb)](psi_ri, x_ri, inv, k * chunk, lda, nnr, BLOCK=BLOCK)
                bwd.fft(x, x, INV)  # backward, unscaled; x v/nnr in the store callback
            fwd.fft(x, x, FWD)  # forward, unscaled; hpsi += sphere cells in the store callback
