# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Triton vloc_psi_k_acc (QE), v9 (LAB, cross-kernel idea "fuse x v into the FFT with cuFFT callbacks"):
v8 with its three per-chunk Triton passes moved into cuFFT itself through JIT (LTO) callbacks.

v8 per chunk: fill_kernel, cufftExec(inv), multiply_kernel, cufftExec(fwd), accumulate_kernel. Each Triton pass
reads and writes the whole chunk once. Here each is a callback on the cuFFT pass that touches the data anyway:
    inverse plan, load callback   the fill: grid cell j gets psi[b0 + b, inv[j]], or 0 (the transform's input is
                                  never read from memory)
    inverse plan, store callback  the x v[j] / nnr as the result is written
    forward plan, store callback  the accumulate: hpsi[b0 + b, inv[j]] += value where inv[j] >= 0, nothing is
                                  written back to the grid
so a chunk would be 1 tiny Triton launch (the callback parameters: psi, hpsi, b0) + 2 cuFFT calls. But this cuFFT
(12.2 from CUDA 13) will not link a plan with both a load and a store callback, so the inverse plan carries one:
mode "a" = fill callback + Triton multiply, mode "b" = Triton fill + multiply callback (v9a.py / v9b.py).
The callbacks are CUDA C compiled by NVRTC to LTO-IR (cupy_backends nvrtc) and attached with
cupy.cuda.cufft.setJITCallback before the plan is made (PlanNd(prealloc_plan=...)).
Library: cupy.cuda.cufft (create, setAutoAllocation, setJITCallback, PlanNd, execC2C, execZ2Z) for the
in-place 3D transforms with load/store callbacks.
NOTE: the callbacks are hand-written CUDA C, not Triton; this is outside docs/triton_authoring.md's rules (lab only).
"""

import ctypes
import functools

import cupy
import cupy.cuda.cufft as cufft
import torch
import triton
import triton.language as tl
from cupy_backends.cuda.libs import nvrtc

BLOCK = 1024
L2_DEFAULT = 32 * 1024 * 1024
BIG_CHUNK_BYTES = 512 * 1024 * 1024
NPARAM = 8  # int64 slots: psi, hpsi, inv, v, lda, nnr, b0, (unused)
_PLANS = {}
_PARAMS = {}
_LTO = {}

CB_SRC = r"""
typedef __T__ cpx;
struct P { cpx* psi; cpx* hpsi; const int* inv; const __R__* v; long long lda; long long nnr; long long b0; long long pad; };

__device__ cpx vloc_fill(void* in, unsigned long long off, void* info, void* sh) {
    const P* p = (const P*)info;
    long long b = (long long)off / p->nnr, j = (long long)off - b * p->nnr;
    int k = p->inv[j];
    if (k < 0) { cpx z; z.x = 0; z.y = 0; return z; }
    return p->psi[(p->b0 + b) * p->lda + k];
}

__device__ void vloc_mul(void* out, unsigned long long off, cpx e, void* info, void* sh) {
    const P* p = (const P*)info;
    long long b = (long long)off / p->nnr, j = (long long)off - b * p->nnr;
    __R__ f = p->v[j] * ((__R__)1 / (__R__)p->nnr);
    e.x *= f; e.y *= f;
    ((cpx*)out)[off] = e;
}

__device__ void vloc_acc(void* out, unsigned long long off, cpx e, void* info, void* sh) {
    const P* p = (const P*)info;
    long long b = (long long)off / p->nnr, j = (long long)off - b * p->nnr;
    int k = p->inv[j];
    if (k < 0) return;
    cpx* h = p->hpsi + (p->b0 + b) * p->lda + k;
    cpx o = *h; o.x += e.x; o.y += e.y; *h = o;
}
"""


@functools.cache
def l2_bytes(index: int) -> int:
    return getattr(torch.cuda.get_device_properties(index), "L2_cache_size", 0) or L2_DEFAULT


def lto(name, double, arch):
    """LTO-IR of one callback alone (two callbacks in one plan must not both define the others' symbols)."""
    key = (name, double, arch)
    if key not in _LTO:
        head, *funcs = CB_SRC.split("\n\n__device__")
        body = next(f for f in funcs if f.split("(")[0].split()[-1] == name)
        src = (head + "\n\n__device__" + body).replace("__T__", "double2" if double else "float2").replace("__R__", "double" if double else "float")
        prog = nvrtc.createProgram(src, "vloc_cb.cu", [], [])
        try:
            nvrtc.compileProgram(prog, ["-rdc=true", "-dlto", f"--gpu-architecture=sm_{arch}"])
        except Exception as e:
            raise RuntimeError(nvrtc.getProgramLog(prog)) from e
        _LTO[key] = nvrtc.getLTOIR(prog)
        nvrtc.destroyProgram(prog)
    return _LTO[key]


def plan_stream(handle, stream):
    """cufftSetStream (CuPy has no Python binding for it): the libcufft CuPy already loaded."""
    lib = _LTO.get("lib")
    if lib is None:
        path = next(l.split()[-1] for l in open("/proc/self/maps") if "libcufft.so" in l)
        lib = _LTO["lib"] = ctypes.CDLL(path)
        lib.cufftSetStream.argtypes = [ctypes.c_int, ctypes.c_void_p]
    r = lib.cufftSetStream(handle, stream)
    if r != 0:
        raise RuntimeError(f"cufftSetStream: {r}")


def params_for(device):
    p = _PARAMS.get(device)
    if p is None:
        p = _PARAMS[device] = torch.zeros(NPARAM, dtype=torch.int64, device=f"cuda:{device}")
    return p


def make_plan(shape, double, device, stream, callbacks, params):
    """In-place C2C/Z2Z plan over the 3 grid axes of a (batch, nr3, nr2, nr1) chunk, with JIT callbacks
    [(name, cb_type)] that all read their parameters from `params` (device int64[NPARAM])."""
    major, minor = torch.cuda.get_device_capability(device)
    arch = f"{major}{minor}"
    batch, dims = shape[0], tuple(shape[1:])
    nnr = dims[0] * dims[1] * dims[2]
    with cupy.cuda.Device(device):
        h = cufft.create()
        cufft.setAutoAllocation(h, 0)
        for name, cb_type in callbacks:
            cufft.setJITCallback(h, name, lto(name, double, arch), cb_type, params.data_ptr())
        t = cufft.CUFFT_Z2Z if double else cufft.CUFFT_C2C
        plan = cufft.PlanNd(dims, None, 1, nnr, None, 1, nnr, t, batch, "C", 3, None, prealloc_plan=h)
        plan_stream(plan.handle, stream)
    return plan


def plans_for(shape, dtype, device, stream, mode):
    """mode "a": inverse load cb = fill (x v stays a Triton pass); mode "b": inverse store cb = x v (fill stays
    Triton). This cuFFT (12.2, CUDA 13) refuses a plan with both a load and a store JIT callback (link error 19)."""
    key = (shape, dtype, device, stream, mode)
    hit = _PLANS.get(key)
    if hit is None:
        double = dtype == torch.complex128
        ld = getattr(cufft, "CUFFT_CB_LD_COMPLEX_DOUBLE" if double else "CUFFT_CB_LD_COMPLEX", 1 if double else 0)
        st = getattr(cufft, "CUFFT_CB_ST_COMPLEX_DOUBLE" if double else "CUFFT_CB_ST_COMPLEX", 5 if double else 4)
        params = params_for(device)
        inv_plan = make_plan(shape, double, device, stream, [("vloc_fill", ld)] if mode == "a" else [("vloc_mul", st)],
                             params)
        fwd_plan = make_plan(shape, double, device, stream, [("vloc_acc", st)], params)
        run = cufft.execZ2Z if double else cufft.execC2C
        hit = _PLANS[key] = (inv_plan, fwd_plan, run)
    return hit


@triton.jit
def inverse_kernel(inv, cell, n, BLOCK: tl.constexpr):
    """inv[cell[ig]] = ig for ig < n (inv = -1 elsewhere; cell is injective)."""
    ig = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = ig < n
    c = tl.load(cell + ig, mask=mask, other=0).to(tl.int64)
    tl.store(inv + c, ig.to(tl.int32), mask=mask)


@triton.jit(do_not_specialize=["psi_ptr", "hpsi_ptr", "inv_ptr", "v_ptr", "lda", "nnr", "b0"])
def params_kernel(P, psi_ptr, hpsi_ptr, inv_ptr, v_ptr, lda, nnr, b0):
    """The callbacks' parameter block, written on the stream so it is ordered with the transforms."""
    tl.store(P + 0, psi_ptr.to(tl.int64))
    tl.store(P + 1, hpsi_ptr.to(tl.int64))
    tl.store(P + 2, inv_ptr.to(tl.int64))
    tl.store(P + 3, v_ptr.to(tl.int64))
    tl.store(P + 4, lda.to(tl.int64))
    tl.store(P + 5, nnr.to(tl.int64))
    tl.store(P + 6, b0.to(tl.int64))


@triton.jit
def fill_kernel(psi, work, inv, b0, lda, nnr, BLOCK: tl.constexpr):
    """work[b, j] = psi[b0 + b, inv[j]] where inv[j] >= 0, else 0: every cell written once (v8)."""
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
    """work[b, j] *= v[j] / nnr (v8)."""
    b = tl.program_id(1).to(tl.int64)
    j = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = j < nnr
    f = tl.load(v + j, mask=mask)
    f = f * (1.0 / nnr.to(f.dtype))
    p = work + 2 * (b * nnr + j)
    tl.store(p, tl.load(p, mask=mask) * f, mask=mask)
    tl.store(p + 1, tl.load(p + 1, mask=mask) * f, mask=mask)


def vloc_psi_k_acc(psi, hpsi, v, igk_k, nl, lda, n, m, nnr, nr1, nr2, nr3, ngm, ngw, nks, current_k, mode="a"):
    lda, n, m, nnr = int(lda), int(n), int(m), int(nnr)
    nr1, nr2, nr3 = int(nr1), int(nr2), int(nr3)
    dev = psi.device.index if psi.device.index is not None else torch.cuda.current_device()
    cell = nl[igk_k[int(current_k) - 1, :n].long()]  # grid cell of every plane wave (int32), once per call
    inv = torch.full((nnr,), -1, dtype=torch.int32, device=psi.device)
    inverse_kernel[(triton.cdiv(n, BLOCK),)](inv, cell, n, BLOCK=BLOCK)
    v = v.contiguous()
    band_bytes = nnr * psi.element_size()
    l2 = l2_bytes(dev)
    chunk_bytes = l2 // 2 if band_bytes <= l2 else BIG_CHUNK_BYTES
    chunk = max(1, min(m, chunk_bytes // band_bytes))
    a = torch.empty((chunk, nr3, nr2, nr1), dtype=psi.dtype, device=psi.device)
    ptr = a.data_ptr()
    a_ri, psi_ri = torch.view_as_real(a), torch.view_as_real(psi)
    gc = triton.cdiv(nnr, BLOCK)
    stream = torch.cuda.current_stream(psi.device).cuda_stream
    params = params_for(dev)
    inverse, forward = cufft.CUFFT_INVERSE, cufft.CUFFT_FORWARD
    pp, hp, ip, vp = psi.data_ptr(), hpsi.data_ptr(), inv.data_ptr(), v.data_ptr()
    for b0 in range(0, m, chunk):
        nb = min(chunk, m - b0)
        inv_plan, fwd_plan, run = plans_for((nb, nr3, nr2, nr1), psi.dtype, dev, stream, mode)
        params_kernel[(1,)](params, pp, hp, ip, vp, lda, nnr, b0)
        if mode == "a":
            run(inv_plan.handle, ptr, ptr, inverse)  # fill (load cb) -> backward FFT, in place
            multiply_kernel[(gc, nb)](a_ri, v, nnr, BLOCK=BLOCK)
        else:
            fill_kernel[(gc, nb)](psi_ri, a_ri, inv, b0, lda, nnr, BLOCK=BLOCK)
            run(inv_plan.handle, ptr, ptr, inverse)  # backward FFT -> x v/nnr (store cb), in place
        run(fwd_plan.handle, ptr, ptr, forward)  # forward FFT -> hpsi += (store cb), grid not written back
