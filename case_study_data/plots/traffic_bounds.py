# DRAM traffic per call: provable lower bounds per kernel, a no-L2 model per version, and the measured
# traffic (see TRAFFIC.md). Reads case_study.db and the profile exports; writes only its own outputs.
# Measured = the whole-call range profile with warm caches (dram_*_bytes_call); the launch check uses each version's
# kernel-by-kernel profile export (raw/profile/<job>/).

import collections
import csv
import json
import math
import pathlib
import sqlite3
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
CS = ROOT / "case_study_data"
DB = CS / "case_study.db"

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from version_names import display_name  # noqa: E402

GB = 1e9


# Bytes read and written by a sequence of launches (and memcpys), and the launches per kind.
class Tally:

    def __init__(self) -> None:
        self.r = 0.0
        self.w = 0.0
        self.launches: collections.Counter = collections.Counter()

    def add(self, kind: str, r: float = 0.0, w: float = 0.0, times: int = 1) -> None:
        self.r += r * times
        self.w += w * times
        self.launches[kind] += times

    # Device-to-device memcpy: not a kernel, so not in the profile or the launch check.
    def copy(self, nbytes: float, times: int = 1) -> None:
        self.r += nbytes * times
        self.w += nbytes * times


# ============================================================================================================ miniFE
# XL: n = 7,189,057 rows, nnz = 192,100,033 (case_study.db work table), int64 row offsets and columns, fp64 values
# and vectors. Iterations from the profile: 2 solves (nsteps), 101 iterations in total, 99 of them with k >= 2
# (update_p launches); v9 makes 10 true-residual SpMVs (2 initial + 8 reliable updates).
MF_N, MF_NNZ = 7_189_057, 192_100_033
MF_I, MF_K2, MF_S = 101, 99, 2
MF_V = MF_N * 8  # one fp64 vector
MF_RO = (MF_N + 1) * 8  # row offsets (int64)
MF_U = (MF_NNZ + MF_N) // 2  # v10 on: entries of the upper triangle incl. the diagonal (symmetric pattern)
HALF = ("v10", "v11", "v12")  # versions that store only the upper half
DOT_BLOCK = 1024


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


# Partial-sum reduction (v6 on): sum_partial when there are more than 1024 partials, then sum_kernel.
def _total(t: Tally, m: int) -> None:
    if m > DOT_BLOCK:
        mm = _cdiv(m, DOT_BLOCK)
        t.add("sum_partial_kernel", r=m * 8, w=mm * 8)
        m = mm
    t.add("sum_kernel", r=m * 8, w=8)


def minife(label: str) -> Tally:
    t = Tally()
    v, ro = MF_V, MF_RO
    cols = MF_NNZ * (8 if label in ("v0", "v1b", "v2b") else 4)  # v4 on: int32 columns, cast once per call
    vals = MF_NNZ * (4 if label == "v9" else 8)
    if cols == MF_NNZ * 4:
        t.add("unrolled_elementwise", r=MF_NNZ * 8, w=MF_NNZ * 4)  # cols.to(int32)
    if label == "v9":
        t.add("unrolled_elementwise", r=MF_NNZ * 8, w=MF_NNZ * 4)  # values.to(fp32)
    m1024 = _cdiv(MF_N, DOT_BLOCK)

    def dot(r_bytes: float) -> None:
        if label in ("v0", "v1b"):
            t.add("dot_kernel", r=r_bytes, w=8)  # one program
        else:
            t.add("dot_partial_kernel", r=r_bytes, w=m1024 * 8)
            if label in ("v2b", "v4", "v7b", "v7", "v6", "v8"):
                t.add("sum_kernel", r=m1024 * 8, w=8)
            else:
                _total(t, m1024)

    for _ in range(MF_S):  # setup of each solve
        t.copy(v)  # p = x.clone()
        if label in ("v9",) + HALF:  # true residual: r = b - A x with fp64 values, and r.r
            rows = 64 if label == "v9" else 32
            mp = _cdiv(MF_N, rows)
            t.add("residual_spmv_kernel", r=ro + cols + MF_NNZ * 8 + 2 * v, w=v + mp * 8)
            _total(t, mp)
        else:
            t.add("spmv_kernel", r=ro + cols + MF_NNZ * 8 + v, w=v)  # ap = A x
            t.add("residual_kernel", r=2 * v, w=v)  # r = b - ap
            dot(v)  # r.r
        t.copy(v)  # p.copy_(r) at k = 1
        if label in HALF:
            t.add("vectorized_elementwise", w=v)  # ap.zero_() (the half-storage SpMV accumulates into ap)
        t.copy(v)  # b.copy_(x) after the solve
    if label == "v9":  # 8 reliable updates: true residuals inside the iterations
        mp = _cdiv(MF_N, 64)
        for _ in range(8):
            t.add("residual_spmv_kernel", r=ro + cols + MF_NNZ * 8 + 2 * v, w=v + mp * 8)
            _total(t, mp)
    if label in HALF:  # build the upper half once per call
        t.add("upper_split_kernel", r=ro + cols, w=2 * v)  # diagonal position and upper length per row
        t.add("vectorized_elementwise", w=ro)  # uoff = zeros(n + 1)
        t.add("DeviceScan", r=v, w=v)  # cumsum(ulen) -> uoff[1:]
        t.add("upper_copy_kernel", r=3 * v + MF_U * 4 + MF_U * 8, w=MF_U * 4 + MF_U * 8)
    fused = label in ("v6", "v8", "v9") + HALF
    for _ in range(MF_I):  # CG iterations
        if label == "v10":
            t.add("sym_spmv_kernel", r=ro + MF_U * 12 + v + v, w=v)  # p in, ap read-modify-write (atomics)
            dot(2 * v)  # p.ap
        elif label in HALF:  # v11 on: p.ap partials from the SpMV itself (2 p.Up - p.Dp), 64 rows per program
            mp = _cdiv(MF_N, 64)
            t.add("sym_spmv_dot_kernel", r=ro + MF_U * 12 + v + v, w=v + mp * 8)
            _total(t, mp)
        elif fused:
            rows = 64 if label == "v9" else 32
            mp = _cdiv(MF_N, rows)
            t.add("spmv_dot_kernel", r=ro + cols + vals + v, w=v + mp * 8)  # ap = A p and partials of p.ap
            _total(t, mp)
        else:
            t.add("spmv_kernel", r=ro + cols + vals + v, w=v)
            dot(2 * v)  # p.ap
        if label == "v12":
            t.add("update_r_kernel", r=2 * v, w=v + m1024 * 8)  # r -= a ap, partials of r.r (x update deferred)
            _total(t, m1024)
        elif fused:
            t.add("update_xr_kernel", r=4 * v, w=2 * v + m1024 * 8)  # x += a p, r -= a ap, partials of r.r
            _total(t, m1024)
        else:
            t.add("update_x_kernel", r=2 * v, w=v)
            t.add("update_r_kernel", r=2 * v, w=v)
    for _ in range(MF_K2):  # iterations k >= 2 start with the new direction
        if not fused:
            dot(v)  # r.r
        if label == "v12":  # x += a_old p, p = r + b p, ap = 0
            t.add("update_xp_kernel", r=3 * v, w=3 * v)
        else:
            t.add("update_p_kernel", r=2 * v, w=v + (v if label in HALF else 0))  # half storage also zeroes ap
    if label == "v12":
        t.add("update_x_kernel", r=2 * v, w=v, times=MF_S)  # the last pending x step of each solve
    return t


# ============================================================================================================ SpTRSV
# XL: Oberwolfach/boneS10 lower triangle, n = 914,898 rows, nnz = 28,191,660; int64 row pointer, columns, perm and
# level pointer (n + 1 entries), fp64 values, b, x. v0 / v1 launch once per non-empty level (2,367): each launch
# reads its rows, their row-pointer entries and the x entries they depend on (sptrsv_level_stats.json, exact
# per-level counts from sptrsv_level_stats.py). All other versions are one solve launch over all rows.
ST = json.loads((pathlib.Path(__file__).with_name("sptrsv_level_stats.json")).read_text())
ST_N, ST_NNZ = ST["n"], ST["nnz_total"]


def sptrsv(label: str) -> Tally:
    t = Tally()
    n, nnz = ST_N, ST_NNZ
    lp = (n + 1) * 8
    if label in ("v0", "v1"):
        if label == "v1":  # empty levels removed on the GPU: compare, nonzero, gather, stack (all over level_ptr)
            t.add("level filter", r=2 * lp, w=n)  # ends > starts -> bool
            t.add("level filter", r=n, w=ST["levels"] * 8)  # nonzero
            t.add("level filter", r=2 * ST["levels"] * 8 + ST["levels"] * 8, w=2 * ST["levels"] * 8)  # gathers
            t.add("level filter", r=2 * ST["levels"] * 8, w=2 * ST["levels"] * 8)  # stack
        # one launch per level, summed: perm slice, row pointers, the rows' entries, b of the rows, x dependencies
        t.add("sptrsv_level_row_kernel", r=n * 8 + ST["indptr_entries"] * 8 + nnz * 16 + n * 8 + ST["x_deps"] * 8,
              w=n * 8, times=1)
        t.launches["sptrsv_level_row_kernel"] += ST["levels"] - 1
        return t
    solve = lp + nnz * 16 + n * 8 + n * 8  # row pointer, columns + values, b, perm
    if label in ("v2", "v3"):
        t.add("zeros", w=n * 4)  # ready flags (and v3's ticket in the same buffer)
        if label == "v2":
            t.add("zeros", w=4)  # ticket
        t.add("solve", r=solve, w=n * 8 + n * 4)  # x and the ready flags
    elif label in ("v4a", "v5"):
        t.add("fill", w=n * 8)  # x = NaN marker
        t.add("zeros", w=4)  # ticket
        t.add("solve", r=solve, w=n * 8)
    elif label == "v6":
        t.add("zeros", w=8)  # barrier
        t.add("solve", r=solve + lp, w=n * 8)  # also walks the level pointer
    elif label == "v7":
        L = n  # level_ptr has n + 1 entries (padded with empty levels)
        T = ST["tiles_4"]
        t.add("tile table", r=2 * lp, w=L * 8)  # sizes = lp[1:] - lp[:-1]
        t.add("tile table", r=L * 8, w=L * 8)  # + (rows_per_tile - 1)
        t.add("tile table", r=L * 8, w=L * 8)  # // rows_per_tile
        t.add("tile table", r=L * 8, w=L * 8)  # cumsum
        t.add("tile table", w=T * 8)  # arange(n_tiles)
        t.add("tile table", r=L * 8 + T * 8, w=T * 8)  # searchsorted
        t.add("tile table", r=3 * T * 8, w=3 * T * 8)  # lp[lvl], cum[lvl], tiles[lvl] (take)
        t.add("tile table", r=6 * T * 8, w=4 * T * 8)  # start = ...: subtract, subtract, multiply, add
        t.add("tile table", r=T * 8, w=T * 8)  # lp[lvl + 1] (add + take)
        t.add("tile table", r=2 * T * 8, w=T * 8)  # end = minimum(...)
        t.add("fill", w=n * 8)  # x = NaN marker
        t.add("zeros", w=4)
        t.add("solve", r=solve + 2 * T * 8, w=n * 8)  # + tile start / end
    return t


# ============================================================================================================ SeisSol
# XL: batch = 442,500 cells, nb = 84 modes (order 7), nq = 9 quantities, fp32. Q and I are (batch, nb, nq):
# 1,338,120,000 B each; kDivM (3, nb, nb), star (3, nq, nq). Q += flux(stiffness(I)): Q is read and written.
SS_B, SS_NB, SS_NQ, SS_F = 442_500, 84, 9, 4
SS_Q = SS_B * SS_NB * SS_NQ * SS_F
SS_KD = 3 * SS_NB * SS_NB * SS_F
SS_ST = 3 * SS_NQ * SS_NQ * SS_F
SS_CHUNK = 2560
SS_PATTERN = ROOT / "hpcagent_bench/benchmarks/scientific_computing/dense_linear_algebra/seissol_tensor_contraction" \
    / "kdivm_order7_pattern.npz"  # the benchmark's kDivM sparsity (real SeisSol order-7 pattern)


def seissol(label: str) -> Tally:
    t = Tally()
    cell = SS_NB * SS_NQ * SS_F  # bytes of one cell of Q or I
    groups = _cdiv(3 * SS_NB, 4)
    small = {  # per-launch reads of the packed coefficient tables (pack kernels write them once)
        "original": 0,
        "sparsestiffness": SS_KD + 3 * SS_NB * 4,  # indices (3, nb, nb) + counts (3, nb)
    }.get(label, 4 * groups * 4 + 4 * groups * SS_NB * 4 + groups * 7 * 4)  # order, indices, counts
    flux_tables = SS_ST if label in ("original", "sparsestiffness", "blocked", "fourrows") else (
        3 * SS_NQ * SS_NQ * 8 + 3 * SS_NQ * 4 + 12)  # columns + weights, lengths, max_counts
    if label == "fused":
        t.add("_pack_flux", r=SS_ST, w=flux_tables)
        t.add("_pack", r=SS_KD + 4 * groups * 4, w=4 * groups * SS_NB * 4 + groups * 7 * 4)
        t.add("_volume", r=2 * SS_Q + SS_KD + small + flux_tables, w=SS_Q)  # I, Q in; Q out; tmp in registers
        return t
    if label != "original":
        if label not in ("sparsestiffness", "blocked", "fourrows"):
            t.add("_pack_flux", r=SS_ST, w=flux_tables)
        if label == "blockgemm":
            t.add("_classify", r=SS_KD, w=3 * _cdiv(SS_NB, 32) * _cdiv(SS_NB, 16) * 4)
        if label not in ("densegemm", "blockgemm"):
            t.add("_pack", r=SS_KD, w=small)
    chunks = [SS_B] if label in ("original", "sparsestiffness") else [
        min(SS_CHUNK, SS_B - s) for s in range(0, SS_B, SS_CHUNK)]
    for cells in chunks:
        tmp = 3 * cells * cell  # the three directions' stiffness results
        tables = SS_KD + (small if label not in ("densegemm", "blockgemm") else 0)
        if label == "blockgemm":
            tables += 3 * _cdiv(SS_NB, 32) * _cdiv(SS_NB, 16) * 4
        t.add("_stiffness", r=cells * cell + tables, w=tmp)
        t.add("_flux", r=cells * cell + tmp + flux_tables, w=cells * cell)
    return t


# ============================================================================================================ CLOUDSC
# XL: nblocks = 4,975, klev = 90, KLON = 64, fp64 (cloudsc_monolith.yaml). Inputs are read once, outputs written once
# (the kernel reads tendency_loc_* and plude only after writing them). Every version also uses a scratch buffer ws of
# NROWS = 37 rows x (klev + 1) levels x its columns, written and read once per launch: chunked covers all columns in
# chunks of 311 blocks (16 launches), the persistent versions one slice per resident program (nprog x 32 columns,
# nprog from the profile's grid size).
CL_NB, CL_KLEV, CL_KLON, CL_NROWS = 4975, 90, 64, 37


def cloudsc(label: str, nprog: int) -> Tally:
    t = Tally()
    f = CL_NB * CL_KLEV * CL_KLON * 8  # (nblocks, klev, KLON) fp64
    f1 = CL_NB * (CL_KLEV + 1) * CL_KLON * 8  # klev + 1 levels
    f2 = CL_NB * CL_KLON * 8  # (nblocks, KLON) fp64
    i2 = CL_NB * CL_KLON * 4  # (nblocks, KLON) int32
    inputs = 30 * f + f1 + f2 + 2 * i2  # pt, pq, 3 + 5 tendency_tmp, pvfl..pap, paph, plsm, ldcum, ktype, plu,
    # psnde, pmfu, pmfd, pa, 5 pclv, psupsat, picrit_aer, pre_ice, pnice
    outputs = 11 * f + 14 * f1 + f2  # 3 + 5 tendency_loc, plude, pcovptot, prainfrac_toprfz, 14 fluxes, pextra
    t.add("fill", w=8)  # step = full(1)
    if label == "chunked":
        per_block = CL_NROWS * (CL_KLEV + 1) * CL_KLON * 8
        chunk = max(1, min(CL_NB, (1 << 29) // per_block))
        for b0 in range(0, CL_NB, chunk):
            nb = min(chunk, CL_NB - b0)
            share = nb / CL_NB
            t.add("cloudsc_monolith_kernel", r=inputs * share + nb * per_block, w=outputs * share + nb * per_block)
    else:
        ws = CL_NROWS * (CL_KLEV + 1) * nprog * 32 * 8
        t.add("cloudsc_monolith_kernel", r=inputs + ws, w=outputs + ws)
    return t


# ============================================================================================================ lavaMD
# XL: 110,000 boxes x 74 particles = 8,140,000 particles, fp64. rv (n, 4), qv (n,), fv (n, 4) (fv += forces, so
# read and written), box tables int32: box_offsets, neighbor_counts (boxes), neighbor_list (boxes, 19).
# The precomputations of A / AIT / AIT+B are PyTorch operations: counted op by op from the code as one read of every
# operand and one write of the result (PyTorch may fuse some into fewer launches; the launch check is skipped).
LV_BOX, LV_P, LV_MAXN = 110_000, 74, 19
LV_N = LV_BOX * LV_P
LV_S = LV_N * 8  # one fp64 (or int64) value per particle
LV_TABLES = LV_BOX * 4 * 2 + LV_BOX * LV_MAXN * 4  # box_offsets, neighbor_counts, neighbor_list
LV_TAB = 3 * (1 << 8) * 8  # coefficient tables (3 x 2^TB doubles, TB = 8)


def _ops(t: Tally, *ops: tuple[float, float]) -> None:
    for r, w in ops:
        t.add("torch op", r=r, w=w)


def lavamd(label: str) -> Tally:
    t = Tally()
    s, s3 = LV_S, 3 * LV_S
    rv, fv = 4 * s, 4 * s
    if label in ("v0", "v4", "rodinia-cuda", "hecbench-cuda"):
        t.add("force kernel", r=LV_TABLES + rv + s + fv, w=fv)
        return t
    bq = [(s, s), (s, s), (s, s), (s, s), (2 * s, s)]  # abs, log2, clamp_min, N *, addcmul with rv[:, 0]
    if label == "v9":
        _ops(t, *bq, (s, s))  # + sq = qv bits & sign
        t.add("force kernel", r=LV_TABLES + LV_TAB + rv + 2 * s + fv, w=fv)
        return t
    scales = [(s, 0), (s, 0), (s, 0), (s3, s3), (s3, 0), (s3, s3), (s3, 0)]  # min, max, bq.max, |r|, max, |r|, amax
    rq = [(s3, s3), (s3, s3), (s3, s3)]  # x 2^sr, round, to int64
    if label == "A":
        _ops(t, *bq, *scales, (s, s), *rq)  # + sq
        t.add("force kernel", r=LV_TABLES + LV_TAB + rv + 2 * s + s3 + fv, w=fv)  # rv, bq, sq, rq
        return t
    rp = [(s3, 0), (s3, s3)]  # r.amin(0), r - m (contiguous)
    cq = [(s3, s3), (s3, s3), (s3, s3)]
    msum = [(s3, s3), (s3, s)]  # rp * m, sum(1)
    ai = [(2 * s, s), (s, s), (s, s), (s, s)]  # rv[:, 0] - msum, x const, round, to int64
    if label == "AIT":
        stats = [(s3, 0), (s, s), (s, 0), (s, s), (s, s), (s, s), (s, s), (s, 0)]  # rp.max, |v|.max, log2|q| chain
        bj = [(2 * s, s), (s, s), (s, s), (s, s), (s, s), (s, s), (s, s), (2 * s, s), (s, s), (s, s), (s, s), (s, s)]
        _ops(t, *bq, *scales, *rp, *stats, *rq, *cq, *msum, *ai, *bj, (s, s))  # + sq
        t.add("force kernel", r=LV_TABLES + LV_TAB + 2 * s + 2 * s3 + 2 * s + fv, w=fv)  # ai cq bj sq rq
        return t
    # AIT+B and R6: integer operands ai, cq, bj, rq, qi, qri; each mutual box pair once, the other box's share
    # through an int64 accumulator jbuf (n, 4) and a second kernel that adds it to fv
    operands = 3 * s + 3 * s3  # ai, bj, qi + cq, rq, qri
    nown = LV_BOX * 4
    if label == "R6":
        t.add("stats_kernel", r=rv + s, w=_cdiv(LV_N, 1024) * 12 * 8)
        t.add("prep_kernel", r=rv + s, w=operands)
        t.add("split_kernel", r=LV_BOX * 4 + LV_BOX * LV_MAXN * 4, w=LV_BOX * LV_MAXN * 4 + 3 * nown)
    else:
        e, e3 = LV_BOX * LV_MAXN, LV_BOX * LV_MAXN * LV_MAXN  # neighbour slots, slot x slot pairs
        qr = [(s + s3, s3)]
        stats = [(s, 0), (s, 0), (s, s), (s, 0), (s3, s3), (s3, 0), (s3, s3), (s3, 0)]
        ops_u = [(s3, 0), (s3, s3), (s3, 0), (s, s), (s, 0)] + rq + cq + msum + ai + [
            (2 * s, s), (s, s), (s, s), (s, s), (s, s), (s, s), (s, s)]  # bj without the charge term
        qi = [(s, s), (s, s), (s, s)]
        qri = [(s3, s3), (s3, s3), (s3, s3)]
        split = [  # split_neighbors on the box graph (bool = 1 B, int32 = 4 B, int64 = 8 B per slot)
            (LV_BOX * 4, e), (e + e * 4, e * 4), (e * 4, e * 8), (0, LV_BOX * 4),  # valid, where, long, arange
            (e * 8 + e3 * 4, e3 * 4), (e * 8 + e * 4, e * 4), (e * 4, e3),  # back, counts[b], bvalid
            (e3 * 4 + LV_BOX * 4, e3), (2 * e3, e3), (e3, e), (2 * e, e),  # back == a, &, any, valid &
            (e * 8 + LV_BOX * 4, e), (2 * e, e), (e, e), (2 * e, e), (e, e * 8), (e + e * 8, e * 8),  # role
            (e * 8, e), (e, e + e * 8), (e * 8 + e * 4, e * 4),  # to int8, sort, gather
            (e, e), (e, LV_BOX * 8), (LV_BOX * 8, nown), (e, e), (e, LV_BOX * 8), (LV_BOX * 8, nown),  # sums
            (e * 8 + LV_BOX * 4, e), (2 * e, e), (e, LV_BOX * 8), (LV_BOX * 8, nown),
        ]
        _ops(t, *qr, *stats, *ops_u, *qi, *qri, *split)
    t.add("zeros", w=4 * s)  # jbuf
    force_r = LV_TAB + LV_BOX * 4 + LV_BOX * LV_MAXN * 4 + 2 * LV_BOX * 4 + operands + rv + fv + 4 * s
    t.add("force kernel", r=force_r, w=fv + 4 * s)  # jbuf by atomics: read and written
    if label == "R6":
        t.add("jside_box_kernel", r=4 * s + LV_BOX * 4 + nown + rv + fv, w=fv)
    else:  # jcount: zeros, idx = box_offsets + arange(P), values nown * P repeated, index_put
        _ops(t, (0, s), (LV_BOX * 4, LV_BOX * 8), (LV_BOX * 8, s), (nown, LV_BOX * 8), (LV_BOX * 8, LV_BOX * 8),
             (LV_BOX * 8, s), (2 * s, s))
        t.add("lavamd_itb4_jside", r=4 * s + s + rv + fv, w=fv)
    return t


# ============================================================================================================ vloc
# XL: 132^3 grid (nnr = 2,299,968 cells, complex64 = 18,399,744 B per band), m = 225 bands, n = 481,178 plane waves
# of the current k-point (lda = 484,786, the tail never read), ngm = 1,149,651 (nl), fp32 / complex64 -- from the
# benchmark's own initialize(ngrid=132). cuFFT runs a 3-D transform as 3 kernels (passes), each reading and writing
# the grid; v2's pruned 1-D transforms are 1 pass each. Bands per chunk: v1 / v2 / v3 29 (8 chunks), the others 1.
VL_M, VL_N, VL_NNR = 225, 481_178, 2_299_968
VL_G = VL_NNR * 8  # one band's grid, complex64
VL_P = VL_N * 8  # one band's used plane waves (psi or hpsi row), complex64
VL_V = VL_NNR * 4  # v, fp32
VL_I4 = VL_N * 4  # an int32 index per plane wave (igk row, gathered nl, cell)
VL_INV = VL_NNR * 4  # inverse map, int32 per grid cell
VL_BOX = 97  # v2: occupied box per axis (|Miller index| <= 48), computed from the input
FFT_PASSES = 3


def vloc(label: str) -> Tally:
    t = Tally()
    G, P, V, I4 = VL_G, VL_P, VL_V, VL_I4
    if label not in ("v0", "v7", "xfill"):  # cell = nl[igk[:n].long()]: long cast, then a gather of nl
        t.add("index setup", r=I4, w=VL_N * 8)
        t.add("index setup", r=VL_N * 8 + I4, w=I4)
    if label in ("xfill", "v8", "v9"):  # inverse map grid cell -> plane wave
        t.add("fill", w=VL_INV)
        t.add("inverse_kernel", r=2 * I4 if label == "xfill" else I4, w=I4)
    idx_read = 2 * I4 if label in ("v0", "v7", "xfill") else I4  # igk row + gathered nl, or the cell table
    if label == "v0":
        t.add("zeros", w=G)  # psic
    chunks = [29] * 7 + [22] if label in ("v1", "v2", "v3") else [1] * VL_M
    if label == "v2":
        t.add("zeros", w=12)
        t.add("box_kernel", r=I4, w=12)
        s0, s1, s2 = VL_BOX**3 * 8, VL_BOX**2 * 132 * 8, VL_BOX * 132**2 * 8
    for nb in chunks:
        g, p = nb * G, nb * P
        if label == "v2":
            seq = [  # fills of the padded buffers, copies into them, 1-D passes, scalings (profile order)
                ("fill", 0, s0), ("scatter", p + I4, p), ("fill", 0, s1), ("copy", s0, s0), ("fft", s1, s1),
                ("fill", 0, s2), ("copy", s1, s1), ("copy", s2, s2), ("fft", s2, s2), ("fill", 0, G),
                ("copy", s2, s2), ("copy", G, G), ("fft", G, G), ("copy", G, G), ("multiply", G, G),
                ("copy", G, G), ("fft", G, G), ("scale", G, G), ("copy", s2, s2), ("fft", s2, s2),
                ("scale", s2, s2), ("copy", s1, s1), ("fft", s1, s1), ("scale", s1, s1), ("accumulate", 0, 0),
            ]
            for kind, r, w in seq:
                if kind == "scatter":
                    t.add(kind, r=r, w=w)
                elif kind == "multiply":
                    t.add("multiply_kernel", r=nb * r + V, w=nb * w)
                elif kind == "accumulate":
                    t.add(kind, r=p + I4 + p, w=p)
                else:
                    t.add(kind, r=nb * r, w=nb * w)
            continue
        if label in ("xfill", "v8"):
            t.add("fill_kernel", r=VL_INV + p, w=g)  # whole grid written, psi gathered
        elif label != "v9":
            t.add("zeros", w=g)
            t.add("scatter_kernel", r=p + idx_read, w=p)
        if label == "v9":  # fill in the first inverse pass (load callback), accumulate in the last forward one
            t.add("params_kernel", w=64)
            t.add("fft", r=VL_INV + p, w=g)
            t.add("fft", r=g, w=g, times=FFT_PASSES - 1)
            t.add("multiply_kernel", r=g + V, w=g)
            t.add("fft", r=g, w=g, times=FFT_PASSES - 1)
            t.add("fft", r=g + VL_INV + p, w=p)  # store callback: hpsi += value, the grid is not written back
            continue
        t.add("fft", r=g, w=g, times=FFT_PASSES)  # inverse
        if label == "v0":
            t.add("scale", r=g, w=g)  # ifftn's 1/N
            t.add("scale", r=g, w=g)  # * nnr
            t.copy(g)  # psic.copy_(...)
        if label == "v1":
            t.add("scale", r=g, w=g)  # ifftn(out=y)
        t.add("multiply_kernel", r=g + V, w=g)
        t.add("fft", r=g, w=g, times=FFT_PASSES)  # forward
        if label == "v0":
            t.add("scale", r=g, w=g)  # / nnr
            t.copy(g)
        if label == "v1":
            t.add("scale", r=g, w=g)  # fftn(norm="forward") into out=x
        t.add("accumulate_kernel", r=p + (idx_read if label != "v8" else I4) + p, w=p)  # grid gathered, hpsi
    return t


# ============================================================================================================ main
# ============================================================================================ provable lower bounds
# Per kernel, the same for every version: the least DRAM traffic of one call that ANY implementation must make.
# Real traffic >= bound and real traffic <= 448 GB/s x time, so a roofline point with x = flops / bound can never
# lie above the DRAM roof.
L2 = 33_554_432  # RTX 5060 Ti L2 (device attribute l2_cache_size in the profile export)


# Inputs read once, outputs written once, minus one L2 at each end of the call.
def _compulsory(reads: float, writes: float) -> float:
    return max(0.0, reads - L2) + max(0.0, writes - L2)


# (bytes the kernel must read, bytes it must write) at XL: only what the result depends on.
def _io(kernel: str) -> tuple[float, float]:
    if kernel == "lavamd":  # rv, qv, the box tables; fv is accumulated into (fv += forces): read and written
        return 4 * LV_S + LV_S + LV_TABLES + 4 * LV_S, 4 * LV_S
    if kernel == "qe_vloc_psi_k_acc":  # the n used plane waves of psi and hpsi (hpsi += ...), v, igk row, nl used
        return VL_M * VL_P * 2 + VL_V + 2 * VL_I4, VL_M * VL_P
    if kernel == "minife":  # row offsets, int64 columns, fp64 values, the initial x and b; x and b (= x) written
        return MF_RO + MF_NNZ * 16 + 2 * MF_V, 2 * MF_V
    if kernel == "sptrsv_level":  # row pointer, int64 columns, fp64 values, b; x. The level schedule is an aid.
        return (ST_N + 1) * 8 + ST_NNZ * 16 + ST_N * 8, ST_N * 8
    if kernel == "seissol_tensor_contraction":
        # Q += sum_d kDivM[d] I star[d]: mode l of I matters only if some kDivM[d, :, l] != 0, and row k of Q changes
        # only if some kDivM[d, k, :] != 0 (the real order-7 pattern: 56 of 84 modes of I, 83 of 84 rows of Q).
        # star's pattern uses every quantity in both roles, so it removes nothing.
        import numpy as np

        mask = np.load(SS_PATTERN)["kdivm_mask"].astype(bool)
        i_modes, q_rows = int(mask.any(axis=(0, 1)).sum()), int(mask.any(axis=(0, 2)).sum())
        row = SS_B * SS_NQ * SS_F  # one mode of all cells
        return i_modes * row + q_rows * row + SS_KD + SS_ST, q_rows * row
    if kernel == "cloudsc_monolith":
        f, f1 = CL_NB * CL_KLEV * CL_KLON * 8, CL_NB * (CL_KLEV + 1) * CL_KLON * 8
        f2, i2 = CL_NB * CL_KLON * 8, CL_NB * CL_KLON * 4
        return 30 * f + f1 + f2 + 2 * i2, 11 * f + 14 * f1 + f2
    raise KeyError(kernel)


def unconditional(kernel: str) -> float:
    return _compulsory(*_io(kernel))


#: The condition of each kernel's conditional bound (TRAFFIC.md); "" = the conditional bound equals the
#: unconditional one, because the data a version re-reads fits in the L2 or can be ordered so that it does.
CONDITIONS = {
    "minife": "the matrix is stored explicitly (not regenerated from the stencil) and every SpMV reads it; the "
              "fp64 form our versions store: upper triangle incl. diagonal (v10), int32 index (v4 on) + fp64 value "
              "per entry, int64 row offsets; 103 SpMVs (2 initial residuals + 101 iterations)",
}


def conditional(kernel: str) -> float:
    if kernel != "minife":
        return unconditional(kernel)
    stored = MF_U * (4 + 8) + MF_RO  # upper half (v10) with int32 indices (v4) and fp64 values
    spmvs = MF_S + MF_I
    return unconditional(kernel) + spmvs * max(0.0, stored - L2)


MODELS = {"minife": minife, "sptrsv_level": sptrsv, "seissol_tensor_contraction": seissol,
          "lavamd": lavamd, "qe_vloc_psi_k_acc": vloc}
#: profile kernel-name fragments counted per launch kind (the check compares the model's launch counts with these)
CHECK = {
    "minife": None,  # model kinds are the kernel names
    "sptrsv_level": {"sptrsv_level_row_kernel": "sptrsv_level_row_kernel"},
    "seissol_tensor_contraction": {"_stiffness": "stiffness", "_flux": "=_flux"},  # "=": the exact name
    "qe_vloc_psi_k_acc": {"fft": ("regular_fft", "entrypoint_"), "multiply_kernel": "multiply_kernel"},
    "cloudsc_monolith": {"cloudsc_monolith_kernel": "cloudsc_monolith_kernel"},
}


def profile_launches(kernel: str, label: str, job: int) -> collections.Counter:
    path = CS / "raw" / "profile" / str(job) / kernel / f"{label}.csv"
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    k = rows[0].index("Kernel Name")
    g = rows[0].index("Grid Size")
    counts = collections.Counter(r[k] for r in rows[2:])
    counts["__grid__"] = rows[2][g] if len(rows) > 2 else ""
    return counts


# '' if the model's launch counts match the profile, else what differs.
def check(kernel: str, label: str, t: Tally, prof: collections.Counter) -> str:
    if kernel == "minife":
        pairs = {k: k for k in t.launches if k.endswith("_kernel")}
    else:
        pairs = CHECK.get(kernel) or {}
    bad = []
    for kind, frag in pairs.items():
        frags = frag if isinstance(frag, tuple) else (frag,)
        got = sum(c for name, c in prof.items() if name != "__grid__" and any(
            name == f[1:] if f.startswith("=") else f in name for f in frags))
        if kind == "_stiffness":
            got = sum(c for name, c in prof.items() if "stiffness" in name)
        if got != t.launches.get(kind, 0):
            bad.append(f"{kind}: model {t.launches.get(kind, 0)}, profile {got}")
    return "; ".join(bad)


def main() -> None:
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    out = CS / "figures"
    out.mkdir(exist_ok=True)
    rows = []
    jobs = set()
    for kernel, label, kind, job, pid in con.execute(
            "SELECT kernel, label, kind, job_id, profile_id FROM version JOIN profile USING (version_id) ORDER BY ord"
    ).fetchall():
        jobs.add(job)
        prof = profile_launches(kernel, label, job)
        if kernel == "cloudsc_monolith":
            nprog = int(prof["__grid__"].strip("()").split(",")[0]) if label != "chunked" else 0
            t = cloudsc(label, nprog)
        else:
            t = MODELS[kernel](label)
        m = dict(con.execute(
            "SELECT metric, value FROM profile_metric WHERE profile_id = ? AND gpu_kernel = '*'", (pid,)).fetchall())
        mr, mw = m["dram_read_bytes_call"], m["dram_write_bytes_call"]
        cr, cw = m["dram_read_bytes"], m["dram_write_bytes"]
        rows.append({
            "kernel": kernel, "version": label, "name": display_name(kernel, label), "kind": kind,
            "unconditional_GB": round(unconditional(kernel) / GB, 4),
            "conditional_GB": round(conditional(kernel) / GB, 4),
            "bound_read_GB": round(t.r / GB, 4), "bound_write_GB": round(t.w / GB, 4),
            "bound_GB": round((t.r + t.w) / GB, 4),
            "measured_read_GB": round(mr / GB, 4), "measured_write_GB": round(mw / GB, 4),
            "measured_GB": round((mr + mw) / GB, 4),
            "read_ratio": round(mr / t.r, 3), "write_ratio": round(mw / t.w, 3),
            "total_ratio": round((mr + mw) / (t.r + t.w), 3),
            "measured_over_unconditional": round((mr + mw) / unconditional(kernel), 2),
            "measured_over_conditional": round((mr + mw) / conditional(kernel), 2),
            "cold_read_GB": round(cr / GB, 4), "cold_write_GB": round(cw / GB, 4),
            "profile_job": job,
            "launch_check": check(kernel, label, t, prof),
        })
    with open(out / "traffic_bounds.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = [
        "GB = 10^9 B per call. Lower bounds per kernel (section 2), no-L2 model per version (section 3), measured "
        "by Nsight Compute over the whole call with warm caches (section 4).",
        "",
        "| kernel | version | name | **unconditional LB** | **conditional LB** | no-L2 model | measured read "
        "| measured write | **measured** | measured / model | measured / uncond. LB | measured / cond. LB |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['kernel']} | {r['version']} | {r['name']} | **{r['unconditional_GB']:.3f}** "
            f"| **{r['conditional_GB']:.3f}** | {r['bound_GB']:.3f} | {r['measured_read_GB']:.3f} "
            f"| {r['measured_write_GB']:.3f} | **{r['measured_GB']:.3f}** | {r['total_ratio']:.2f} "
            f"| {r['measured_over_unconditional']:.1f} | {r['measured_over_conditional']:.2f} |")
    table = "\n".join(lines)
    doc = pathlib.Path(__file__).with_name("TRAFFIC.md")
    text = doc.read_text()
    head, rest = text.split(BEGIN, 1)
    _, tail = rest.split(END, 1)
    doc.write_text(f"{head}{BEGIN}\n{table}\n{END}{tail}")
    print(table)
    low = [f"{r['kernel']}/{r['version']}" for r in rows if r["measured_GB"] < r["unconditional_GB"]]
    print("measured below the unconditional bound:", ", ".join(low) or "none")
    low = [f"{r['kernel']}/{r['version']}" for r in rows if r["measured_GB"] < r["conditional_GB"]]
    print("measured below the conditional bound:", ", ".join(low) or "none")
    print("kernel-by-kernel profile jobs (launch check):", ", ".join(map(str, sorted(jobs))))
    bad = [f"{r['kernel']}/{r['version']}: {r['launch_check']}" for r in rows if r["launch_check"]]
    print("\nlaunch-count check:", "all match" if not bad else "\n  " + "\n  ".join(bad))
    print(f"wrote {out / 'traffic_bounds.csv'} and the table in {doc}")


BEGIN, END = "<!-- BEGIN TABLE (written by traffic_bounds.py) -->", "<!-- END TABLE -->"


if __name__ == "__main__":
    main()
