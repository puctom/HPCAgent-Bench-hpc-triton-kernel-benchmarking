#!/usr/bin/env bash
# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Builds the third-party sptrsv references used by reference_sota_sptrsv.py, for the RTX 5060 Ti (sm_120). The
# third-party sources are cloned into $THIRD_PARTY, never into this repo (pinned versions: PROVENANCE.md):
#   CapelliniSpTRSV  https://github.com/JiyaSu/CapelliniSpTRSV   commit adc6cd5 (2021-03-19)
#   ginkgo           https://github.com/ginkgo-project/ginkgo    tag v1.10.0, CUDA only, arch 120,
#                    installed to $THIRD_PARTY/ginkgo-install
# Output: $THIRD_PARTY/lib/libcapellini_shim.so, libcapellini_shim_novolatile.so and libginkgo_shim.so.
#
#   THIRD_PARTY=<dir> bash profiling/tools/sota/build_sptrsv_sota.sh [capellini|ginkgo-lib|ginkgo|all]
#
# capellini: clone + patch + build the wrapper (seconds). ginkgo-lib: clone, configure, build and install Ginkgo
# itself (about 1 h on 4 cores; JOBS sets make -j, default 4; the login node is too slow for it, run it in a job).
# ginkgo: build the wrapper against the installed Ginkgo. all: all three, skipping ginkgo-lib if already installed.
set -euo pipefail

THIRD_PARTY=${THIRD_PARTY:?set THIRD_PARTY to a folder for the third-party sources and builds}
CUDA_HOME=${CUDA_HOME:-/cluster/data/cuda/x86_64/12.9}  # >= 12.8 is needed for sm_120
NVCC="$CUDA_HOME/bin/nvcc"
HERE=$(cd "$(dirname "$0")" && pwd)
OUT="$THIRD_PARTY/lib"
mkdir -p "$OUT"
what=${1:-all}

if [[ $what == capellini || $what == all ]]; then
    # Patched copy of the authors' best variant (CUDA/mix). Only two changes, both needed on current CUDA:
    #  1. __shfl_down (removed for sm_70+) -> __shfl_down_sync with the full warp mask (all 32 lanes reach it);
    #  2. the ready flags are spun on through a volatile pointer, so the compiler cannot keep a flag in a register
    #     (the original relies on -dlcm=cg alone, which only changes caching, not what the compiler may hoist).
    [[ -d $THIRD_PARTY/CapelliniSpTRSV ]] || git clone https://github.com/JiyaSu/CapelliniSpTRSV "$THIRD_PARTY/CapelliniSpTRSV"
    git -C "$THIRD_PARTY/CapelliniSpTRSV" checkout -q adc6cd5
    src="$THIRD_PARTY/CapelliniSpTRSV/CUDA/mix"
    dst="$THIRD_PARTY/capellini-patched"
    rm -rf "$dst" && cp -r "$src" "$dst"
    sed -i 's/__shfl_down(sum, offset)/__shfl_down_sync(0xffffffffu, sum, offset)/' "$dst/spts_syncfree_cuda_csr_wrt.h"
    grep -q "__shfl_down_sync" "$dst/spts_syncfree_cuda_csr_wrt.h"
    # Variant without patch 2 (the authors' original spin), to check what the volatile patch costs.
    "$NVCC" -O3 -w -m64 -Xptxas -dlcm=cg -gencode=arch=compute_120,code=sm_120 -Xcompiler -fPIC -shared \
        -I"$dst" "$HERE/capellini_shim.cu" -o "$OUT/libcapellini_shim_novolatile.so"
    echo "built $OUT/libcapellini_shim_novolatile.so"
    sed -i 's/^\(\s*\)int\*\(\s*\)d_get_value,/\1volatile int*\2d_get_value,/' "$dst/spts_syncfree_cuda_csr_wrt.h"
    grep -q "volatile int\*" "$dst/spts_syncfree_cuda_csr_wrt.h"
    # Flags as in the authors' Makefile (-O3, -Xptxas -dlcm=cg), fp64 (VALUE_TYPE defaults to double).
    "$NVCC" -O3 -w -m64 -Xptxas -dlcm=cg -gencode=arch=compute_120,code=sm_120 -Xcompiler -fPIC -shared \
        -I"$dst" "$HERE/capellini_shim.cu" -o "$OUT/libcapellini_shim.so"
    echo "built $OUT/libcapellini_shim.so"
fi

gko="$THIRD_PARTY/ginkgo-install"
if [[ $what == ginkgo-lib || ( $what == all && ! -d $gko ) ]]; then
    [[ -d $THIRD_PARTY/ginkgo ]] || git clone --branch v1.10.0 https://github.com/ginkgo-project/ginkgo "$THIRD_PARTY/ginkgo"
    cmake -S "$THIRD_PARTY/ginkgo" -B "$THIRD_PARTY/ginkgo/build" -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX="$gko" -DCMAKE_CUDA_COMPILER="$NVCC" -DGINKGO_BUILD_CUDA=ON -DGINKGO_BUILD_OMP=OFF \
        -DGINKGO_BUILD_HIP=OFF -DGINKGO_BUILD_SYCL=OFF -DGINKGO_BUILD_MPI=OFF -DGINKGO_BUILD_TESTS=OFF \
        -DGINKGO_BUILD_EXAMPLES=OFF -DGINKGO_BUILD_BENCHMARKS=OFF -DGINKGO_ENABLE_HALF=OFF -DGINKGO_ENABLE_BFLOAT16=OFF \
        -DGINKGO_CUDA_ARCHITECTURES=120 -DCMAKE_CUDA_ARCHITECTURES=120
    make -C "$THIRD_PARTY/ginkgo/build" -j"${JOBS:-4}"
    make -C "$THIRD_PARTY/ginkgo/build" install > /dev/null
    echo "installed $gko"
fi

if [[ $what == ginkgo || $what == all ]]; then
    g++ -O2 -std=c++17 -fPIC -shared "$HERE/ginkgo_shim.cpp" -o "$OUT/libginkgo_shim.so" \
        -I"$gko/include" -I"$CUDA_HOME/include" -L"$gko/lib" -Wl,-rpath,"$gko/lib" \
        -lginkgo -lginkgo_cuda -lginkgo_reference -lginkgo_device
    echo "built $OUT/libginkgo_shim.so"
fi
