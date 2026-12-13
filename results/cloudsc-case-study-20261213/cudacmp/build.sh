#!/bin/bash
# Build ECMWF's CUDA C CloudSC variants with nvcc, using ECMWF's own flags (src/cloudsc_cuda/CMakeLists.txt:
# -O3 -lineinfo -maxrregcount=128 --ptxas-options=-O3 -use_fast_math, separable compilation). FP64 (no -DSINGLE).
# --resource-usage prints each kernel's registers and spills into logs/build_<variant>.log.
set -u
D=$(cd "$(dirname "$0")" && pwd)
S=$D/src/cloudsc
ARCH=${ARCH:-sm_120}
FLAGS="-O3 -lineinfo -maxrregcount=128 --ptxas-options=-O3 -use_fast_math -arch=$ARCH -rdc=true --resource-usage"
FLAGS="$FLAGS -DHAVE_HDF5 -I$D/h5shim -I$S -Xcompiler -fopenmp -w"
COMMON="$S/load_state.cu $S/cloudsc_validate.cu $S/mycpu.cu $D/src/dwarf_cloudsc.cpp"
mkdir -p "$D/bin" "$D/logs"
build() {
    name=$1; shift
    echo "building $name"
    if nvcc $FLAGS "$@" $COMMON -o "$D/bin/dwarf-cloudsc-c-$name" -lgomp > "$D/logs/build_$name.log" 2>&1; then
        grep -A1 "Function properties for _Z9cloudsc_c\|Compiling entry function '_Z9cloudsc_c" "$D/logs/build_$name.log" | head -4
        grep "registers" "$D/logs/build_$name.log" | grep -v "0 registers" | head -2
    else
        echo "  FAILED, last lines of logs/build_$name.log:"; tail -8 "$D/logs/build_$name.log"
    fi
}
build cuda $S/cloudsc_c.cu $S/cloudsc_driver.cu
build cuda-hoist $S/cloudsc_c_hoist.cu $S/cloudsc_driver_hoist.cu
build cuda-k-caching $S/cloudsc_c_k_caching.cu $S/cloudsc_driver.cu
build cuda-opt $S/cloudsc_c_opt.cu $S/cloudsc_driver_opt.cu
ls -la "$D/bin"
