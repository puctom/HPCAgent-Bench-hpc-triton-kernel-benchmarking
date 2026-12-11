#!/bin/bash
# Nsight Compute + Nsight Systems data for the vloc variants (input of plots.py). One-shot job from the repo root:
#   SIZES="60:145" VARIANTS="v0_baseline v5_lean" srun --gpus 5060ti:1 -A dphpc -t 30 bash -l <this folder>/profile.sh
# Env: SIZES (ngrid:m list), VARIANTS (file stems), STEPS (subset of "counts full nsys"), FULL_LAUNCHES (kernels
#      profiled with the full section set per variant, default 40), FP32=1 (complex64 inputs), OUT (default
#      <repo>/results/vloc_prof; git-ignored).
#   counts: every kernel of one call, a few counters (time, DRAM/L2 bytes, instructions, flops, pipe use)
#   full:   the first FULL_LAUNCHES kernels of one call with --set full (stall reasons, memory chart, ...)
#   nsys:   a timeline of 3 calls (CUDA API + kernels + NVTX), exported to SQLite for the GPU busy / idle split
set -u
vdir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$vdir/../../../../../.." && pwd)
cd "$repo" || exit 1
. hpcagent_bench/cluster/env.sh
sizes=${SIZES:-60:145}
variants=${VARIANTS:-v0_baseline v5_lean}
steps=${STEPS:-counts full nsys}
nfull=${FULL_LAUNCHES:-40}
out=${OUT:-$repo/results/vloc_prof}
prec=fp64; fp=(); [ "${FP32:-0}" = 1 ] && { prec=fp32; fp=(--fp32); }
mkdir -p "$out"
NCU=$(command -v ncu || ls /opt/nvidia/nsight-compute/*/ncu /usr/local/cuda/bin/ncu 2>/dev/null | tail -1)
NSYS=$(command -v nsys || echo /usr/local/bin/nsys)
PY=$repo/.venv/bin/python
echo "node $(hostname) gpu $(nvidia-smi --query-gpu=name,driver_version,clocks.max.sm --format=csv,noheader)"
echo "ncu $($NCU --version | tail -1) | nsys $($NSYS --version)"
$PY -c "import torch, triton; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'triton', triton.__version__)"
M=gpu__time_duration.sum,dram__bytes_op_read.sum,dram__bytes_op_write.sum,lts__t_bytes.sum,lts__t_sector_hit_rate.pct
M=$M,smsp__inst_executed.sum,smsp__thread_inst_executed.sum,launch__grid_size,launch__block_size
M=$M,sm__sass_thread_inst_executed_op_dadd_pred_on.sum,sm__sass_thread_inst_executed_op_dmul_pred_on.sum
M=$M,sm__sass_thread_inst_executed_op_dfma_pred_on.sum,sm__sass_thread_inst_executed_op_fadd_pred_on.sum
M=$M,sm__sass_thread_inst_executed_op_fmul_pred_on.sum,sm__sass_thread_inst_executed_op_ffma_pred_on.sum
M=$M,sm__inst_executed_pipe_fp64.sum,sm__pipe_fp64_cycles_active.avg.pct_of_peak_sustained_active
M=$M,sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active,sm__inst_executed_pipe_lsu.sum
M=$M,sm__throughput.avg.pct_of_peak_sustained_elapsed,gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed
M=$M,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active
M=$M,smsp__issue_active.avg.pct_of_peak_sustained_active,sm__cycles_elapsed.avg.per_second
for s in $sizes; do
    for v in $variants; do
        tag="${v}_${s/:/x}_${prec}"
        if [[ " $steps " == *" counts "* ]]; then
            echo "=== counts $tag"; t0=$SECONDS
            $NCU --profile-from-start off --metrics "$M" --csv --page raw \
                $PY "$vdir/one_call.py" "$v" --size "$s" "${fp[@]}" > "$out/ncu_counts_$tag.csv" 2> "$out/ncu_counts_$tag.log"
            echo "    $(($(grep -c '^"' "$out/ncu_counts_$tag.csv") - 2)) kernels, $((SECONDS - t0)) s"
        fi
        if [[ " $steps " == *" full "* ]]; then
            echo "=== full $tag"; t0=$SECONDS
            $NCU --profile-from-start off --set full --import-source no --launch-count "$nfull" -f \
                -o "$out/ncu_full_$tag" $PY "$vdir/one_call.py" "$v" --size "$s" "${fp[@]}" > "$out/ncu_full_$tag.log" 2>&1
            $NCU --import "$(ls "$out/ncu_full_$tag".ncu-rep* | head -1)" --csv --page raw > "$out/ncu_full_$tag.csv"
            echo "    $(($(grep -c '^"' "$out/ncu_full_$tag.csv") - 2)) kernels, $((SECONDS - t0)) s"
        fi
        if [[ " $steps " == *" nsys "* ]]; then
            echo "=== nsys $tag"; t0=$SECONDS
            $NSYS profile -t cuda,nvtx --capture-range=cudaProfilerApi --capture-range-end=stop -f true \
                -o "$out/nsys_$tag" $PY "$vdir/one_call.py" "$v" --size "$s" "${fp[@]}" --calls 3 > "$out/nsys_$tag.log" 2>&1
            $NSYS export -t sqlite -f true -o "$out/nsys_$tag.sqlite" "$out/nsys_$tag.nsys-rep" >> "$out/nsys_$tag.log" 2>&1
            echo "    $((SECONDS - t0)) s"
        fi
    done
done
echo done
