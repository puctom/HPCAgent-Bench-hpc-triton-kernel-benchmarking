#!/bin/bash
# Nsight Systems / Nsight Compute data for Triton variants, through the harness's own call path (harness_call.py:
# run-framework's inputs, fresh input copies, warm-up and CUDA-event bracket, in-process so the profilers see it).
# Input of plots.py. One-shot job from the repo root:
#   PRESETS="M L" VARIANTS="v0_baseline v5_lean" srun --gpus 5060ti:1 -A dphpc -t 30 bash -l <this folder>/profile.sh
# Env: KERNEL (run-framework -b name, default qe_vloc_psi_k_acc), VDIR (folder of the variant files, default this one),
#      PRESETS, VARIANTS (file stems in VDIR), DTYPE (default float64), STEPS (subset of "time nsys counts full"),
#      REPEAT (timed calls for time / nsys, default 20 / 5), FULL_LAUNCHES (kernels with --set full, default 40),
#      OUT (default <repo>/results/<kernel>_prof, results/vloc_prof for vloc; git-ignored).
#   time:   CUDA-event times of REPEAT calls, no profiler (compare with canon.db: same call path)
#   nsys:   timeline of the warm-up call + REPEAT timed calls (CUDA API, kernels, NVTX "call <i>" = event bracket)
#   counts: every kernel of ONE timed call ("call 1"), a few counters (time, DRAM/L2 bytes, instructions, pipes)
#   full:   the first FULL_LAUNCHES kernels of that call with --set full (stall reasons, memory chart, ...)
set -u
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../../../../../.." && pwd)
vdir=$(cd "${VDIR:-$here}" && pwd)
kernel=${KERNEL:-qe_vloc_psi_k_acc}
cd "$repo" || exit 1
. hpcagent_bench/cluster/env.sh
export HPCAGENT_BENCH_GRADING_SEAL=false
presets=${PRESETS:-L}
variants=${VARIANTS:-v0_baseline}
dtype=${DTYPE:-float64}
steps=${STEPS:-time nsys counts full}
nfull=${FULL_LAUNCHES:-40}
out=${OUT:-$repo/results/${kernel}_prof}
[ "$kernel" = qe_vloc_psi_k_acc ] && out=${OUT:-$repo/results/vloc_prof}
prec=fp64; [ "$dtype" = float32 ] && prec=fp32
mkdir -p "$out"
NCU=$(command -v ncu || ls /opt/nvidia/nsight-compute/*/ncu /usr/local/cuda/bin/ncu 2>/dev/null | tail -1)
NSYS=$(command -v nsys || echo /usr/local/bin/nsys)
PY=$repo/.venv/bin/python
HC="$here/harness_call.py --kernel $kernel -d $dtype"
echo "node $(hostname) gpu $(nvidia-smi --query-gpu=name,driver_version,clocks.max.sm --format=csv,noheader)"
echo "ncu $($NCU --version | tail -1) | nsys $($NSYS --version)"
$PY -c "import torch, triton; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'triton', triton.__version__)"
M=gpu__time_duration.sum,dram__bytes_op_read.sum,dram__bytes_op_write.sum,lts__t_bytes.sum,lts__t_sector_hit_rate.pct
M=$M,lts__t_sectors_srcunit_tex_lookup_miss.sum,lts__t_sectors_srcunit_tex_lookup_hit.sum
M=$M,smsp__inst_executed.sum,smsp__thread_inst_executed.sum,launch__grid_size,launch__block_size
M=$M,sm__sass_thread_inst_executed_op_dadd_pred_on.sum,sm__sass_thread_inst_executed_op_dmul_pred_on.sum
M=$M,sm__sass_thread_inst_executed_op_dfma_pred_on.sum,sm__sass_thread_inst_executed_op_fadd_pred_on.sum
M=$M,sm__sass_thread_inst_executed_op_fmul_pred_on.sum,sm__sass_thread_inst_executed_op_ffma_pred_on.sum
M=$M,sm__inst_executed_pipe_fp64.sum,sm__pipe_fp64_cycles_active.avg.pct_of_peak_sustained_active
M=$M,sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active,sm__inst_executed_pipe_lsu.sum
M=$M,sm__throughput.avg.pct_of_peak_sustained_elapsed,gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed
M=$M,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active
M=$M,smsp__issue_active.avg.pct_of_peak_sustained_active,sm__cycles_elapsed.avg.per_second
for p in $presets; do
    for v in $variants; do
        impl="$vdir/$v.py"
        tag="${v}_${p}_${prec}"
        if [[ " $steps " == *" time "* ]]; then
            echo "=== time $tag"; t0=$SECONDS
            $PY $HC --impl "$impl" -p "$p" -r "${REPEAT:-20}" --json "$out/times.jsonl" 2>&1 | grep -E "median|Error|error" | tail -3
            echo "    $((SECONDS - t0)) s"
        fi
        if [[ " $steps " == *" nsys "* ]]; then
            echo "=== nsys $tag"; t0=$SECONDS
            $NSYS profile -t cuda,nvtx --capture-range=cudaProfilerApi --capture-range-end=stop -f true \
                -o "$out/nsys_$tag" $PY $HC --impl "$impl" -p "$p" -r "${REPEAT:-5}" --profile \
                --json "$out/times_nsys.jsonl" > "$out/nsys_$tag.log" 2>&1
            grep -E "median" "$out/nsys_$tag.log" | tail -1
            $NSYS export -t sqlite -f true -o "$out/nsys_$tag.sqlite" "$out/nsys_$tag.nsys-rep" >> "$out/nsys_$tag.log" 2>&1
            echo "    $((SECONDS - t0)) s"
        fi
        if [[ " $steps " == *" counts "* ]]; then
            echo "=== counts $tag"; t0=$SECONDS
            $NCU --profile-from-start off --nvtx --nvtx-include "call 1/" --metrics "$M" --csv --page raw \
                $PY $HC --impl "$impl" -p "$p" -r 1 --profile > "$out/ncu_counts_$tag.csv" 2> "$out/ncu_counts_$tag.log"
            echo "    $(($(grep -c '^"' "$out/ncu_counts_$tag.csv") - 2)) kernels, $((SECONDS - t0)) s"
        fi
        if [[ " $steps " == *" full "* ]]; then
            echo "=== full $tag"; t0=$SECONDS
            $NCU --profile-from-start off --nvtx --nvtx-include "call 1/" --set full --import-source no \
                --launch-count "$nfull" -f -o "$out/ncu_full_$tag" \
                $PY $HC --impl "$impl" -p "$p" -r 1 --profile > "$out/ncu_full_$tag.log" 2>&1
            $NCU --import "$(ls "$out/ncu_full_$tag".ncu-rep* | head -1)" --csv --page raw > "$out/ncu_full_$tag.csv"
            echo "    $(($(grep -c '^"' "$out/ncu_full_$tag.csv") - 2)) kernels, $((SECONDS - t0)) s"
        fi
    done
done
echo done
