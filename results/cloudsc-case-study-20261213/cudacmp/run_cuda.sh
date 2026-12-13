#!/bin/bash -l
#SBATCH --job-name=cloudsc-cuda
#SBATCH --gpus=5060ti:1
#SBATCH --account=dphpc
#SBATCH --time=60
#SBATCH --mem=40G
#SBATCH --output=run_cuda_%j.log
# ECMWF's CUDA C CloudSC variants on the same GPU: build, check against ECMWF's reference, time, profile.
# Submit from ~/play/cudacmp:  cd ~/play/cudacmp && sbatch run_cuda.sh
# The dwarf's input has 100 real columns and 137 levels; NGPTOT columns are made by repeating them.

export PATH=/usr/local/cuda/bin:$PATH
export CUDA_MODULE_LOADING=EAGER   # load the kernel before the timed launch
C=$(pwd)
NGPTOT=131072
OUT=$C/out
R=$C/results
mkdir -p "$OUT" "$R"
step() { echo; echo "=== $(date +%H:%M:%S) $*"; }

step "0. toolchain"
nvcc --version | tail -2
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

step "1. build (ECMWF's flags, FP64, sm_120)"
./build.sh
cp logs/build_*.log "$R/"

cd "$C/data"
step "2. correctness against ECMWF's reference (first run of each variant keeps the validation table)"
VARIANTS=""
for v in cuda cuda-hoist cuda-k-caching cuda-opt; do
    [ -x "$C/bin/dwarf-cloudsc-c-$v" ] && VARIANTS="$VARIANTS $v"
done
echo "built:$VARIANTS"

step "3. timing: 5 runs per variant, NPROMA (threads per block) 64 and 128, $NGPTOT columns"
for v in $VARIANTS; do
    for np in 64 128; do
        for r in 1 2 3 4 5; do
            "$C/bin/dwarf-cloudsc-c-$v" 1 $NGPTOT $np > "$OUT/${v}_n${np}_r${r}.txt" 2>&1
        done
        grep "TOTAL" "$OUT/${v}_n${np}_r1.txt"
    done
done
python3 "$C/parse_cuda.py" "$OUT" | tee "$R/cuda_summary.txt"
cp "$OUT"/*_r1.txt "$R/"

step "4. Nsight Compute: plain and k-caching variants, NPROMA 128 (application replay)"
for v in cuda-k-caching cuda; do
    [ -x "$C/bin/dwarf-cloudsc-c-$v" ] || continue
    ncu --replay-mode application --set full --import-source yes -k regex:cloudsc_c -c 1 -f -o "$R/$v" \
        "$C/bin/dwarf-cloudsc-c-$v" 1 $NGPTOT 128 > "$R/${v}_ncu_run.txt" 2>&1
    f=$(ls "$R/$v".ncu-rep* 2>/dev/null | head -1)
    if [ -n "$f" ]; then
        ncu -i "$f" --page details --print-details all --csv > "$R/${v}_details.csv"
        ncu -i "$f" --page raw --csv > "$R/${v}_raw.csv"
        ncu -i "$f" --page source --print-source sass --csv > "$R/${v}_source_sass.csv"
    else
        echo "no profile for $v"; tail -5 "$R/${v}_ncu_run.txt"
    fi
done

step "done"
cd "$C" && tar czf cuda_results.tgz results run_cuda_*.log && echo "packed ~/play/cudacmp/cuda_results.tgz"
