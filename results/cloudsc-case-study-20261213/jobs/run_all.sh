#!/bin/bash -l
#SBATCH --job-name=cloudsc-runs
#SBATCH --gpus=5060ti:1
#SBATCH --account=dphpc
#SBATCH --time=90
#SBATCH --mem=40G
#SBATCH --output=run_all_%j.log
# All CloudSC measurements in one job, most important first. Submit from ~/play:  cd ~/play && sbatch run_all.sh
# Results land in ~/play/results (packed into ~/play/results.tgz at the end). A failed step doesn't stop the rest.

source ~/hb-env.sh
export PATH=/usr/local/cuda/bin:$PATH
P=~/play
R=$P/results
mkdir -p "$R"
PERS=$P/cloudsc_monolith_persistent.py
FP32=$P/cloudsc_monolith_persistent_fp32.py
PROBE="python $P/probe_monolith.py --csv $R/timings.csv"
# Application replay reruns the whole program once per profiler pass: slower, but XL doesn't fit kernel replay's copies.
NCU="ncu --replay-mode application --set full --import-source yes -k regex:cloudsc_monolith_kernel -c 1 -f"
step() { echo; echo "=== $(date +%H:%M:%S) $*"; }

nvidia-smi --query-gpu=name,memory.total,clocks.max.sm --format=csv > "$R/gpu.txt"

step "1. size sweep: 16-launch version vs persistent, S to XL"
for s in S M L XL; do
    $PROBE --label sizes --preset $s --variants 32:1 --reps 5
    $PROBE --label sizes --preset $s --variants 32:1 --reps 5 --module $PERS
done

step "2. Nsight Compute: persistent kernel at XL (one launch = the whole call)"
$NCU -o "$R/persistent_xl" python $P/probe_monolith.py --preset XL --variants 32:1 --reps 1 --module $PERS

step "3. column grouping in the persistent kernel at XL (two new compiles)"
$PROBE --label grouping --preset XL --variants 32:1,64:2,16:1 --reps 5 --module $PERS

step "4. numba reference on the job's CPU cores at XL"
python $P/time_numba.py --preset XL --reps 3 --csv "$R/numba.csv"

step "5. precision: fp32 against fp64 at M"
python $P/precision_check.py --preset M --fp64 $PERS --fp32 $FP32 --csv "$R/precision_m.csv" | tee "$R/precision_m.txt"

step "6. speed: fp32 at XL, programs per SM 8 / 16 / 32 (fp32 needs fewer registers)"
$PROBE --label fp32 --preset XL --variants 32:1:8,32:1:16,32:1:32 --reps 5 --module $FP32

step "7. Nsight Compute: fp32 kernel at XL"
$NCU -o "$R/fp32_xl" python $P/probe_monolith.py --preset XL --variants 32:1:16 --reps 1 --module $FP32

step "8. export the profiles as text"
for name in persistent_xl fp32_xl; do
    f=$(ls "$R/$name".ncu-rep* 2>/dev/null | head -1)
    [ -z "$f" ] && { echo "no report for $name"; continue; }
    ncu -i "$f" --page details --print-details all --csv > "$R/${name}_details.csv"
    ncu -i "$f" --page raw --csv > "$R/${name}_raw.csv"
    ncu -i "$f" --page source --print-source cuda --csv > "$R/${name}_source_python.csv"
    ncu -i "$f" --page source --print-source sass --csv > "$R/${name}_source_sass.csv"
done
old=$(ls $P/cloudsc_m.ncu-rep* 2>/dev/null | head -1)
[ -n "$old" ] && ncu -i "$old" --page raw --csv > "$R/chunked_m_raw.csv"

step "done"
ls -la "$R"
cd "$P" && tar czf results.tgz results && echo "packed ~/play/results.tgz"
