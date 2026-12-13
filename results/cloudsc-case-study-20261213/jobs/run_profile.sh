#!/bin/bash -l
#SBATCH --job-name=cloudsc-profile
#SBATCH --gpus=5060ti:1
#SBATCH --account=dphpc
#SBATCH --time=60
#SBATCH --mem=40G
#SBATCH --output=run_profile_%j.log
# Nsight Compute profile of the optimised version (skip check) at XL, same settings as the earlier Triton and CUDA
# profiles, so the per-cell comparison with ECMWF's CUDA uses a measured value. Submit from ~/play.
source ~/hb-env.sh
export PATH=/usr/local/cuda/bin:$PATH
P=~/play
R=$P/results_profile
mkdir -p "$R"
command -v ncu || { echo "ncu not found"; exit 1; }
[ "$(grep -c 'if tl.max(sel_' $P/cloudsc_monolith_skip.py)" = 25 ] || { echo "cloudsc_monolith_skip.py is not the skip version"; exit 1; }
echo "=== $(date +%H:%M:%S) profiling"
ncu --replay-mode application --set full --import-source yes -k regex:cloudsc_monolith_kernel -c 1 -f \
    -o "$R/skip_xl" python $P/probe_monolith.py --preset XL --variants 32:1 --reps 1 --module $P/cloudsc_monolith_skip.py
f=$(ls "$R"/skip_xl.ncu-rep* 2>/dev/null | head -1)
[ -n "$f" ] || { echo "no report"; exit 1; }
ncu -i "$f" --page raw --csv > "$R/skip_xl_raw.csv"
ncu -i "$f" --page source --print-source sass --csv > "$R/skip_xl_source_sass.csv"
echo "=== $(date +%H:%M:%S) done"
cd "$P" && tar czf results_profile.tgz results_profile/*.csv run_profile_*.log && echo "packed ~/play/results_profile.tgz"
