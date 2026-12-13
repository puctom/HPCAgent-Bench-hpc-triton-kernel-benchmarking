#!/bin/bash -l
#SBATCH --job-name=cloudsc-rest
#SBATCH --gpus=5060ti:1
#SBATCH --account=dphpc
#SBATCH --time=60
#SBATCH --mem=40G
#SBATCH --output=run_rest_%j.log
# The steps of run_all.sh that failed (sizes, grouping, fp32), plus the register-cap experiment. The XL profile is
# already done. Submit from ~/play:  cd ~/play && sbatch run_rest.sh

source ~/hb-env.sh
export PATH=/usr/local/cuda/bin:$PATH
P=~/play
R=$P/results
mkdir -p "$R"
PERS=$P/cloudsc_monolith_persistent.py
FP32=$P/cloudsc_monolith_persistent_fp32.py
CAP=$P/cloudsc_monolith_persistent_regcap.py
PROBE="python $P/probe_monolith.py --csv $R/timings.csv"
step() { echo; echo "=== $(date +%H:%M:%S) $*"; }

step "0. check the files"
missing=0
for f in probe_monolith.py precision_check.py cloudsc_monolith_persistent.py cloudsc_monolith_persistent_fp32.py \
         cloudsc_monolith_persistent_regcap.py; do
    [ -f "$P/$f" ] || { echo "missing $P/$f"; missing=1; }
done
python $P/probe_monolith.py --help | grep -q -- "--csv" || { echo "probe_monolith.py is the old version"; missing=1; }
[ $missing = 1 ] && exit 1
echo "all files present"

step "1. size sweep: 16-launch version vs persistent, S to XL"
for s in S M L XL; do
    $PROBE --label sizes --preset $s --variants 32:1 --reps 5
    $PROBE --label sizes --preset $s --variants 32:1 --reps 5 --module $PERS
done

step "2. register cap at XL: none / 168 / 128 (8 / 12 / 16 warps per SM)"
python $P/probe_monolith.py --csv $R/regcap.csv --label regcap --preset XL --reps 5 \
    --variants 32:1:8:0,32:1:12:168,32:1:16:128 --module $CAP

step "3. column grouping in the persistent kernel at XL"
$PROBE --label grouping --preset XL --variants 32:1,64:2,16:1 --reps 5 --module $PERS

step "4. precision: fp32 against fp64 at M"
python $P/precision_check.py --preset M --fp64 $PERS --fp32 $FP32 --csv "$R/precision_m.csv" | tee "$R/precision_m.txt"

step "5. speed: fp32 at XL, programs per SM 8 / 16 / 32"
$PROBE --label fp32 --preset XL --variants 32:1:8,32:1:16,32:1:32 --reps 5 --module $FP32

step "6. Nsight Compute: fp32 kernel at XL"
ncu --replay-mode application --set full --import-source yes -k regex:cloudsc_monolith_kernel -c 1 -f \
    -o "$R/fp32_xl" python $P/probe_monolith.py --preset XL --variants 32:1:16 --reps 1 --module $FP32
f=$(ls "$R"/fp32_xl.ncu-rep* 2>/dev/null | head -1)
if [ -n "$f" ]; then
    ncu -i "$f" --page details --print-details all --csv > "$R/fp32_xl_details.csv"
    ncu -i "$f" --page raw --csv > "$R/fp32_xl_raw.csv"
fi

step "done"
ls -la "$R"
cd "$P" && tar czf results2.tgz results && echo "packed ~/play/results2.tgz"
