#!/usr/bin/env bash
# Hypothesis B, final test evaluation (run once): BTC-T supervised-only on the 5/10/20/40% LEVIR-CD label splits,
# 6000 iterations each, seeds 42-44, last-epoch model, test split. Resumable: finished runs are skipped.
set -u
BASE=/mnt/c/Users/Jupyter/Desktop/elsevier_multimodalSingleStep/route3_20261009/Exp_CD_20261120/semi
LOG=$BASE/logs; mkdir -p "$LOG/final"
exec > >(tee -a "$LOG/final.log") 2>&1
echo RUNNING > "$LOG/final.status"
fail(){ echo "FAIL: $1"; echo "FAIL $1" > "$LOG/final.status"; exit 1; }
echo "==== $(date) final evaluation RESUME"
export PATH=/usr/lib/wsl/lib:$PATH
source "$HOME/miniforge3/etc/profile.d/conda.sh" || fail conda-profile
conda activate btc_env || fail activate
W=$HOME/work; OUT=$W/semicd_btc; cd "$W/BTC-change-detection" || fail cd
ITERS=6000
[ -f "$LOG/final/results.csv" ] || echo "ratio,seed,train_pairs,epochs,F1,Precision,Recall,cIoU,seconds" > "$LOG/final/results.csv"
( while true; do nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader >> "$LOG/final_gpu_log.txt"; sleep 300; done ) &
MON=$!
for SEED in 42 43 44; do
  for R in 5 10 20 40; do
    TAG=final_r${R}_s${SEED}
    if grep -q "^$R,$SEED," "$LOG/final/results.csv"; then echo "skip $TAG (done)"; continue; fi
    N=$(ls "$OUT/levir_semi$R/train/A" | wc -l); IPE=$(( (N + 31) / 32 )); EP=$(( (ITERS + IPE - 1) / IPE )); VF=$(( EP / 5 ))
    CFG=configs/exp/semi_final_r$R.yaml
    sed -E "s#^(\s*dataset:\s*).*#\1\"levir_semi$R\"\n  use_hf: False\n  data_path: \"$OUT\"#" configs/exp/BTC-T.yaml > "$CFG"
    sed -i -E "s/^(\s*epochs:\s*)[0-9]+/\1$EP/; s/^(\s*val_freq:\s*)[0-9]+/\1$VF/; s/^(vis_path:\s*)True/\1False/" "$CFG"
    echo "---- $(date +%T) $TAG: $N pairs, $EP epochs"; echo "RUNNING $TAG" > "$LOG/final.status"
    for OLD in results/$SEED/BTC-T/${TAG}_*; do   # an interrupted earlier attempt leaves its folder behind; BTC refuses to reuse it
      [ -d "$OLD" ] && { mv "$OLD" "${OLD}__interrupted_$(date +%s)"; echo "moved aside unfinished folder $OLD"; }
    done
    touch "$LOG/.final_start"; T0=$(date +%s)
    python train.py --config "$CFG" --seed $SEED --tag $TAG || { kill $MON; fail "$TAG"; }
    RES=$(find results -name res.csv -newer "$LOG/.final_start" | head -1)
    [ -n "$RES" ] || { kill $MON; fail "$TAG-no-result"; }
    cp "$RES" "$LOG/final/res_$TAG.csv"
    echo "$R,$SEED,$N,$EP,$(tail -1 "$RES"),$(( $(date +%s) - T0 ))" | tee -a "$LOG/final/results.csv"
  done
done
kill $MON
python - "$LOG/final/results.csv" <<'PY'
import csv, sys, statistics as st, collections
rows = list(csv.DictReader(open(sys.argv[1]))); by = collections.defaultdict(list)
for r in rows: by[int(r["ratio"])].append((float(r["cIoU"]) * 100, float(r["F1"]) * 100))
print("ratio  n  IoU mean ± sd   F1 mean ± sd")
for k in sorted(by):
    i = [a for a, b in by[k]]; f = [b for a, b in by[k]]
    print(f"{k:>4}% {len(i)}  {st.mean(i):.2f} ± {st.stdev(i) if len(i) > 1 else 0:.2f}   {st.mean(f):.2f} ± {st.stdev(f) if len(f) > 1 else 0:.2f}")
PY
echo "==== $(date) final evaluation done"
echo DONE > "$LOG/final.status"
