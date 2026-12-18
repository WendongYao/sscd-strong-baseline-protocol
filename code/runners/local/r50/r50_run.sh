#!/usr/bin/env bash
# Backbone check (hypothesis B, step 2b): BTC's training recipe with an ImageNet-pretrained ResNet-50 encoder
# (microsoft/resnet-50) instead of the Cityscapes-pretrained Swin-T; everything else identical to step 1
# (subtraction difference, UperNet decoder, dice loss, flips/rotate, AdamW 1e-4, cosine, batch 32, 6000 iterations,
# last-epoch model). Stage "smoke": 8 epochs on the 5% split, test folder = VALIDATION split, only to see that it runs.
# Stage "final": 5% labels x seeds 42/43/44, test split, run once. Resumable: finished runs are skipped.
set -u
STAGE=${1:-smoke}
BASE=/mnt/c/Users/Jupyter/Desktop/elsevier_multimodalSingleStep/route3_20261009/Exp_CD_20261120/r50
LOG=$BASE/logs; mkdir -p "$LOG/$STAGE"
exec > >(tee -a "$LOG/$STAGE.log") 2>&1
echo RUNNING > "$LOG/$STAGE.status"
fail(){ echo "FAIL: $1"; echo "FAIL $1" > "$LOG/$STAGE.status"; exit 1; }
echo "==== $(date) r50 $STAGE start"
export PATH=/usr/lib/wsl/lib:$PATH
source "$HOME/miniforge3/etc/profile.d/conda.sh" || fail conda-profile
conda activate btc_env || fail activate
W=$HOME/work; OUT=$W/semicd_btc; cd "$W/BTC-change-detection" || fail cd
mkcfg(){ # $1 dataset $2 epochs -> configs/exp/r50_$1_$2.yaml
  local C=configs/exp/r50_$1_$2.yaml
  sed -E "s#^(\s*dataset:\s*).*#\1\"$1\"\n  use_hf: False\n  data_path: \"$OUT\"#" configs/exp/BTC-T.yaml > "$C"
  sed -i -E "s/^(\s*epochs:\s*)[0-9]+/\1$2/; s/^(\s*val_freq:\s*)[0-9]+/\1$(( $2 > 5 ? $2 / 5 : 1 ))/; s/^(vis_path:\s*)True/\1False/; s/^config_tag:\s*BTC-T/config_tag: BTC-R50/" "$C"
  sed -i -E "s#^(\s*model_name:\s*).*#\1microsoft/resnet-50#" "$C"
  grep -q "microsoft/resnet-50" "$C" && grep -q "config_tag: BTC-R50" "$C" || fail "cfg-edit"
  echo "$C"
}
[ -f "$LOG/$STAGE/results.csv" ] || echo "dataset,seed,epochs,F1,Precision,Recall,cIoU,seconds" > "$LOG/$STAGE/results.csv"
if [ "$STAGE" = smoke ]; then RUNS="levir_semi5_pilot:42:8"; else RUNS="levir_semi5:42:500 levir_semi5:43:500 levir_semi5:44:500"; fi
( while true; do nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader >> "$LOG/${STAGE}_gpu_log.txt"; sleep 300; done ) &
MON=$!
for RUN in $RUNS; do
  IFS=: read -r DS SEED EP <<< "$RUN"
  TAG=r50_${STAGE}_${DS}_s${SEED}
  if grep -q "^$DS,$SEED," "$LOG/$STAGE/results.csv"; then echo "skip $TAG (done)"; continue; fi
  CFG=$(mkcfg "$DS" "$EP") || { kill $MON; fail cfg; }
  [ "$STAGE" = smoke ] && { echo "---- config"; cat "$CFG"; }
  for OLD in results/$SEED/BTC-R50/${TAG}_*; do [ -d "$OLD" ] && mv "$OLD" "${OLD}__interrupted_$(date +%s)"; done
  echo "---- $(date +%T) $TAG: $EP epochs"; echo "RUNNING $TAG" > "$LOG/$STAGE.status"
  touch "$LOG/.r50_start"; T0=$(date +%s)
  python train.py --config "$CFG" --seed "$SEED" --tag "$TAG" || { kill $MON; fail "$TAG"; }
  RES=$(find results -name res.csv -newer "$LOG/.r50_start" | head -1)
  [ -n "$RES" ] || { kill $MON; fail "$TAG-no-result"; }
  cp "$RES" "$LOG/$STAGE/res_$TAG.csv"
  echo "$DS,$SEED,$EP,$(tail -1 "$RES"),$(( $(date +%s) - T0 ))" | tee -a "$LOG/$STAGE/results.csv"
done
kill $MON
echo "==== $(date) r50 $STAGE done"; cat "$LOG/$STAGE/results.csv"
echo DONE > "$LOG/$STAGE.status"
