#!/usr/bin/env bash
# UniMatch-style semi-supervised training on the strong ResNet-50 baseline (hypothesis B, step 2d).
#   um_run.sh smoke : 8 epochs on the 5% split (test folder = VALIDATION split), killed after epoch 4 and resumed. Not a result.
#   um_run.sh main  : (a) validation tuning, seed 42: tau 0.95 and tau 0.99; (b) the tau with the higher validation IoU
#                     (exact tie -> 0.95) is used for (c) the final test evaluation, seeds 42/43/44, run once.
# Both use BTC's recipe with an ImageNet-pretrained ResNet-50 (microsoft/resnet-50), 6000 iterations (500 epochs on 5%),
# last-epoch model, lambda_u 1, CutMix 0.5. Resumable: finished runs are skipped; an interrupted run continues from
# its last saved state (about every 10 minutes).
set -u
STAGE=${1:-smoke}
BASE=/mnt/c/Users/Jupyter/Desktop/elsevier_multimodalSingleStep/route3_20261009/Exp_CD_20261120/unimatch
LOG=$BASE/logs; mkdir -p "$LOG"; RES=$LOG/${STAGE}_results.csv
exec > >(tee -a "$LOG/$STAGE.log") 2>&1
fail(){ echo "FAIL: $1"; echo "FAIL $1 $(date '+%F %T')" > "$LOG/$STAGE.status"; exit 1; }
if pgrep -f "_train.py --config" > /dev/null; then echo "a training process is already running; not starting a second one"; exit 0; fi
echo "==== $(date) unimatch $STAGE start"
echo "RUNNING $(date '+%F %T')" > "$LOG/$STAGE.status"
export PATH=/usr/lib/wsl/lib:$PATH
source "$HOME/miniforge3/etc/profile.d/conda.sh" || fail conda-profile
conda activate btc_env || fail activate
W=$HOME/work; OUT=$W/semicd_btc; STATE=$W/semi2_state; mkdir -p "$STATE"
cd "$W/BTC-change-detection" || fail cd
cp "$BASE/../semi2/semi_train.py" ./semi_train.py || fail copy-semi-train
cp "$BASE/unimatch_train.py" ./unimatch_train.py || fail copy-unimatch
sha256sum semi_train.py unimatch_train.py
mkcfg(){ # $1 dataset $2 epochs -> prints config path
  local C=configs/exp/um_r50_$1_$2.yaml
  sed -E "s#^(\s*dataset:\s*).*#\1\"$1\"\n  use_hf: False\n  data_path: \"$OUT\"#" configs/exp/BTC-T.yaml > "$C"
  sed -i -E "s/^(\s*epochs:\s*)[0-9]+/\1$2/; s/^(vis_path:\s*)True/\1False/; s/^config_tag:\s*BTC-T/config_tag: BTC-R50/; s#^(\s*model_name:\s*).*#\1microsoft/resnet-50#" "$C"
  grep -q "microsoft/resnet-50" "$C" && grep -q "config_tag: BTC-R50" "$C" || return 1
  echo "$C"
}
N=$(ls "$OUT/levir_semi5/train/A" | wc -l); IPE=$(( N / 32 )); KSTATE=$(( 600 / IPE ))
run(){ # $1 tag $2 dataset $3 epochs $4 seed $5 tau [$6 extra args]
  local TAG=$1 CFG
  if [ -f "$RES" ] && grep -q "^$TAG," "$RES"; then echo "skip $TAG (done)"; return 0; fi
  CFG=$(mkcfg "$2" "$3") || fail "cfg-$TAG"
  echo "---- $(date '+%F %T') $TAG: $2, seed $4, $3 epochs x $IPE iterations, UniMatch, lambda_u 1, tau $5, cutmix 0.5"
  echo "RUNNING $TAG $(date '+%F %T')" > "$LOG/$STAGE.status"
  python unimatch_train.py --config "$CFG" --seed "$4" --tag "$TAG" --unl_root "$OUT/full/levir/train" \
    --lambda_u 1.0 --tau "$5" --cutmix_p 0.5 --state_dir "$STATE/$TAG" --state_every "${7:-$KSTATE}" --log_every "${8:-25}" \
    --results_csv "$RES" ${6:-}
}
if [ "$STAGE" = smoke ]; then
  rm -rf "$STATE"/um_smoke* results/42/BTC-R50/um_smoke*; rm -f "$RES"
  run um_smoke levir_semi5_pilot 8 42 0.95 "--crash_after 4" 2 1; RC=$?
  echo "first session exit code $RC (75 expected)"; [ $RC -eq 75 ] || fail "smoke-first-session rc=$RC"
  run um_smoke levir_semi5_pilot 8 42 0.95 "" 2 1 || fail smoke-resume
  grep -q "^um_smoke," "$RES" || fail smoke-no-result
  nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
else
  for T in 0.95 0.99; do run um_val_t${T#0.}_s42 levir_semi5_pilot 500 42 $T || fail "um_val_t$T"; done
  TAU=$(python - "$RES" <<'PY'
import csv, sys
r = {row["tag"]: float(row["cIoU"]) for row in csv.DictReader(open(sys.argv[1]))}
a, b = r["um_val_t95_s42"], r["um_val_t99_s42"]
print("0.99" if b > a else "0.95")
PY
) || fail choose-tau
  echo "==== validation: chosen tau $TAU (rule: higher validation IoU, tie -> 0.95)"; echo "$TAU" > "$LOG/chosen_tau.txt"
  for SEED in 42 43 44; do run um_fin_r5_s$SEED levir_semi5 500 $SEED "$TAU" || fail "um_fin_s$SEED"; done
fi
echo "==== $(date) unimatch $STAGE done"; cat "$RES"
echo "DONE $(date '+%F %T')" > "$LOG/$STAGE.status"
