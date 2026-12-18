#!/usr/bin/env bash
# Micro-experiment 1 (PLAN_CN.md 2026-12-16 11:40): ported CutMix-CD on WHU 5% with BTC's |f1 - f2| difference
# (SubAbsDiff, config_tag BTC-R50ABS); everything else as arm 2 of 2026-12-14 12:30. Seeds 42/43/44, last epoch,
# TEST split once. Usage: cutmix_abs_run.sh smoke  -> smoke check only (validation split, not results)
#                         cutmix_abs_run.sh        -> smoke if not yet done, then the 3 runs (resumable).
set -u
MODE=${1:-main}
B=/mnt/c/Users/Jupyter/Desktop/elsevier_multimodalSingleStep/route3_20261009/Exp_CD_20261120/cutmix
LOG=$B/logs; mkdir -p "$LOG"; RES=$LOG/abs_results.csv; SMK=$LOG/abs_smoke_results.csv
exec > >(tee -a "$LOG/abs.log") 2>&1
fail(){ echo "FAIL: $1"; echo "FAIL $1 $(date '+%F %T')" > "$LOG/abs.status"; exit 1; }
exec 8>/tmp/cutmix_abs_run.lock; flock -n 8 || { echo "cutmix_abs_run.sh is already running; not starting a second one"; exit 0; }
echo "==== $(date) CutMix-CD |f1-f2| ($MODE) start"
while pgrep -f "_train.py --config|_diag.py --config|_diag3.py --config|_diag5.py --config|cutmixcd_btc.py --config|train_LEVIR.py" > /dev/null; do
  echo "WAITING $(date '+%F %T') (another training is running)" > "$LOG/abs.status"; sleep 300
done
echo "RUNNING $(date '+%F %T')" > "$LOG/abs.status"
export PATH=/usr/lib/wsl/lib:$PATH
source "$HOME/miniforge3/etc/profile.d/conda.sh" || fail conda-profile
conda activate btc_env || fail activate
W=$HOME/work; OUT=$W/semicd_btc; STATE=$W/cutmix_state; mkdir -p "$STATE"
cd "$W/BTC-change-detection" || fail cd
cp "$B/../semi2/semi_train.py" ./semi_train.py || fail copy-semi
cp "$B/cutmixcd_btc.py" ./cutmixcd_btc.py || fail copy-port
sha256sum semi_train.py cutmixcd_btc.py
sha256sum semi_train.py | grep -q '^c79a52623e9697fa' || fail semi-sha
sha256sum cutmixcd_btc.py | grep -q '^c5145db37a62da04' || fail port-sha
mkcfg(){ # $1 dataset $2 epochs -> R50 + |f1 - f2| (same edit as whu_confirm.sh r50abs)
  local C=configs/exp/cmabs_r50_$1_$2.yaml
  sed -E "s#^(\s*dataset:\s*).*#\1\"$1\"\n  use_hf: False\n  data_path: \"$OUT\"#" configs/exp/BTC-T.yaml > "$C"
  sed -i -E "s/^(\s*epochs:\s*)[0-9]+/\1$2/; s/^(vis_path:\s*)True/\1False/; s/^config_tag:\s*BTC-T/config_tag: BTC-R50ABS/; s#^(\s*model_name:\s*).*#\1microsoft/resnet-50#; s#models\.modules\.simple_diff\.SubDiff\b#models.modules.simple_diff.SubAbsDiff#" "$C"
  grep -q "microsoft/resnet-50" "$C" && grep -q "config_tag: BTC-R50ABS" "$C" && grep -q "simple_diff.SubAbsDiff" "$C" && ! grep -q "simple_diff.SubDiff\b" "$C" || return 1
  echo "$C"
}
port(){ # $1 csv $2 tag $3 dataset $4 epochs $5 seed $6 warm
  local R=$1 TAG=$2 CFG N IPE KS
  if [ -f "$R" ] && grep -q "^$TAG," "$R"; then echo "skip $TAG (done)"; return 0; fi
  CFG=$(mkcfg "$3" "$4") || fail "cfg-$TAG"
  grep -n "simple_diff" "$CFG"
  N=$(ls "$OUT/$3/train/A" | wc -l); IPE=$(( N / 32 )); KS=$(( 600 / IPE ))
  echo "---- $(date '+%F %T') $TAG: $3 ($N labelled, $IPE it/epoch), $4 epochs, warm $6, seed $5, |f1-f2|"
  echo "RUNNING $TAG $(date '+%F %T')" > "$LOG/abs.status"
  CUTMIX_WARM_EPOCHS=$6 python cutmixcd_btc.py --config "$CFG" --seed "$5" --tag "$TAG" --unl_root "$OUT/full/whu/train" \
    --lambda_u 1.0 --tau 0.97 --cutmix_p 0.0 --state_dir "$STATE/$TAG" --state_every "$KS" --log_every 25 \
    --results_csv "$R" || return 1
  grep -q "^$TAG," "$R" || return 1
}
if [ ! -f "$LOG/abs_smoke.ok" ]; then
  port "$SMK" cmabs_smoke_whu whu_semi5_pilot 3 42 1 || fail smoke
  echo "==== smoke done (not results)"; touch "$LOG/abs_smoke.ok"
fi
if [ "$MODE" = smoke ]; then echo "SMOKE_OK $(date '+%F %T')" > "$LOG/abs.status"; exit 0; fi
for SEED in 42 43 44; do port "$RES" cm_btc_r50abs_whu_r5_s$SEED whu_semi5 600 $SEED 50 || fail "abs-$SEED"; done
echo "==== $(date) CutMix-CD |f1-f2| done"; cat "$RES"
echo "DONE $(date '+%F %T')" > "$LOG/abs.status"
