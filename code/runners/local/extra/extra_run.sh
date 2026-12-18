#!/usr/bin/env bash
# Supplementary runs (PLAN_CN.md 2026-12-03 12:15), ResNet-50 + BTC recipe, signed difference, production scripts
# semi_train.py / unimatch_train.py unchanged, 6000-iteration epoch rule, last-epoch model, TEST split, run once:
#   X1  WHU-CD 10% supervised on this machine, seeds 42/43/44 (the 10% runs so far were on a Colab L4);
#   X2  CDD 20% and 40%, seeds 42/43/44, per seed supervised -> FixMatch-style (tau 0.99) -> UniMatch-style (tau 0.95).
# Waits until BTC+VL (semicdvl/btc_vl) is DONE and no other training runs. Resumable: finished runs skipped.
set -u
STAGE=extra
BASE=/mnt/c/Users/Jupyter/Desktop/elsevier_multimodalSingleStep/route3_20261009/Exp_CD_20261120/extra
LOG=$BASE/logs; mkdir -p "$LOG"; RES=$LOG/${STAGE}_results.csv; SMK=$LOG/smoke_results.csv
exec 8>/tmp/extra_run.lock; flock -n 8 || { echo "extra_run.sh is already running"; exit 0; }
exec > >(tee -a "$LOG/$STAGE.log") 2>&1
fail(){ echo "FAIL: $1"; echo "FAIL $1 $(date '+%F %T')" > "$LOG/$STAGE.status"; exit 1; }
echo "==== $(date) extra start"
while pgrep -f "_train.py --config|_diag[0-9]*.py --config|diffmatch_fixmatch.py|unimatch.py --config" > /dev/null || ! grep -q "^DONE" "$BASE/../semicdvl/btc_vl/logs/run.status" 2>/dev/null; do
  echo "WAITING $(date '+%F %T') (another training is running or BTC+VL is not done)" > "$LOG/$STAGE.status"; sleep 300
done
echo "RUNNING $(date '+%F %T')" > "$LOG/$STAGE.status"
export PATH=/usr/lib/wsl/lib:$PATH
source "$HOME/miniforge3/etc/profile.d/conda.sh" || fail conda-profile
conda activate btc_env || fail activate
W=$HOME/work; OUT=$W/semicd_btc; STATE=$W/semi2_state; mkdir -p "$STATE"
cd "$W/BTC-change-detection" || fail cd
cp "$BASE/../semi2/semi_train.py" ./semi_train.py || fail copy-semi-train
cp "$BASE/../unimatch/unimatch_train.py" ./unimatch_train.py || fail copy-unimatch
sha256sum semi_train.py unimatch_train.py
[ -f "$OUT/.cdd_ok" ] || fail no-cdd-data
[ -d "$OUT/whu_semi10/train/A" ] && [ -d "$OUT/full/whu/train/A" ] || fail no-whu-data
mkcfg(){ # $1 dataset $2 epochs -> prints config path (ResNet-50)
  local C=configs/exp/x_r50_${1//\//_}_$2.yaml
  sed -E "s#^(\s*dataset:\s*).*#\1\"$1\"\n  use_hf: False\n  data_path: \"$OUT\"#" configs/exp/BTC-T.yaml > "$C"
  sed -i -E "s/^(\s*epochs:\s*)[0-9]+/\1$2/; s/^(vis_path:\s*)True/\1False/; s/^config_tag:\s*BTC-T/config_tag: BTC-R50/; s#^(\s*model_name:\s*).*#\1microsoft/resnet-50#" "$C"
  grep -q "microsoft/resnet-50" "$C" && grep -q "config_tag: BTC-R50" "$C" || return 1
  echo "$C"
}
run(){ # $1 csv $2 tag $3 dataset $4 epochs $5 seed $6 method(sup|fm|um) $7 state_every $8 unlabelled pool
  local CFG SCRIPT LAM TAU
  if [ -f "$1" ] && grep -q "^$2," "$1"; then echo "skip $2 (done)"; return 0; fi
  CFG=$(mkcfg "$3" "$4") || fail "cfg-$2"
  case $6 in sup) SCRIPT=semi_train.py; LAM=0.0; TAU=0.99;; fm) SCRIPT=semi_train.py; LAM=1.0; TAU=0.99;; um) SCRIPT=unimatch_train.py; LAM=1.0; TAU=0.95;; esac
  echo "---- $(date '+%F %T') $2: $3, seed $5, $4 epochs, $SCRIPT, lambda_u $LAM, tau $TAU, cutmix 0.5"
  echo "RUNNING $2 $(date '+%F %T')" > "$LOG/$STAGE.status"
  python $SCRIPT --config "$CFG" --seed "$5" --tag "$2" --unl_root "$8" \
    --lambda_u $LAM --tau $TAU --cutmix_p 0.5 --state_dir "$STATE/$2" --state_every "$7" --log_every 25 \
    --results_csv "$1" || fail "$2"
  grep -q "^$2," "$1" || fail "$2-no-result-line"
}
ep(){ local N; N=$(ls "$OUT/$1/train/A" | wc -l); local I=$(( (N + 31) / 32 )); echo "$(( (6000 + I - 1) / I )) $(( 600 / (N / 32) ))"; }
read EP KS < <(ep whu_semi10); echo "X1 whu_semi10: $EP epochs, state every $KS"
for SEED in 42 43 44; do run "$RES" whu_r50_sup_r10_local_s$SEED whu_semi10 $EP $SEED sup $KS "$OUT/full/whu/train"; done
for R in 20 40; do
  read EP KS < <(ep cdd_semi$R); echo "X2 cdd_semi$R: $EP epochs, state every $KS"
  for SEED in 42 43 44; do for M in sup fm um; do run "$RES" cdd_r50_${M}_r${R}_s$SEED cdd_semi$R $EP $SEED $M $KS "$OUT/full/cdd/train"; done; done
done
echo "==== $(date) extra done"; cat "$RES"
echo "DONE $(date '+%F %T')" > "$LOG/$STAGE.status"
