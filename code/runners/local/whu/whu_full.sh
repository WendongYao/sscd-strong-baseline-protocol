#!/usr/bin/env bash
# WHU-CD 100% labels, supervised only: upper bound for the label-ratio runs (PLAN_CN.md 2026-11-30 17:30).
# BTC's full-data recipe (100 epochs; 5,947 pairs -> 185 iterations per epoch), last-epoch model, TEST split, run once;
# ResNet-50 then Swin-T, seeds 42/43/44; production script semi_train.py (lambda_u 0). Smoke check first (1 epoch each,
# not results). Waits if another training is running. Resumable (finished runs skipped; interrupted runs continue).
set -u
STAGE=full
BASE=/mnt/c/Users/Jupyter/Desktop/elsevier_multimodalSingleStep/route3_20261009/Exp_CD_20261120/whu
LOG=$BASE/logs; mkdir -p "$LOG"; RES=$LOG/${STAGE}_results.csv; SMK=$LOG/${STAGE}_smoke_results.csv
exec 8>/tmp/whu_full.lock; flock -n 8 || { echo "whu_full.sh is already running"; exit 0; }
exec > >(tee -a "$LOG/$STAGE.log") 2>&1
fail(){ echo "FAIL: $1"; echo "FAIL $1 $(date '+%F %T')" > "$LOG/$STAGE.status"; exit 1; }
echo "==== $(date) WHU $STAGE start"
while pgrep -f "_train.py --config|_diag.py --config|_diag3.py --config|_diag5.py --config" > /dev/null; do
  echo "WAITING $(date '+%F %T') (another training is running)" > "$LOG/$STAGE.status"; sleep 300
done
echo "RUNNING $(date '+%F %T')" > "$LOG/$STAGE.status"
export PATH=/usr/lib/wsl/lib:$PATH
source "$HOME/miniforge3/etc/profile.d/conda.sh" || fail conda-profile
conda activate btc_env || fail activate
W=$HOME/work; OUT=$W/semicd_btc; STATE=$W/semi2_state; mkdir -p "$STATE"
cd "$W/BTC-change-detection" || fail cd
cp "$BASE/../semi2/semi_train.py" ./semi_train.py || fail copy-semi-train
sha256sum semi_train.py
[ -f "$OUT/.whu_ok" ] || fail no-whu-data
N=$(ls "$OUT/full/whu/train/A" | wc -l); IPE=$(( N / 32 )); KSTATE=$(( 600 / IPE )); [ "$KSTATE" -ge 1 ] || KSTATE=1
echo "WHU full: $N labelled pairs, $IPE iterations per epoch; test $(ls "$OUT/full/whu/test/A" | wc -l)"
mkcfg(){ # $1 backbone(r50|t) $2 epochs -> prints config path
  local C=configs/exp/whufull_$1_$2.yaml
  sed -E "s#^(\s*dataset:\s*).*#\1\"full/whu\"\n  use_hf: False\n  data_path: \"$OUT\"#" configs/exp/BTC-T.yaml > "$C"
  sed -i -E "s/^(\s*epochs:\s*)[0-9]+/\1$2/; s/^(vis_path:\s*)True/\1False/" "$C"
  if [ "$1" = r50 ]; then
    sed -i -E "s/^config_tag:\s*BTC-T/config_tag: BTC-R50/; s#^(\s*model_name:\s*).*#\1microsoft/resnet-50#" "$C"
    grep -q "microsoft/resnet-50" "$C" && grep -q "config_tag: BTC-R50" "$C" || return 1
  else
    grep -q "config_tag: BTC-T" "$C" && grep -q "swin-tiny" "$C" || return 1
  fi
  echo "$C"
}
run1(){ # $1 csv $2 tag $3 backbone $4 epochs $5 seed
  local CFG
  if [ -f "$1" ] && grep -q "^$2," "$1"; then echo "skip $2 (done)"; return 0; fi
  CFG=$(mkcfg "$3" "$4") || fail "cfg-$2"
  echo "---- $(date '+%F %T') $2: full/whu, $3, seed $5, $4 epochs x $IPE iterations, supervised (lambda_u 0)"
  echo "RUNNING $2 $(date '+%F %T')" > "$LOG/$STAGE.status"
  python semi_train.py --config "$CFG" --seed "$5" --tag "$2" --unl_root "$OUT/full/whu/train" \
    --lambda_u 0 --tau 0.99 --cutmix_p 0.5 --state_dir "$STATE/$2" --state_every "$KSTATE" --log_every 5 \
    --results_csv "$1" || fail "$2"
  grep -q "^$2," "$1" || fail "$2-no-result-line"
}
if [ ! -f "$LOG/full_smoke.ok" ]; then
  run1 "$SMK" whu_fullsmoke_r50 r50 1 42; run1 "$SMK" whu_fullsmoke_t t 1 42
  echo "==== smoke done (not results)"; cat "$SMK"; touch "$LOG/full_smoke.ok"
fi
for BB in r50 t; do for SEED in 42 43 44; do run1 "$RES" whu_${BB}_sup_full_s$SEED $BB 100 $SEED; done; done
echo "==== $(date) WHU $STAGE done"; cat "$RES"
echo "DONE $(date '+%F %T')" > "$LOG/$STAGE.status"
