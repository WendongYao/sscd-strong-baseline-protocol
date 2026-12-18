#!/usr/bin/env bash
# Fig. 7 (PLAN_CN.md 2026-12-13 13:40): WHU-CD 5%, ResNet-50, signed difference, seed 42, TEST split.
# 1) tile selection from ground truth only (before any training); 2) retrain supervised / FixMatch-style /
# UniMatch-style with the production scripts, the only change being that semi_train.py keeps the last-epoch state as
# final.ckpt instead of deleting it; 3) export test predictions and check the recomputed IoU against the logged one.
# Waits for any other training first. Resumable: finished runs and exports are skipped.
set -u
STAGE=fig7
BASE=/mnt/c/Users/Jupyter/Desktop/elsevier_multimodalSingleStep/route3_20261009/Exp_CD_20261120/whu
LOG=$BASE/logs; mkdir -p "$LOG"; RES=$LOG/${STAGE}_results.csv; FIG=$BASE/fig7; mkdir -p "$FIG"
exec > >(tee -a "$LOG/$STAGE.log") 2>&1
fail(){ echo "FAIL: $1"; echo "FAIL $1 $(date '+%F %T')" > "$LOG/$STAGE.status"; exit 1; }
exec 8>/tmp/whu_fig7.lock; flock -n 8 || { echo "fig7_run.sh is already running; not starting a second one"; exit 0; }
echo "==== $(date) WHU $STAGE start"
while pgrep -f "_train.py --config|_diag.py --config|_diag3.py --config|_diag5.py --config" > /dev/null; do
  echo "WAITING $(date '+%F %T') (another training is running)" > "$LOG/$STAGE.status"; sleep 300
done
echo "RUNNING $(date '+%F %T')" > "$LOG/$STAGE.status"
export PATH=/usr/lib/wsl/lib:$PATH
source "$HOME/miniforge3/etc/profile.d/conda.sh" || fail conda-profile
conda activate btc_env || fail activate
W=$HOME/work; OUT=$W/semicd_btc; STATE=$W/fig7_state; mkdir -p "$STATE"
cd "$W/BTC-change-detection" || fail cd
[ -f "$OUT/.whu_ok" ] || fail no-whu-data
# ---- 1) selection (ground truth only)
python "$BASE/fig7_select.py" "$OUT/whu_semi5/test" "$FIG" || fail select
# ---- scripts: production copies; semi_train.py patched only to keep final.ckpt
echo "c79a52623e9697fa  semi2/semi_train.py (expected prefix)"; sha256sum "$BASE/../semi2/semi_train.py" "$BASE/../unimatch/unimatch_train.py"
sha256sum "$BASE/../semi2/semi_train.py" | grep -q '^c79a52623e9697fa' || fail semi-train-sha
sha256sum "$BASE/../unimatch/unimatch_train.py" | grep -q '^8aee593f4d4688e9' || fail unimatch-sha
python - "$BASE/../semi2/semi_train.py" semi_train.py <<'PY' || fail patch
import sys
src = open(sys.argv[1], encoding="utf-8").read()
old = '        if (sd / "state.ckpt").exists():\n            (sd / "state.ckpt").unlink()\n'
new = '        if (sd / "state.ckpt").exists():\n            os.replace(sd / "state.ckpt", sd / "final.ckpt")  # Fig. 7: keep the last-epoch weights\n'
assert src.count(old) == 1, "patch target not found exactly once"
open(sys.argv[2], "w", encoding="utf-8").write(src.replace(old, new))
PY
cp "$BASE/../unimatch/unimatch_train.py" ./unimatch_train.py || fail copy-unimatch
cp "$BASE/fig7_export.py" ./fig7_export.py || fail copy-export
diff <(cat "$BASE/../semi2/semi_train.py") semi_train.py; sha256sum semi_train.py unimatch_train.py fig7_export.py
N=$(ls "$OUT/whu_semi5/train/A" | wc -l); IPE=$(( (N + 31) / 32 )); EP=600; KSTATE=$(( 600 / IPE ))
echo "WHU 5%: $N labelled pairs, $IPE iterations per epoch, $EP epochs; test tiles $(ls "$OUT/whu_semi5/test/A" | wc -l)"
C=configs/exp/fig7_r50_whu_semi5_$EP.yaml
sed -E "s#^(\s*dataset:\s*).*#\1\"whu_semi5\"\n  use_hf: False\n  data_path: \"$OUT\"#" configs/exp/BTC-T.yaml > "$C"
sed -i -E "s/^(\s*epochs:\s*)[0-9]+/\1$EP/; s/^(vis_path:\s*)True/\1False/; s/^config_tag:\s*BTC-T/config_tag: BTC-R50/; s#^(\s*model_name:\s*).*#\1microsoft/resnet-50#" "$C"
grep -q "microsoft/resnet-50" "$C" && grep -q "config_tag: BTC-R50" "$C" && grep -q "simple_diff.SubDiff" "$C" || fail cfg
# ---- 2) training
for M in sup fm um; do
  TAG=fig7_whu_r50_${M}_r5_s42
  case $M in sup) SCRIPT=semi_train.py; LAM=0.0; TAU=0.99;; fm) SCRIPT=semi_train.py; LAM=1.0; TAU=0.99;; um) SCRIPT=unimatch_train.py; LAM=1.0; TAU=0.95;; esac
  if [ -f "$RES" ] && grep -q "^$TAG," "$RES"; then echo "skip $TAG (done)"; continue; fi
  echo "---- $(date '+%F %T') $TAG: $SCRIPT, lambda_u $LAM, tau $TAU, cutmix 0.5, seed 42"
  echo "RUNNING $TAG $(date '+%F %T')" > "$LOG/$STAGE.status"
  python $SCRIPT --config "$C" --seed 42 --tag "$TAG" --unl_root "$OUT/full/whu/train" \
    --lambda_u $LAM --tau $TAU --cutmix_p 0.5 --state_dir "$STATE/$TAG" --state_every "$KSTATE" --log_every 25 \
    --results_csv "$RES" || fail "$TAG"
  grep -q "^$TAG," "$RES" && [ -f "$STATE/$TAG/final.ckpt" ] || fail "no-final-$TAG"
done
# ---- 3) export
for M in sup fm um; do
  TAG=fig7_whu_r50_${M}_r5_s42
  if [ -f "$FIG/export_$M.json" ] && grep -q '"match": true' "$FIG/export_$M.json"; then echo "skip export $M (done)"; continue; fi
  CI=$(grep "^$TAG," "$RES" | tail -1 | cut -d, -f12)
  echo "RUNNING export $M $(date '+%F %T')" > "$LOG/$STAGE.status"
  python fig7_export.py --config "$C" --seed 42 --tag "$TAG" --ckpt "$STATE/$TAG/final.ckpt" --method $M \
    --expect_ciou "$CI" --out "$FIG" || fail "export-$M"
done
echo "==== $(date) WHU $STAGE done"
echo "DONE $(date '+%F %T')" > "$LOG/$STAGE.status"
