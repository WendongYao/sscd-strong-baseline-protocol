#!/usr/bin/env bash
# WHU-CD 5%, TEST split: confirmation of the collapse findings (PLAN_CN.md 2026-11-29 17:20). ResNet-50, seeds 42/43/44,
# 600 epochs x 9, last-epoch model, run once. Per seed: |f1-f2| supervised -> |f1-f2| UniMatch-style (production scripts
# semi_train.py / unimatch_train.py, as the final WHU runs of 11-24) -> Swin-T supervised teacher (weights saved) ->
# signed R50 UniMatch-style with that fixed teacher (unimatch_diag5.py); at the end |f1-f2| FixMatch-style for all seeds.
# Smoke check first (3 epochs of the two new production paths on the validation split, not results).
# If another training is still running (e.g. the LEVIR upper bound), this script waits for it to finish, then starts.
# Resumable: finished runs are skipped; an interrupted run continues from its last saved state.
set -u
STAGE=confirm
BASE=/mnt/c/Users/Jupyter/Desktop/elsevier_multimodalSingleStep/route3_20261009/Exp_CD_20261120/whu
LOG=$BASE/logs; mkdir -p "$LOG"; RES=$LOG/${STAGE}_results.csv; SMK=$LOG/${STAGE}_smoke_results.csv
exec > >(tee -a "$LOG/$STAGE.log") 2>&1
fail(){ echo "FAIL: $1"; echo "FAIL $1 $(date '+%F %T')" > "$LOG/$STAGE.status"; exit 1; }
exec 8>/tmp/whu_confirm.lock; flock -n 8 || { echo "whu_confirm.sh is already running; not starting a second one"; exit 0; }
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
cp "$BASE/../unimatch/unimatch_train.py" ./unimatch_train.py || fail copy-unimatch
cp "$BASE/unimatch_diag.py" ./unimatch_diag.py || fail copy-diag
cp "$BASE/unimatch_diag3.py" ./unimatch_diag3.py || fail copy-diag3
cp "$BASE/unimatch_diag5.py" ./unimatch_diag5.py || fail copy-diag5
sha256sum semi_train.py unimatch_train.py unimatch_diag.py unimatch_diag3.py unimatch_diag5.py
[ -f "$OUT/.whu_ok" ] || fail no-whu-data
N=$(ls "$OUT/whu_semi5/train/A" | wc -l); IPE=$(( (N + 31) / 32 )); EP=$(( (6000 + IPE - 1) / IPE )); KSTATE=$(( 600 / IPE ))
echo "WHU 5%: $N labelled pairs, $IPE iterations per epoch, $EP epochs ($(( EP * IPE )) iterations); unlabelled pool full/whu/train $(ls "$OUT/full/whu/train/A" | wc -l)"
EP=600   # same epoch count as the final WHU runs (9 iterations per epoch -> 5,400 iterations; PLAN 11-25 16:40)
CK=$W/confirm_ckpt; mkdir -p "$CK"
df -h "$W" | tail -1
mkcfg(){ # $1 backbone(r50|r50abs|t) $2 dataset $3 epochs -> prints config path
  local C=configs/exp/whu_$1_$2_$3.yaml
  sed -E "s#^(\s*dataset:\s*).*#\1\"$2\"\n  use_hf: False\n  data_path: \"$OUT\"#" configs/exp/BTC-T.yaml > "$C"
  sed -i -E "s/^(\s*epochs:\s*)[0-9]+/\1$3/; s/^(vis_path:\s*)True/\1False/" "$C"
  if [ "$1" = r50abs ]; then   # ResNet-50 + BTC's built-in |f1 - f2| difference module instead of f1 - f2
    sed -i -E "s/^config_tag:\s*BTC-T/config_tag: BTC-R50ABS/; s#^(\s*model_name:\s*).*#\1microsoft/resnet-50#; s#models\.modules\.simple_diff\.SubDiff\b#models.modules.simple_diff.SubAbsDiff#" "$C"
    grep -q "microsoft/resnet-50" "$C" && grep -q "config_tag: BTC-R50ABS" "$C" && grep -q "simple_diff.SubAbsDiff" "$C" && ! grep -q "simple_diff.SubDiff\b" "$C" || return 1
  elif [ "$1" = r50 ]; then
    sed -i -E "s/^config_tag:\s*BTC-T/config_tag: BTC-R50/; s#^(\s*model_name:\s*).*#\1microsoft/resnet-50#" "$C"
    grep -q "microsoft/resnet-50" "$C" && grep -q "config_tag: BTC-R50" "$C" || return 1
  else
    grep -q "config_tag: BTC-T" "$C" && grep -q "swin-tiny" "$C" || return 1
  fi
  echo "$C"
}
dr5(){ # $1 csv $2 tag $3 backbone $4 dataset $5 epochs $6 seed $7 parts(full|nofp) $8 lambda_u ; uses MEASF, MEAS, SAVE, SAVEDIR, TCFG, TCKPT
  local R=$1 TAG=$2 CFG
  if [ -f "$R" ] && grep -q "^$TAG," "$R"; then echo "skip $TAG (done)"; return 0; fi
  CFG=$(mkcfg "$3" "$4" "$5") || fail "cfg-$TAG"
  echo "---- $(date '+%F %T') $TAG: $3 $4, seed $6, $5 epochs, unimatch_diag5.py parts $7, lambda_u $8, tau 0.95, cutmix 0.5, save [${SAVE:-}], teacher [${TCKPT:-}]"
  echo "RUNNING $TAG $(date '+%F %T')" > "$LOG/$STAGE.status"
  DIAG_METHOD=um DIAG_UM_PARTS=$7 DIAG_MEAS_OUT="$MEASF" DIAG_MEAS_EPOCHS="${MEAS:-25,100,200,300,400,500,600}" \
  DIAG5_SAVE_EPOCHS="${SAVE:-}" DIAG5_SAVE_DIR="${SAVEDIR:-$CK}" DIAG5_TEACHER_CFG="${TCFG:-}" DIAG5_TEACHER_CKPT="${TCKPT:-}" \
  python unimatch_diag5.py --config "$CFG" --seed "$6" --tag "$TAG" --unl_root "$OUT/full/whu/train" \
    --lambda_u $8 --tau 0.95 --cutmix_p 0.5 --state_dir "$STATE/$TAG" --state_every "$KSTATE" --log_every 25 \
    --results_csv "$R" || return 1
  grep -q "^$TAG," "$R" || return 1
}
prb(){ # $1 probe tag $2 backbone $3 dataset $4 epochs(config only) $5 ckpts $6 targets $7 match-iou $8 expected ; uses POUT, K, PSEEDS
  local CFG
  if [ -f "$POUT" ] && grep -q "\"type\": \"probe_done\", \"probe\": \"$1\"" "$POUT"; then echo "skip probe $1 (done)"; return 0; fi
  CFG=$(mkcfg "$2" "$3" "$4") || fail "cfg-$1"
  echo "---- $(date '+%F %T') probe $1: $2, ckpts [$5], targets [$6], match [$7], expect [$8], K ${K:-50}, seeds ${PSEEDS:-0,1,2}"
  echo "RUNNING probe $1 $(date '+%F %T')" > "$LOG/$STAGE.status"
  DIAG5_MODE=probe DIAG5_CKPTS="$5" DIAG5_PROBE_TARGETS="$6" DIAG5_MATCH_IOU="$7" DIAG5_EXPECT="$8" DIAG5_PROBE_OUT="$POUT" \
  DIAG5_K="${K:-50}" DIAG5_SEEDS="${PSEEDS:-0,1,2}" DIAG_MEAS_OUT=/dev/null \
  python unimatch_diag5.py --config "$CFG" --seed 42 --tag "$1" || return 1
  grep -q "\"type\": \"probe_done\", \"probe\": \"$1\"" "$POUT" || return 1
}
run(){ # $1 csv $2 tag $3 backbone(r50|r50abs|t) $4 dataset $5 epochs $6 seed $7 method(sup|fm|um) : production scripts, as whu_run.sh
  local R=$1 TAG=$2 CFG SCRIPT LAM TAU
  if [ -f "$R" ] && grep -q "^$TAG," "$R"; then echo "skip $TAG (done)"; return 0; fi
  CFG=$(mkcfg "$3" "$4" "$5") || fail "cfg-$TAG"
  case $7 in sup) SCRIPT=semi_train.py; LAM=0.0; TAU=0.99;; fm) SCRIPT=semi_train.py; LAM=1.0; TAU=0.99;; um) SCRIPT=unimatch_train.py; LAM=1.0; TAU=0.95;; esac
  echo "---- $(date '+%F %T') $TAG: $3 $4, seed $6, $5 epochs x $IPE iterations, $SCRIPT, lambda_u $LAM, tau $TAU, cutmix 0.5"
  echo "RUNNING $TAG $(date '+%F %T')" > "$LOG/$STAGE.status"
  python $SCRIPT --config "$CFG" --seed "$6" --tag "$TAG" --unl_root "$OUT/full/whu/train" \
    --lambda_u $LAM --tau $TAU --cutmix_p 0.5 --state_dir "$STATE/$TAG" --state_every "$KSTATE" --log_every 25 \
    --results_csv "$R" || return 1
  grep -q "^$TAG," "$R" || return 1
}

# ------------------------------------------------------------------ smoke (validation split, not results)
if [ ! -f "$LOG/confirm_smoke.ok" ]; then
  run "$SMK" whu_cfsmoke_r50abs_sup r50abs whu_semi5_pilot 3 42 sup || fail smoke-sup
  run "$SMK" whu_cfsmoke_r50abs_um r50abs whu_semi5_pilot 3 42 um || fail smoke-um
  grep -h "simple_diff" configs/exp/whu_r50abs_whu_semi5_pilot_3.yaml
  echo "==== smoke done (not results)"; cat "$SMK"; touch "$LOG/confirm_smoke.ok"
fi
# ------------------------------------------------------------------ main (TEST split)
MEASF=$LOG/confirm_measure.jsonl; SAVEDIR=$CK
TC=$(mkcfg t whu_semi5 $EP) || fail tcfg
for SEED in 42 43 44; do
  run "$RES" whu_r50abs_sup_r5_s$SEED r50abs whu_semi5 $EP $SEED sup || fail "abs-sup-$SEED"
  run "$RES" whu_r50abs_um_r5_s$SEED r50abs whu_semi5 $EP $SEED um || fail "abs-um-$SEED"
  SAVE=600 dr5 "$RES" whu_t_teacher_r5_s$SEED t whu_semi5 $EP $SEED full 0.0 || fail "teacher-$SEED"
  TCFG=$PWD/$TC TCKPT=$CK/whu_t_teacher_r5_s${SEED}_e600.pt dr5 "$RES" whu_r50_tch_r5_s$SEED r50 whu_semi5 $EP $SEED full 1.0 || fail "tch-$SEED"
done
for SEED in 42 43 44; do run "$RES" whu_r50abs_fm_r5_s$SEED r50abs whu_semi5 $EP $SEED fm || fail "abs-fm-$SEED"; done
echo "==== $(date) WHU $STAGE done"; cat "$RES"
echo "DONE $(date '+%F %T')" > "$LOG/$STAGE.status"
