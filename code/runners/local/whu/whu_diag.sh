#!/usr/bin/env bash
# WHU-CD 5%, ResNet-50: diagnosis of the UniMatch-style collapse (PLAN_CN.md 2026-11-25 20:45). VALIDATION split only
# (whu_semi5_pilot, whose "test" folder is the validation split), seed 42, same recipe as the final runs (600 epochs x 9).
#   d1 UniMatch tau 0.95 (as in the final runs)   d2 UniMatch tau 0.99   d3 FixMatch tau 0.95
# Mechanism analysis only; it does not change any final result or reading.
# Resumable: finished runs are skipped; an interrupted run continues from its last saved state (about every 10 minutes).
set -u
STAGE=diag
BASE=/mnt/c/Users/Jupyter/Desktop/elsevier_multimodalSingleStep/route3_20261009/Exp_CD_20261120/whu
LOG=$BASE/logs; mkdir -p "$LOG"; RES=$LOG/${STAGE}_results.csv
exec > >(tee -a "$LOG/$STAGE.log") 2>&1
fail(){ echo "FAIL: $1"; echo "FAIL $1 $(date '+%F %T')" > "$LOG/$STAGE.status"; exit 1; }
if pgrep -f "_train.py --config" > /dev/null; then echo "a training process is already running; not starting a second one"; exit 0; fi
echo "==== $(date) WHU $STAGE start"
echo "RUNNING $(date '+%F %T')" > "$LOG/$STAGE.status"
export PATH=/usr/lib/wsl/lib:$PATH
source "$HOME/miniforge3/etc/profile.d/conda.sh" || fail conda-profile
conda activate btc_env || fail activate
W=$HOME/work; OUT=$W/semicd_btc; STATE=$W/semi2_state; mkdir -p "$STATE"
cd "$W/BTC-change-detection" || fail cd
cp "$BASE/../semi2/semi_train.py" ./semi_train.py || fail copy-semi-train
cp "$BASE/../unimatch/unimatch_train.py" ./unimatch_train.py || fail copy-unimatch
sha256sum semi_train.py unimatch_train.py
[ -f "$OUT/.whu_ok" ] || fail no-whu-data
N=$(ls "$OUT/whu_semi5/train/A" | wc -l); IPE=$(( (N + 31) / 32 )); EP=$(( (6000 + IPE - 1) / IPE )); KSTATE=$(( 600 / IPE ))
echo "WHU 5%: $N labelled pairs, $IPE iterations per epoch, $EP epochs ($(( EP * IPE )) iterations); unlabelled pool full/whu/train $(ls "$OUT/full/whu/train/A" | wc -l)"
EP=600   # same epoch count as the final WHU runs (9 iterations per epoch -> 5,400 iterations; PLAN 11-25 16:40)
mkcfg(){ # $1 backbone(r50|t) $2 dataset $3 epochs -> prints config path
  local C=configs/exp/whu_$1_$2_$3.yaml
  sed -E "s#^(\s*dataset:\s*).*#\1\"$2\"\n  use_hf: False\n  data_path: \"$OUT\"#" configs/exp/BTC-T.yaml > "$C"
  sed -i -E "s/^(\s*epochs:\s*)[0-9]+/\1$3/; s/^(vis_path:\s*)True/\1False/" "$C"
  if [ "$1" = r50 ]; then
    sed -i -E "s/^config_tag:\s*BTC-T/config_tag: BTC-R50/; s#^(\s*model_name:\s*).*#\1microsoft/resnet-50#" "$C"
    grep -q "microsoft/resnet-50" "$C" && grep -q "config_tag: BTC-R50" "$C" || return 1
  else
    grep -q "config_tag: BTC-T" "$C" && grep -q "swin-tiny" "$C" || return 1
  fi
  echo "$C"
}
run(){ # $1 csv $2 tag $3 backbone $4 dataset $5 epochs $6 seed $7 method(sup|fm|um) [$8 state_every]
  local R=$1 TAG=$2 CFG SCRIPT LAM TAU
  if [ -f "$R" ] && grep -q "^$TAG," "$R"; then echo "skip $TAG (done)"; return 0; fi
  CFG=$(mkcfg "$3" "$4" "$5") || fail "cfg-$TAG"
  case $7 in sup) SCRIPT=semi_train.py; LAM=0.0; TAU=0.99;; fm) SCRIPT=semi_train.py; LAM=1.0; TAU=0.99;; um) SCRIPT=unimatch_train.py; LAM=1.0; TAU=0.95;; esac
  TAU=${9:-$TAU}
  echo "---- $(date '+%F %T') $TAG: $3 $4, seed $6, $5 epochs x $IPE iterations, $SCRIPT, lambda_u $LAM, tau $TAU, cutmix 0.5"
  echo "RUNNING $TAG $(date '+%F %T')" > "$LOG/$STAGE.status"
  python $SCRIPT --config "$CFG" --seed "$6" --tag "$TAG" --unl_root "$OUT/full/whu/train" \
    --lambda_u $LAM --tau $TAU --cutmix_p 0.5 --state_dir "$STATE/$TAG" --state_every "${8:-$KSTATE}" --log_every 25 \
    --results_csv "$R"
}
run "$RES" whu_diag_r50_um_t95_s42 r50 whu_semi5_pilot $EP 42 um "" 0.95 || fail d1
run "$RES" whu_diag_r50_um_t99_s42 r50 whu_semi5_pilot $EP 42 um "" 0.99 || fail d2
run "$RES" whu_diag_r50_fm_t95_s42 r50 whu_semi5_pilot $EP 42 fm "" 0.95 || fail d3
echo "==== $(date) WHU $STAGE done"; cat "$RES"
echo "DONE $(date '+%F %T')" > "$LOG/$STAGE.status"
