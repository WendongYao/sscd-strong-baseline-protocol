#!/usr/bin/env bash
# DINOv2 gate (PLAN_CN.md 2026-12-08 12:10): supervised only, whu_semi5_pilot (its test folder is the VALIDATION split; the
# WHU test split is not used), 600 epochs, last epoch, seed 42, signed difference, BTC recipe otherwise unchanged:
#   gate_dino_lr3e-5 / gate_dino_lr1e-4 / gate_dino_lr3e-4 : DINOv2-S (input 448), global base_lr as named
#   gate_dino_bb1e-5                                        : DINOv2-S, base_lr 1e-4, DINOv2 weights 1e-5
#   gate_r50_sup                                            : ResNet-50, BTC recipe (same-machine reference)
set -u
STAGE=dino_gate
BASE=/mnt/c/Users/Jupyter/Desktop/elsevier_multimodalSingleStep/route3_20261009/Exp_CD_20261120/dino
LOG=$BASE/logs; mkdir -p "$LOG"; RES=$LOG/gate_results.csv
exec 8>/tmp/dino_run.lock; flock -n 8 || { echo "a dino script is already running"; exit 0; }
exec > >(tee -a "$LOG/$STAGE.log") 2>&1
fail(){ echo "FAIL: $1"; echo "FAIL $1 $(date '+%F %T')" > "$LOG/$STAGE.status"; exit 1; }
echo "==== $(date) $STAGE start"
while pgrep -f "_train.py --config|_diag[0-9]*.py --config|diffmatch_fixmatch.py|unimatch.py --config|dino_launch.py" > /dev/null; do
  echo "WAITING $(date '+%F %T') (another training is running)" > "$LOG/$STAGE.status"; sleep 300
done
echo "RUNNING $(date '+%F %T')" > "$LOG/$STAGE.status"
export PATH=/usr/lib/wsl/lib:$PATH
source "$HOME/miniforge3/etc/profile.d/conda.sh" || fail conda-profile
conda activate btc_env || fail activate
WDIR=$BASE/weights/dinov2-small; export HF_HUB_OFFLINE=1
W=$HOME/work; OUT=$W/semicd_btc; STATE=$W/dino_state; mkdir -p "$STATE"
cd "$W/BTC-change-detection" || fail cd
cp "$BASE/../semi2/semi_train.py" ./semi_train.py || fail copy-semi-train
cp "$BASE/dinov2_pyramid.py" models/modules/dinov2_pyramid.py || fail copy-encoder
cp "$BASE/dino_launch.py" ./dino_launch.py || fail copy-launcher
sha256sum semi_train.py models/modules/dinov2_pyramid.py dino_launch.py
echo "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1  $WDIR/model.safetensors" | sha256sum -c || fail weights-hash
D=whu_semi5_pilot; [ -d "$OUT/$D/train/A" ] && [ -d "$OUT/$D/test/A" ] || fail no-pilot
N=$(ls "$OUT/$D/train/A" | wc -l); IPE=$(( (N + 31) / 32 )); EP=$(( (6000 + IPE - 1) / IPE )); KSTATE=$(( 600 / IPE ))
echo "$D: $N labelled pairs, test folder $(ls "$OUT/$D/test/A" | wc -l) pairs (validation split), $EP epochs"
cfg(){ # $1 tag $2 kind(dino|r50) $3 base_lr $4 backbone_lr|none
  local C=configs/exp/$1.yaml
  sed -E "s#^(\s*dataset:\s*).*#\1\"$D\"\n  use_hf: False\n  data_path: \"$OUT\"#" configs/exp/BTC-T.yaml > "$C"
  sed -i -E "s/^(\s*epochs:\s*)[0-9]+/\1$EP/; s/^(vis_path:\s*)True/\1False/; s/^(\s*base_lr:\s*).*/\1$3/" "$C"
  if [ "$2" = r50 ]; then
    sed -i -E "s/^config_tag:\s*BTC-T/config_tag: BTC-R50/; s#^(\s*model_name:\s*).*#\1microsoft/resnet-50#" "$C"
    grep -q "microsoft/resnet-50" "$C" || return 1
  else
    sed -i -E "s/^config_tag:\s*BTC-T/config_tag: BTC-DINOv2S/; s#^(\s*class_path:\s*)models\.modules\.hf_backbone\.HFBackbone#\1models.modules.dinov2_pyramid.DinoV2Pyramid#; s#^(\s*model_name:\s*).*#\1$WDIR#" "$C"
    sed -i -E "s#^(\s*)return_layers:.*#\1return_layers: [3, 6, 9, 12]\n\1input_size: 448#" "$C"
    [ "$4" = none ] || sed -i -E "s#^(\s*)input_size: 448#&\n\1backbone_lr: $4#" "$C"
    grep -q "DinoV2Pyramid" "$C" && grep -q "input_size: 448" "$C" || return 1
    [ "$4" = none ] || grep -q "backbone_lr: $4" "$C" || return 1
  fi
  grep -q "base_lr: $3" "$C" || return 1
  echo "$C"
}
run(){ # $1 tag $2 kind $3 base_lr $4 backbone_lr|none
  if [ -f "$RES" ] && grep -q "^$1," "$RES"; then echo "skip $1 (done)"; return 0; fi
  local C; C=$(cfg "$1" "$2" "$3" "$4") || fail "cfg-$1"
  echo "---- $(date '+%F %T') $1: $2, base_lr $3, backbone_lr $4, supervised, seed 42, $EP epochs, $D (test folder = validation)"
  echo "RUNNING $1 $(date '+%F %T')" > "$LOG/$STAGE.status"
  local L=""; [ "$2" = dino ] && L="dino_launch.py"
  python $L semi_train.py --config "$C" --seed 42 --tag "$1" --unl_root "$OUT/full/whu/train" \
    --lambda_u 0.0 --tau 0.99 --cutmix_p 0.5 --state_dir "$STATE/$1" --state_every "$KSTATE" --log_every 25 \
    --results_csv "$RES" || fail "$1"
  grep -q "^$1," "$RES" || fail "$1-no-result-line"
}
run gate_r50_sup r50 1.0e-4 none
run gate_dino_lr1e-4 dino 1.0e-4 none
run gate_dino_bb1e-5 dino 1.0e-4 1.0e-5
run gate_dino_lr3e-5 dino 3.0e-5 none
run gate_dino_lr3e-4 dino 3.0e-4 none
python "$BASE/dino_gate_readout.py" | tee "$LOG/gate_readout.txt"
echo "DONE $(date '+%F %T')" > "$LOG/$STAGE.status"
