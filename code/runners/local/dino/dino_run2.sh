#!/usr/bin/env bash
# DINOv2 probe, second set (PLAN_CN.md 2026-12-08 12:10 gate PASSED; readings of 2026-12-07 14:30), DINOv2 weights at lr 1e-5.
# Based on dino_run.sh: WHU-CD 5%, BTC recipe with the encoder replaced by DINOv2 ViT-S/14
# (dinov2_pyramid.py), semi_train.py / unimatch_train.py unchanged (started through dino_launch.py), signed difference,
# 6000-iteration epoch rule, last-epoch model, TEST split, run once, seeds 42/43/44, per seed sup -> FixMatch (0.99) -> UniMatch (0.95).
#   dino_run.sh smoke : downloads facebook/dinov2-small (user consent 12-07 14:04), then on whu_semi5_pilot (test folder =
#                       VALIDATION split) 3 epochs per method for input_size 448, else 364, else 252: the first size at which all
#                       three methods run without running out of memory is used. Only memory and time are read, no metric.
#   dino_run.sh main  : the 9 runs on whu_semi5 with the chosen size. Resumable; finished runs are skipped.
set -u
MODE=main; STAGE=dino2_main
BASE=/mnt/c/Users/Jupyter/Desktop/elsevier_multimodalSingleStep/route3_20261009/Exp_CD_20261120/dino
LOG=$BASE/logs; mkdir -p "$LOG"; RES=$LOG/dino2_results.csv; SMK=$LOG/smoke_results.csv
BBLR=1.0e-5   # 12-08 gate (PLAN 12-08 12:10): DINOv2 weights at 1e-5, everything else at BTC base_lr 1e-4
exec 8>/tmp/dino_run.lock; flock -n 8 || { echo "dino_run.sh is already running"; exit 0; }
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
WDIR=$BASE/weights/dinov2-small   # facebook/dinov2-small, fetched on the Windows side 12-07 14:20 (WSL has no network under the UCD VPN)
export HF_HUB_OFFLINE=1
W=$HOME/work; OUT=$W/semicd_btc; STATE=$W/dino_state; mkdir -p "$STATE"
cd "$W/BTC-change-detection" || fail cd
cp "$BASE/../semi2/semi_train.py" ./semi_train.py || fail copy-semi-train
cp "$BASE/../unimatch/unimatch_train.py" ./unimatch_train.py || fail copy-unimatch
cp "$BASE/dinov2_pyramid.py" models/modules/dinov2_pyramid.py || fail copy-encoder
cp "$BASE/dino_launch.py" ./dino_launch.py || fail copy-launcher
sha256sum semi_train.py unimatch_train.py models/modules/dinov2_pyramid.py dino_launch.py
python -c "import torch, transformers, timm; print('torch', torch.__version__, 'transformers', transformers.__version__, 'timm', timm.__version__, torch.cuda.get_device_name(0))"
[ -d "$OUT/whu_semi5/train/A" ] && [ -d "$OUT/whu_semi5_pilot/train/A" ] && [ -d "$OUT/full/whu/train/A" ] || fail no-whu-data
N=$(ls "$OUT/whu_semi5/train/A" | wc -l); IPE=$(( (N + 31) / 32 )); EP=$(( (6000 + IPE - 1) / IPE )); KSTATE=$(( 600 / IPE ))
echo "WHU 5%: $N labelled pairs, $IPE iterations per epoch, $EP epochs"
mkcfg(){ # $1 dataset $2 epochs $3 input_size -> prints config path
  local C=configs/exp/dino2_$1_$2_$3.yaml
  sed -E "s#^(\s*dataset:\s*).*#\1\"$1\"\n  use_hf: False\n  data_path: \"$OUT\"#" configs/exp/BTC-T.yaml > "$C"
  sed -i -E "s/^(\s*epochs:\s*)[0-9]+/\1$2/; s/^(vis_path:\s*)True/\1False/; s/^config_tag:\s*BTC-T/config_tag: BTC-DINOv2S/" "$C"
  sed -i -E "s#^(\s*class_path:\s*)models\.modules\.hf_backbone\.HFBackbone#\1models.modules.dinov2_pyramid.DinoV2Pyramid#; s#^(\s*model_name:\s*).*#\1$WDIR#" "$C"
  sed -i -E "s#^(\s*)return_layers:.*#\1return_layers: [3, 6, 9, 12]\n\1input_size: $3\n\1backbone_lr: $BBLR#" "$C"
  grep -q "DinoV2Pyramid" "$C" && grep -q "$WDIR" "$C" && grep -q "input_size: $3" "$C" && grep -q "config_tag: BTC-DINOv2S" "$C" && grep -q "backbone_lr: $BBLR" "$C" || return 1
  echo "$C"
}
run(){ # $1 csv $2 tag $3 dataset $4 epochs $5 seed $6 method $7 input_size $8 state_every
  local CFG SCRIPT LAM TAU
  if [ -f "$1" ] && grep -q "^$2," "$1"; then echo "skip $2 (done)"; return 0; fi
  CFG=$(mkcfg "$3" "$4" "$7") || return 2
  case $6 in sup) SCRIPT=semi_train.py; LAM=0.0; TAU=0.99;; fm) SCRIPT=semi_train.py; LAM=1.0; TAU=0.99;; um) SCRIPT=unimatch_train.py; LAM=1.0; TAU=0.95;; esac
  echo "---- $(date '+%F %T') $2: $3, seed $5, $4 epochs, DINOv2-S input $7, backbone_lr $BBLR, $SCRIPT, lambda_u $LAM, tau $TAU, cutmix 0.5"
  echo "RUNNING $2 $(date '+%F %T')" > "$LOG/$STAGE.status"
  python dino_launch.py $SCRIPT --config "$CFG" --seed "$5" --tag "$2" --unl_root "$OUT/full/whu/train" \
    --lambda_u $LAM --tau $TAU --cutmix_p 0.5 --state_dir "$STATE/$2" --state_every "$8" --log_every 25 \
    --results_csv "$1" || return 1
  grep -q "^$2," "$1" || return 1
}
if [ "$MODE" = smoke ]; then
  echo "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1  $WDIR/model.safetensors" | sha256sum -c || fail weights-hash
  python -c "import sys; from transformers import Dinov2Model; m = Dinov2Model.from_pretrained(sys.argv[1]); print('weights ok', sum(p.numel() for p in m.parameters()))" "$WDIR" || fail weights
  CHOSEN=""
  for S in 448 364 252; do
    OK=1
    for M in sup fm um; do run "$SMK" dino_smoke_${S}_$M whu_semi5_pilot 3 42 $M $S 1 || { echo "input $S, $M: did not run (see above)"; OK=0; break; }; done
    if [ $OK = 1 ]; then CHOSEN=$S; break; fi
  done
  [ -n "$CHOSEN" ] || fail no-size-fits
  echo $CHOSEN > "$LOG/input_size.txt"
  echo "chosen input_size $CHOSEN (first size at which all three methods ran)"; cut -d, -f1,13,15 "$SMK"
  echo "DONE input_size=$CHOSEN $(date '+%F %T')" > "$LOG/$STAGE.status"; exit 0
fi
S=$(cat "$LOG/input_size.txt" 2>/dev/null) || fail no-smoke
for SEED in 42 43 44; do for M in sup fm um; do
  run "$RES" whu_dino2_${M}_r5_s$SEED whu_semi5 $EP $SEED $M $S $KSTATE || fail "whu_dino2_${M}_s$SEED"
done; done
echo "==== $(date) dino2 done"; cat "$RES"
echo "DONE $(date '+%F %T')" > "$LOG/$STAGE.status"
