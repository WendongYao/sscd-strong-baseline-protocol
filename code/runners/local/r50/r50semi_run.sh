#!/usr/bin/env bash
# ResNet-50 semi-supervised paired comparison (hypothesis B, step 2c). Same machine, same script (semi_train.py) for both arms:
# BTC training recipe with an ImageNet-pretrained ResNet-50 encoder (microsoft/resnet-50); 5% labels; seeds 42/43/44;
# 6000 iterations (500 epochs); last-epoch model; TEST split; run once. Per seed: supervised (lambda_u 0) then
# semi-supervised (lambda_u 1, tau 0.99, CutMix 0.5 -- the step-2 setting, not re-tuned for ResNet-50).
# Resumable: finished runs are skipped; an interrupted run continues from its last saved state (about every 10 minutes).
set -u
BASE=/mnt/c/Users/Jupyter/Desktop/elsevier_multimodalSingleStep/route3_20261009/Exp_CD_20261120/r50
LOG=$BASE/logs; mkdir -p "$LOG"; RES=$LOG/semi_results.csv
exec > >(tee -a "$LOG/semi.log") 2>&1
fail(){ echo "FAIL: $1"; echo "FAIL $1 $(date '+%F %T')" > "$LOG/semi.status"; exit 1; }
if pgrep -f "semi_train.py --config" > /dev/null; then echo "a semi_train process is already running; not starting a second one"; exit 0; fi
echo "==== $(date) r50 semi queue start"
export PATH=/usr/lib/wsl/lib:$PATH
source "$HOME/miniforge3/etc/profile.d/conda.sh" || fail conda-profile
conda activate btc_env || fail activate
W=$HOME/work; OUT=$W/semicd_btc; STATE=$W/semi2_state; mkdir -p "$STATE"
cd "$W/BTC-change-detection" || fail cd
cp "$BASE/../semi2/semi_train.py" ./semi_train.py || fail copy-semi-train
sha256sum semi_train.py
DS=levir_semi5; EP=500
CFG=configs/exp/r50semi_${DS}_${EP}.yaml
sed -E "s#^(\s*dataset:\s*).*#\1\"$DS\"\n  use_hf: False\n  data_path: \"$OUT\"#" configs/exp/BTC-T.yaml > "$CFG"
sed -i -E "s/^(\s*epochs:\s*)[0-9]+/\1$EP/; s/^(vis_path:\s*)True/\1False/; s/^config_tag:\s*BTC-T/config_tag: BTC-R50/; s#^(\s*model_name:\s*).*#\1microsoft/resnet-50#" "$CFG"
grep -q "microsoft/resnet-50" "$CFG" && grep -q "config_tag: BTC-R50" "$CFG" || fail cfg-edit
N=$(ls "$OUT/$DS/train/A" | wc -l); IPE=$(( N / 32 )); KSTATE=$(( 600 / IPE ))
for SEED in 42 43 44; do
  for ARM in sup fm; do
    TAG=r50semi_${ARM}_r5_s${SEED}
    if [ -f "$RES" ] && grep -q "^$TAG," "$RES"; then echo "skip $TAG (done)"; continue; fi
    if [ $ARM = sup ]; then LAM=0; else LAM=1.0; fi
    echo "---- $(date '+%F %T') $TAG: $DS, seed $SEED, $EP epochs x $IPE iterations, lambda_u $LAM, tau 0.99, cutmix 0.5"
    echo "RUNNING $TAG $(date '+%F %T')" > "$LOG/semi.status"
    python semi_train.py --config "$CFG" --seed "$SEED" --tag "$TAG" --unl_root "$OUT/full/levir/train" \
      --lambda_u "$LAM" --tau 0.99 --cutmix_p 0.5 --state_dir "$STATE/$TAG" --state_every "$KSTATE" --log_every 25 \
      --results_csv "$RES" || fail "$TAG"
    grep -q "^$TAG," "$RES" || fail "$TAG-no-result-line"
  done
done
echo "==== $(date) r50 semi queue done"; cat "$RES"
echo "DONE $(date '+%F %T')" > "$LOG/semi.status"
