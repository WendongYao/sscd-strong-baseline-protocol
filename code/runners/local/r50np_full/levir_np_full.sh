#!/usr/bin/env bash
# LEVIR-CD 100% labels, ResNet-50 WITHOUT pretrained weights (random init, BTC encoder flag pretrained: False,
# config_tag BTC-R50NP), supervised only, BTC's full-data recipe (100 epochs x 222 iterations), seeds 42/43/44,
# last-epoch model, TEST split, run once (PLAN_CN.md 2026-11-28 12:30). Upper bound for the weakened-baseline control
# (colabcli/RESULT_R50NP_5_CN.md). Local machine. SMOKE_ONLY=1: one 1-epoch run (not a result), then stop.
# Resumable: finished runs are skipped; an interrupted run continues from its last saved state.
set -u
BASE=/mnt/c/Users/Jupyter/Desktop/elsevier_multimodalSingleStep/route3_20261009/Exp_CD_20261120/r50np_full
LOG=$BASE/logs; mkdir -p "$LOG"; RES=$LOG/results.csv; SMK=$LOG/smoke_results.csv
exec > >(tee -a "$LOG/run.log") 2>&1
fail(){ echo "FAIL: $1"; echo "FAIL $1 $(date '+%F %T')" > "$LOG/run.status"; exit 1; }
if pgrep -f "_train.py --config|_diag.py --config|_diag3.py --config|_diag5.py --config" > /dev/null; then echo "a training process is already running; not starting a second one"; exit 0; fi
echo "==== $(date) LEVIR R50NP full start (SMOKE_ONLY=${SMOKE_ONLY:-0})"
echo "RUNNING $(date '+%F %T')" > "$LOG/run.status"
export PATH=/usr/lib/wsl/lib:$PATH
source "$HOME/miniforge3/etc/profile.d/conda.sh" || fail conda-profile
conda activate btc_env || fail activate
W=$HOME/work; OUT=$W/semicd_btc; STATE=$W/semi2_state; mkdir -p "$STATE"
cd "$W/BTC-change-detection" || fail cd
cp "$BASE/../semi2/semi_train.py" ./semi_train.py || fail copy-semi-train
sha256sum semi_train.py
[ -d "$OUT/full/levir/train/A" ] || fail no-levir-full
N=$(ls "$OUT/full/levir/train/A" | wc -l); IPE=$(( N / 32 )); KSTATE=$(( 600 / IPE )); [ "$KSTATE" -ge 1 ] || KSTATE=1
echo "LEVIR full: $N labelled pairs, $IPE iterations per epoch; test $(ls "$OUT/full/levir/test/A" | wc -l)"
mk(){ # $1 epochs -> prints config path
  local C=configs/exp/r50npfull_full_levir_$1.yaml
  sed -E "s#^(\s*dataset:\s*).*#\1\"full/levir\"\n  use_hf: False\n  data_path: \"$OUT\"#" configs/exp/BTC-T.yaml > "$C"
  sed -i -E "s/^(\s*epochs:\s*)[0-9]+/\1$1/; s/^(vis_path:\s*)True/\1False/; s/^config_tag:\s*BTC-T/config_tag: BTC-R50NP/; s#^(\s*model_name:\s*).*#\1microsoft/resnet-50#" "$C"
  [ "$(grep -cE '^\s*pretrained:\s*True' "$C")" = 1 ] || return 1
  sed -i -E "s/^(\s*pretrained:\s*)True/\1False/" "$C"
  grep -q "microsoft/resnet-50" "$C" && grep -q "config_tag: BTC-R50NP" "$C" && grep -qE "^\s*pretrained:\s*False" "$C" || return 1
  echo "$C"
}
run1(){ # $1 csv $2 tag $3 epochs $4 seed
  local CFG
  if [ -f "$1" ] && grep -q "^$2," "$1"; then echo "skip $2 (done)"; return 0; fi
  CFG=$(mk "$3") || fail "cfg-$2"
  echo "---- $(date '+%F %T') $2: full/levir, seed $4, $3 epochs x $IPE iterations, supervised (lambda_u 0), $(grep -E '^\s*pretrained:' "$CFG" | xargs)"
  echo "RUNNING $2 $(date '+%F %T')" > "$LOG/run.status"
  python semi_train.py --config "$CFG" --seed "$4" --tag "$2" --unl_root "$OUT/full/levir/train" \
    --lambda_u 0 --tau 0.99 --cutmix_p 0.5 --state_dir "$STATE/$2" --state_every "$KSTATE" --log_every 5 \
    --results_csv "$1" || fail "$2"
  grep -q "^$2," "$1" || fail "$2-no-result-line"
}
if [ ! -f "$LOG/smoke.ok" ]; then
  run1 "$SMK" r50npfull_smoke 1 42
  echo "==== smoke done (not a result)"; cat "$SMK"
  touch "$LOG/smoke.ok"
fi
if [ "${SMOKE_ONLY:-0}" = 1 ]; then echo "SMOKE_DONE $(date '+%F %T')" > "$LOG/run.status"; exit 0; fi
for SEED in 42 43 44; do run1 "$RES" r50np_sup_full_s$SEED 100 $SEED; done
echo "==== $(date) LEVIR R50NP full done"; cat "$RES"
echo "DONE $(date '+%F %T')" > "$LOG/run.status"
