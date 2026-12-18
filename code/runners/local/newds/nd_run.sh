#!/usr/bin/env bash
# PLAN_CN.md 2026-12-11 13:40: CLCD and GVLM, ResNet-50 + BTC recipe, local RTX 3090 Ti, btc_env (same as LEVIR 5% / WHU 5% / CDD).
# Smoke check first (validation split, 3 epochs per method and dataset; not results). Then per dataset: <ds>_semi10, seeds
# 42/43/44, per seed supervised -> FixMatch-style (tau 0.99) -> UniMatch-style (tau 0.95), 6000-iteration epoch rule; then
# the 100% upper bound (full/<ds>, 100 epochs, supervised, seeds 42/43/44). Last-epoch model, TEST split, run once.
# Production scripts semi_train.py / unimatch_train.py. Waits if another training is running. Resumable.
set -u
STAGE=main
B=/mnt/c/Users/Jupyter/Desktop/elsevier_multimodalSingleStep/route3_20261009/Exp_CD_20261120/newds
LOG=$B/logs; mkdir -p "$LOG"; RES=$LOG/main_results.csv; RESF=$LOG/full_results.csv; SMK=$LOG/smoke_results.csv
exec 8>/tmp/nd_run.lock; flock -n 8 || { echo "nd_run.sh is already running"; exit 0; }
exec > >(tee -a "$LOG/$STAGE.log") 2>&1
fail(){ echo "FAIL: $1"; echo "FAIL $1 $(date '+%F %T')" > "$LOG/$STAGE.status"; exit 1; }
echo "==== $(date) CLCD / GVLM $STAGE start"
grep -q "^DONE" "$LOG/build.status" 2>/dev/null || fail "build-not-done"
while pgrep -f "_train.py --config|_diag[0-9]*.py --config|diffmatch_fixmatch.py|unimatch.py --config" > /dev/null; do
  echo "WAITING $(date '+%F %T') (another training is running)" > "$LOG/$STAGE.status"; sleep 300
done
echo "RUNNING $(date '+%F %T')" > "$LOG/$STAGE.status"
export PATH=/usr/lib/wsl/lib:$PATH
source "$HOME/miniforge3/etc/profile.d/conda.sh" || fail conda-profile
conda activate btc_env || fail activate
W=$HOME/work; OUT=$W/semicd_btc; STATE=$W/semi2_state; mkdir -p "$STATE"
cd "$W/BTC-change-detection" || fail cd
cp "$B/../semi2/semi_train.py" ./semi_train.py || fail copy-semi-train
cp "$B/../unimatch/unimatch_train.py" ./unimatch_train.py || fail copy-unimatch
sha256sum semi_train.py unimatch_train.py
mkcfg(){ # $1 dataset $2 epochs -> prints config path (ResNet-50), as cdd_run.sh
  local C=configs/exp/nd_r50_${1//\//_}_$2.yaml
  sed -E "s#^(\s*dataset:\s*).*#\1\"$1\"\n  use_hf: False\n  data_path: \"$OUT\"#" configs/exp/BTC-T.yaml > "$C"
  sed -i -E "s/^(\s*epochs:\s*)[0-9]+/\1$2/; s/^(vis_path:\s*)True/\1False/; s/^config_tag:\s*BTC-T/config_tag: BTC-R50/; s#^(\s*model_name:\s*).*#\1microsoft/resnet-50#" "$C"
  grep -q "microsoft/resnet-50" "$C" && grep -q "config_tag: BTC-R50" "$C" || return 1
  echo "$C"
}
run(){ # $1 csv $2 tag $3 dataset $4 epochs $5 seed $6 method(sup|fm|um) $7 state_every $8 pool
  local CFG SCRIPT LAM TAU
  if [ -f "$1" ] && grep -q "^$2," "$1"; then echo "skip $2 (done)"; return 0; fi
  CFG=$(mkcfg "$3" "$4") || fail "cfg-$2"
  case $6 in sup) SCRIPT=semi_train.py; LAM=0.0; TAU=0.99;; fm) SCRIPT=semi_train.py; LAM=1.0; TAU=0.99;; um) SCRIPT=unimatch_train.py; LAM=1.0; TAU=0.95;; esac
  echo "---- $(date '+%F %T') $2: $3, seed $5, $4 epochs, $SCRIPT, lambda_u $LAM, tau $TAU, cutmix 0.5"
  echo "RUNNING $2 $(date '+%F %T')" > "$LOG/$STAGE.status"
  python $SCRIPT --config "$CFG" --seed "$5" --tag "$2" --unl_root "$OUT/full/$8/train"     --lambda_u $LAM --tau $TAU --cutmix_p 0.5 --state_dir "$STATE/$2" --state_every "$7" --log_every 25     --results_csv "$1" || fail "$2"
  grep -q "^$2," "$1" || fail "$2-no-result-line"
}
ep(){ local N; N=$(ls "$OUT/$1/train/A" | wc -l); local I=$(( (N + 31) / 32 )); local K=$(( 600 / (N / 32) )); [ "$K" -ge 1 ] || K=1; echo "$(( (6000 + I - 1) / I )) $K"; }
for N in clcd gvlm; do [ -f "$OUT/.${N}_ok" ] || fail "no-$N-data"; done
[ "$(ls "$OUT/clcd_semi10/train/A" | wc -l)" = 144 ] && [ "$(ls "$OUT/gvlm_semi10/train/A" | wc -l)" = 456 ] || fail labelled-counts
[ "$(ls "$OUT/full/clcd/train/A" | wc -l)" = 1440 ] && [ "$(ls "$OUT/full/gvlm/train/A" | wc -l)" = 4558 ] || fail full-counts
if [ ! -f "$LOG/smoke.ok" ]; then
  for N in clcd gvlm; do for M in sup fm um; do run "$SMK" ${N}_smoke_r50_$M ${N}_semi10_pilot 3 42 $M 100 $N; done; done
  echo "==== smoke done (not results)"; cat "$SMK"; touch "$LOG/smoke.ok"
fi
for N in clcd gvlm; do
  read EP KS < <(ep ${N}_semi10); echo "${N}_semi10: $EP epochs, state every $KS"
  for SEED in 42 43 44; do for M in sup fm um; do run "$RES" ${N}_r50_${M}_r10_s$SEED ${N}_semi10 $EP $SEED $M $KS $N; done; done
  read EPF KSF < <(ep full/$N); echo "full/$N: 100 epochs, state every $KSF"
  for SEED in 42 43 44; do run "$RESF" ${N}_r50_sup_full_s$SEED full/$N 100 $SEED sup $KSF $N; done
done
echo "==== $(date) CLCD / GVLM $STAGE done"; cat "$RES" "$RESF"
echo "DONE $(date '+%F %T')" > "$LOG/$STAGE.status"
