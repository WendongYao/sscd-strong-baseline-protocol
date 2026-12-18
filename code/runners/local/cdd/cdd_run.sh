#!/usr/bin/env bash
# CDD, ResNet-50 + BTC recipe (PLAN_CN.md 2026-11-30 18:20): smoke check (validation split, 3 epochs per method, not
# results); then cdd_semi5 and cdd_semi10 (TEST split), seeds 42/43/44, per seed supervised -> FixMatch-style (tau 0.99)
# -> UniMatch-style (tau 0.95). (The 100% upper bound runs on Colab account 3, PLAN 2026-11-30 19:50.) 6000-iteration epoch
# rule, last-epoch model, run once. Production scripts semi_train.py / unimatch_train.py. Waits if another training is
# running (e.g. the WHU upper bound). Resumable: finished runs skipped; interrupted runs continue from the saved state.
set -u
STAGE=main
BASE=/mnt/c/Users/Jupyter/Desktop/elsevier_multimodalSingleStep/route3_20261009/Exp_CD_20261120/cdd
LOG=$BASE/logs; mkdir -p "$LOG"; RES=$LOG/${STAGE}_results.csv; SMK=$LOG/smoke_results.csv
exec 8>/tmp/cdd_run.lock; flock -n 8 || { echo "cdd_run.sh is already running"; exit 0; }
exec > >(tee -a "$LOG/$STAGE.log") 2>&1
fail(){ echo "FAIL: $1"; echo "FAIL $1 $(date '+%F %T')" > "$LOG/$STAGE.status"; exit 1; }
echo "==== $(date) CDD $STAGE start"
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
sha256sum semi_train.py unimatch_train.py
[ -f "$OUT/.cdd_ok" ] || fail no-cdd-data
mkcfg(){ # $1 dataset $2 epochs -> prints config path (ResNet-50)
  local C=configs/exp/cdd_r50_${1//\//_}_$2.yaml
  sed -E "s#^(\s*dataset:\s*).*#\1\"$1\"\n  use_hf: False\n  data_path: \"$OUT\"#" configs/exp/BTC-T.yaml > "$C"
  sed -i -E "s/^(\s*epochs:\s*)[0-9]+/\1$2/; s/^(vis_path:\s*)True/\1False/; s/^config_tag:\s*BTC-T/config_tag: BTC-R50/; s#^(\s*model_name:\s*).*#\1microsoft/resnet-50#" "$C"
  grep -q "microsoft/resnet-50" "$C" && grep -q "config_tag: BTC-R50" "$C" || return 1
  echo "$C"
}
run(){ # $1 csv $2 tag $3 dataset $4 epochs $5 seed $6 method(sup|fm|um) $7 state_every
  local CFG SCRIPT LAM TAU
  if [ -f "$1" ] && grep -q "^$2," "$1"; then echo "skip $2 (done)"; return 0; fi
  CFG=$(mkcfg "$3" "$4") || fail "cfg-$2"
  case $6 in sup) SCRIPT=semi_train.py; LAM=0.0; TAU=0.99;; fm) SCRIPT=semi_train.py; LAM=1.0; TAU=0.99;; um) SCRIPT=unimatch_train.py; LAM=1.0; TAU=0.95;; esac
  echo "---- $(date '+%F %T') $2: $3, seed $5, $4 epochs, $SCRIPT, lambda_u $LAM, tau $TAU, cutmix 0.5"
  echo "RUNNING $2 $(date '+%F %T')" > "$LOG/$STAGE.status"
  python $SCRIPT --config "$CFG" --seed "$5" --tag "$2" --unl_root "$OUT/full/cdd/train" \
    --lambda_u $LAM --tau $TAU --cutmix_p 0.5 --state_dir "$STATE/$2" --state_every "$7" --log_every 25 \
    --results_csv "$1" || fail "$2"
  grep -q "^$2," "$1" || fail "$2-no-result-line"
}
ep(){ local N; N=$(ls "$OUT/$1/train/A" | wc -l); local I=$(( (N + 31) / 32 )); echo "$(( (6000 + I - 1) / I )) $(( 600 / (N / 32) ))"; }
if [ ! -f "$LOG/smoke.ok" ]; then
  for M in sup fm um; do run "$SMK" cdd_smoke_r50_$M cdd_semi5_pilot 3 42 $M 100; done
  echo "==== smoke done (not results)"; cat "$SMK"; touch "$LOG/smoke.ok"
fi
for R in 5 10; do
  read EP KS < <(ep cdd_semi$R); echo "cdd_semi$R: $EP epochs, state every $KS"
  for SEED in 42 43 44; do for M in sup fm um; do run "$RES" cdd_r50_${M}_r${R}_s$SEED cdd_semi$R $EP $SEED $M $KS; done; done
done
# the 100% upper bound runs on Colab account 3 (colabcli3/job_cdd_full.py; PLAN 2026-11-30 19:50), not here
echo "==== $(date) CDD $STAGE done"; cat "$RES"
echo "DONE $(date '+%F %T')" > "$LOG/$STAGE.status"
