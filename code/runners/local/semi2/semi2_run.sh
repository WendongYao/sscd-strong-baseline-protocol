#!/usr/bin/env bash
# Step 2 queue runner. Usage: semi2_run.sh <queue-name>   (reads queue_<name>.txt, writes logs/<name>_results.csv)
# Queue line: TAG DATASET SEED ITERATIONS LAMBDA_U TAU CUTMIX_P     (# = comment)
# Safe to start at any time: finished runs are skipped, an interrupted run continues from its last saved state.
set -u
source /mnt/c/Users/Jupyter/Desktop/elsevier_multimodalSingleStep/route3_20261009/Exp_CD_20261120/semi2/semi2_common.sh
Q=${1:-val}; QUEUE=$BASE/queue_$Q.txt; RES=$LOG/${Q}_results.csv
exec > >(tee -a "$LOG/$Q.log") 2>&1
fail(){ echo "FAIL: $1"; echo "FAIL $1 $(date '+%F %T')" > "$LOG/$Q.status"; exit 1; }
[ -f "$QUEUE" ] || fail "no-queue-file"
if pgrep -f "semi_train.py --config" > /dev/null; then echo "a training process is already running; not starting a second one"; exit 0; fi
echo "==== $(date) queue $Q start"
while true; do
  LINE=""
  while read -r TAG REST; do
    case "$TAG" in ""|\#*) continue;; esac
    if [ -f "$RES" ] && grep -q "^$TAG," "$RES"; then continue; fi
    LINE="$TAG $REST"; break
  done < "$QUEUE"
  [ -z "$LINE" ] && break
  read -r TAG DS SEED ITERS LAM TAU CUT <<< "$LINE"
  mkcfg "$DS" "$ITERS"
  echo "---- $(date '+%F %T') $TAG: dataset $DS, seed $SEED, $EP epochs x $IPE iterations, lambda_u $LAM, tau $TAU, cutmix $CUT, state every $KSTATE epochs"
  echo "RUNNING $TAG $(date '+%F %T')" > "$LOG/$Q.status"
  python semi_train.py --config "$CFG" --seed "$SEED" --tag "$TAG" --unl_root "$OUT/full/levir/train" \
    --lambda_u "$LAM" --tau "$TAU" --cutmix_p "$CUT" --state_dir "$STATE/$TAG" --state_every "$KSTATE" --log_every 10 \
    --results_csv "$RES" || fail "$TAG"
  grep -q "^$TAG," "$RES" || fail "$TAG-no-result-line"
done
echo "==== $(date) queue $Q done"; cat "$RES"
echo "DONE $(date '+%F %T')" > "$LOG/$Q.status"
