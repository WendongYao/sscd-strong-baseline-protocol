#!/usr/bin/env bash
# Step 2 smoke test (a few minutes, validation data only): does the semi-supervised script run, how fast, how much memory,
# and does stop-and-resume work. Nothing here is a result.
set -u
source /mnt/c/Users/Jupyter/Desktop/elsevier_multimodalSingleStep/route3_20261009/Exp_CD_20261120/semi2/semi2_common.sh
exec > >(tee "$LOG/smoke.log") 2>&1
echo RUNNING > "$LOG/smoke.status"
fail(){ echo "FAIL: $1"; echo "FAIL $1" > "$LOG/smoke.status"; exit 1; }
echo "==== $(date) smoke start"
python - <<'PY'
import torch, lightning, albumentations, torchmetrics
print("torch", torch.__version__, "| lightning", lightning.__version__, "| albumentations", albumentations.__version__, "| torchmetrics", torchmetrics.__version__)
PY
df -h "$HOME" | tail -1; du -sh lightning_logs results 2>/dev/null
ls "$OUT"; ls "$OUT/full/levir/train/A" | wc -l
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
DS=levir_semi5_pilot
rm -rf "$STATE"/smoke_* results/42/BTC-T/smoke_*

echo; echo "---- A: semi-supervised, 8 epochs, killed after epoch 4, then resumed"
mkcfg $DS 96; echo "config $CFG: $EP epochs, $IPE iterations per epoch"
python semi_train.py --config "$CFG" --seed 42 --tag smoke_semi --unl_root "$OUT/full/levir/train" --lambda_u 1.0 --tau 0.95 \
  --state_dir "$STATE/smoke_semi" --state_every 2 --crash_after 4
RC=$?; echo "first session exit code $RC (75 expected)"; [ $RC -eq 75 ] || fail "smoke-semi-first-session rc=$RC"
[ -f "$STATE/smoke_semi/state.ckpt" ] || fail "no-state-file"; ls -la "$STATE/smoke_semi"; cat "$STATE/smoke_semi/heartbeat.json"; echo
python semi_train.py --config "$CFG" --seed 42 --tag smoke_semi --unl_root "$OUT/full/levir/train" --lambda_u 1.0 --tau 0.95 \
  --state_dir "$STATE/smoke_semi" --state_every 2 --results_csv "$LOG/smoke_results.csv" || fail smoke-semi-resume
[ -f "$STATE/smoke_semi/DONE" ] || fail "no-done-marker"

echo; echo "---- B: lambda_u = 0 through the same script, 8 epochs"
python semi_train.py --config "$CFG" --seed 42 --tag smoke_sup --lambda_u 0 --state_dir "$STATE/smoke_sup" --results_csv "$LOG/smoke_results.csv" || fail smoke-sup

echo; echo "---- C: BTC's own train.py, same 8 epochs (speed reference)"
rm -rf results/42/BTC-T/smoke_ref_*
T0=$(date +%s); python train.py --config "$CFG" --seed 42 --tag smoke_ref > "$LOG/smoke_ref.log" 2>&1 || fail smoke-ref
echo "reference seconds (training + test, incl. start-up): $(( $(date +%s) - T0 ))"; tr '\r' '\n' < "$LOG/smoke_ref.log" | grep -a "cIoU" | tail -2
echo; cat "$LOG/smoke_results.csv"
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
echo "==== $(date) smoke done"
echo DONE > "$LOG/smoke.status"
