#!/usr/bin/env bash
# Pauses whatever step-2 queue is running. Finished runs stay in the results file; the run in progress keeps its last saved state
# (written about every 10 minutes) and continues from there when the queue is started again.
BASE=/mnt/c/Users/Jupyter/Desktop/elsevier_multimodalSingleStep/route3_20261009/Exp_CD_20261120/semi2
LOG=$BASE/logs
pkill -f "semi2_run.sh"; sleep 1
pkill -f "semi_train.py --config"; sleep 4
pkill -9 -f "semi_train.py --config" 2>/dev/null
for S in "$LOG"/*.status; do grep -q "^RUNNING" "$S" 2>/dev/null && echo "PAUSED $(date '+%F %T') (was: $(cat "$S"))" > "$S"; done
echo "==== $(date) paused by semi2_stop.sh" >> "$LOG/pause.log"
/usr/lib/wsl/lib/nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> "$LOG/pause.log" 2>&1
