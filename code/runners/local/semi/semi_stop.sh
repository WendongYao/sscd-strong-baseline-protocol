#!/usr/bin/env bash
# Pauses the hypothesis-B final evaluation. Finished runs stay recorded in logs/final/results.csv; the run in progress is discarded.
BASE=/mnt/c/Users/Jupyter/Desktop/elsevier_multimodalSingleStep/route3_20261009/Exp_CD_20261120/semi
LOG=$BASE/logs
pkill -f "semi_final.sh"; pkill -f "semi_final_resume.sh"; sleep 1
pkill -f "train.py --config configs/exp/semi_final"; sleep 3
pkill -9 -f "train.py --config configs/exp/semi_final" 2>/dev/null
pkill -f "nvidia-smi --query-gpu=timestamp" 2>/dev/null
echo "PAUSED $(date)" > "$LOG/final.status"
echo "==== $(date) paused by semi_stop.sh; finished runs so far:" >> "$LOG/final.log"; cat "$LOG/final/results.csv" >> "$LOG/final.log"
/usr/lib/wsl/lib/nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> "$LOG/final.log" 2>&1
