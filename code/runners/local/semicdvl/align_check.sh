#!/usr/bin/env bash
# Read-only check that SemiCD-VL's pseudo change maps line up with our LEVIR / WHU patches (PLAN_CN.md 2026-11-29 16:55).
set -u
LOG=/mnt/c/Users/Jupyter/Desktop/elsevier_multimodalSingleStep/route3_20261009/Exp_CD_20261120/semicdvl/logs; exec > >(tee -a "$LOG/align_check.log") 2>&1
echo "==== $(date) align check"; echo "RUNNING $(date '+%F %T')" > "$LOG/align_check.status"
source "$HOME/miniforge3/etc/profile.d/conda.sh" && conda activate btc_env || { echo "FAIL conda" > "$LOG/align_check.status"; exit 1; }
if python -u /mnt/c/Users/Jupyter/Desktop/elsevier_multimodalSingleStep/route3_20261009/Exp_CD_20261120/semicdvl/align_check.py "$HOME/work/semicd_btc"; then echo "DONE $(date '+%F %T')" > "$LOG/align_check.status"; else echo "FAIL $(date '+%F %T')" > "$LOG/align_check.status"; fi
