#!/usr/bin/env bash
# Build CDD in BTC format with the semi-supervised splits (PLAN_CN.md 2026-11-30 16:10). No training.
set -u
LOG=/mnt/c/Users/Jupyter/Desktop/elsevier_multimodalSingleStep/route3_20261009/Exp_CD_20261120/cdd/logs; exec > >(tee -a "$LOG/build.log") 2>&1
echo "==== $(date) CDD build"; echo "RUNNING $(date '+%F %T')" > "$LOG/build.status"
source "$HOME/miniforge3/etc/profile.d/conda.sh" && conda activate btc_env || { echo "FAIL conda" > "$LOG/build.status"; exit 1; }
if python -u /mnt/c/Users/Jupyter/Desktop/elsevier_multimodalSingleStep/route3_20261009/Exp_CD_20261120/cdd/cdd_build.py "$HOME/work/raw_cdd/CDD" "$HOME/work/semicd_btc" "/mnt/c/Users/Jupyter/Desktop/elsevier_multimodalSingleStep/route3_20261009/Exp_CD_20261120/cdd/splits"; then
  du -sh "$HOME/work/cdd256"; echo "DONE $(date '+%F %T')" > "$LOG/build.status"
else echo "FAIL $(date '+%F %T')" > "$LOG/build.status"; fi
