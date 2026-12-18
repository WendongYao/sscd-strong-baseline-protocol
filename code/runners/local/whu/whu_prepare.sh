#!/usr/bin/env bash
# Fetch only the needed members of the official WHU-CD archive and rebuild WHU-CD-256 in BTC's format (CPU only).
set -u
BASE=/mnt/c/Users/Jupyter/Desktop/elsevier_multimodalSingleStep/route3_20261009/Exp_CD_20261120/whu
LOG=$BASE/logs; mkdir -p "$LOG"
exec > >(tee -a "$LOG/prepare.log") 2>&1
echo RUNNING > "$LOG/prepare.status"
echo "==== $(date) WHU prepare start"
source "$HOME/miniforge3/etc/profile.d/conda.sh" || { echo "FAIL conda" > "$LOG/prepare.status"; exit 1; }
conda activate btc_env || { echo "FAIL activate" > "$LOG/prepare.status"; exit 1; }
df -h "$HOME" | tail -1
if python -u "$BASE/whu_build.py" "$HOME/work/whu_raw" "$HOME/work/semicd_btc"; then
  du -sh "$HOME/work/whu_raw"; echo "==== $(date) WHU prepare done"; echo DONE > "$LOG/prepare.status"
else
  echo "==== $(date) WHU prepare FAILED"; echo FAIL > "$LOG/prepare.status"
fi
