#!/usr/bin/env bash
# Content manifest of the local WHU-CD build (for the Colab rebuild check, PLAN_CN.md 2026-11-29 16:30). Reads only.
set -u
LOG=/mnt/c/Users/Jupyter/Desktop/elsevier_multimodalSingleStep/route3_20261009/Exp_CD_20261120/whu/logs; exec > >(tee -a "$LOG/manifest.log") 2>&1
echo "==== $(date) WHU manifest (local)"
source "$HOME/miniforge3/etc/profile.d/conda.sh" && conda activate btc_env || { echo FAIL conda; exit 1; }
python -u /mnt/c/Users/Jupyter/Desktop/elsevier_multimodalSingleStep/route3_20261009/Exp_CD_20261120/whu/whu_manifest.py "$HOME/work/whu_raw" "$HOME/work/semicd_btc" "$LOG/whu_manifest_local.csv" && echo "DONE $(date)" || echo "FAIL $(date)"
