#!/usr/bin/env bash
# Regenerate the canonical numbers, tables and Fig. 1-5 from the result files (CPU only, under a minute).
set -euo pipefail
H="$(cd "$(dirname "$0")" && pwd)"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh 2>/dev/null || true
conda activate btc_env 2>/dev/null || true
cd "$H/../.."
mkdir -p analysis/paper/out
python analysis/paper/export_tables.py 2>&1 | tee analysis/paper/out/export.log
python analysis/paper/make_figures.py --pdf 2>&1 | grep -v Warning | tee -a analysis/paper/out/export.log
python analysis/paper/sync_tex_assets.py 2>&1 | tee -a analysis/paper/out/export.log
echo "done: analysis/paper/out (see checks.txt)" | tee -a analysis/paper/out/export.log
