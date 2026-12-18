#!/usr/bin/env bash
# PLAN_CN.md 2026-12-11 13:40: build CLCD and GVLM in BTC's folder format with the 10% labelled split (seed 2026), then check the
# split lists against the hashes recorded when the same script was tried on the same files in the cloud workspace. No training.
set -u
B=/mnt/c/Users/Jupyter/Desktop/elsevier_multimodalSingleStep/route3_20261009/Exp_CD_20261120/newds
LOG=$B/logs; mkdir -p "$LOG"; exec > >(tee -a "$LOG/build.log") 2>&1
fail(){ echo "FAIL: $1"; echo "FAIL $1 $(date '+%F %T')" > "$LOG/build.status"; exit 1; }
echo "==== $(date) CLCD / GVLM build"; echo "RUNNING $(date '+%F %T')" > "$LOG/build.status"
grep -q "^DONE" "$LOG/download.status" 2>/dev/null || fail "download-not-done"
source "$HOME/miniforge3/etc/profile.d/conda.sh" && conda activate btc_env || fail conda
for N in clcd gvlm; do
  U=$(echo $N | tr a-z A-Z)
  python -u "$B/nd_build.py" $N "$HOME/work/raw_newds/$U/data" "$HOME/work/semicd_btc" "$B/splits/$N" || fail "build-$N"
done
cd "$B/splits" && sha256sum -c - <<'S' || fail split-hash
78a9319564d23ddca31ebd41ea4646722e63743918fe447d58a0dda6fe6c682a  clcd/10_labeled.txt
c40124d7e0b6414288414586a4f449a6b58ea4b38ba70b6396f0aa6ab72f7b50  gvlm/10_labeled.txt
S
du -sh "$HOME/work/clcd256" "$HOME/work/gvlm256"
echo "DONE $(date '+%F %T')" > "$LOG/build.status"; echo "==== $(date) build done"
