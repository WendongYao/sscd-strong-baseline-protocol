#!/usr/bin/env bash
# Fetch the official SemiCD-VL code (github.com/likyoo/SemiCD-VL, Apache-2.0) into ~/work/SemiCD-VL and record its
# commit and split lists. User agreed to the download (2026-11-29 16:33). No training, no environment changes.
set -u
B=/mnt/c/Users/Jupyter/Desktop/elsevier_multimodalSingleStep/route3_20261009/Exp_CD_20261120/semicdvl
LOG=$B/logs; exec > >(tee -a "$LOG/fetch.log") 2>&1
echo "==== $(date) SemiCD-VL fetch"; echo "RUNNING $(date '+%F %T')" > "$LOG/fetch.status"
fail(){ echo "FAIL: $1"; echo "FAIL $1 $(date '+%F %T')" > "$LOG/fetch.status"; exit 1; }
cd "$HOME/work" || fail cd
[ -d SemiCD-VL/.git ] || git clone https://github.com/likyoo/SemiCD-VL.git || fail clone
cd SemiCD-VL && git log -1 --format='commit %H %cd' || fail log
echo "--- files"; git ls-files | head -80
echo "--- requirements.txt"; cat requirements.txt 2>/dev/null
echo "--- splits"; find splits -type f | sort | while read -r f; do echo "$(wc -l < "$f")  $f"; done
mkdir -p "$B/repo_copy"; cp -r splits experiments.py requirements.txt README.md "$B/repo_copy/" 2>/dev/null
for f in $(git ls-files | grep -E '^(configs|semicd|model|util|dataset)[^ ]*\.(py|yaml)$' | head -60); do mkdir -p "$B/repo_copy/$(dirname "$f")"; cp "$f" "$B/repo_copy/$f"; done
echo "DONE $(date '+%F %T')" > "$LOG/fetch.status"; echo "==== $(date) done"
