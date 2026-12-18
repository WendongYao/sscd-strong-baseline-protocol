#!/usr/bin/env bash
# Unpack CDD (Lebedev et al. 2018, "Change Detection Dataset", seasonal real images), downloaded by the user from its Zenodo copy
# (record 13290067, CDD.zip 1.4 GB, md5 3b8960676844e9e8604c51aa6998dfcf) into ~/work/raw_cdd, verify md5, unzip,
# and log the folder layout and file counts. User agreed to the download (2026-11-29 16:33). No training.
set -u
B=/mnt/c/Users/Jupyter/Desktop/elsevier_multimodalSingleStep/route3_20261009/Exp_CD_20261120/cdd
LOG=$B/logs; exec > >(tee -a "$LOG/download.log") 2>&1
echo "==== $(date) CDD download"; echo "RUNNING $(date '+%F %T')" > "$LOG/download.status"
fail(){ echo "FAIL: $1"; echo "FAIL $1 $(date '+%F %T')" > "$LOG/download.status"; exit 1; }
D=$HOME/work/raw_cdd; mkdir -p "$D"; cd "$D" || fail cd
MD5=3b8960676844e9e8604c51aa6998dfcf
# The automatic Zenodo download was refused (HTTP 403, 11-29 16:37); the user downloads CDD.zip in the browser and puts it
# next to this script (Exp_CD_20261120\cdd\CDD.zip). Here it is only copied into WSL, checked and unpacked.
if [ ! -f CDD.zip ] || [ "$(md5sum CDD.zip | cut -d' ' -f1)" != "$MD5" ]; then
  [ -f "$B/CDD.zip" ] || fail "no $B/CDD.zip (download it from https://zenodo.org/records/13290067 first)"
  cp "$B/CDD.zip" CDD.zip || fail copy
fi
GOT=$(md5sum CDD.zip | cut -d' ' -f1); echo "md5 $GOT (expected $MD5)"; [ "$GOT" = "$MD5" ] || fail md5
ls -la CDD.zip
[ -f unzipped.ok ] || { python3 -c "import zipfile; zipfile.ZipFile('CDD.zip').extractall('CDD')" && touch unzipped.ok; } || fail unzip
echo "--- layout (directories, depth 5, with file counts)"
find CDD -maxdepth 5 -type d | sort | while read -r d; do echo "$(find "$d" -maxdepth 1 -type f | wc -l)  $d"; done
echo "--- sample files"; find CDD -type f | head -5
python3 - <<'P'
import os, glob
from PIL import Image
fs = sorted(glob.glob("CDD/**/*.*", recursive=True))
ims = [f for f in fs if f.lower().endswith((".jpg", ".png", ".tif", ".bmp"))][:6]
for f in ims:
    im = Image.open(f); print(f, im.size, im.mode)
P
du -sh CDD
echo "DONE $(date '+%F %T')" > "$LOG/download.status"; echo "==== $(date) CDD download done"
