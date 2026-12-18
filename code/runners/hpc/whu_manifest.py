"""Content manifest of a WHU-CD build (whu_build.py), to check that two builds are identical.

Usage: whu_manifest.py <raw_dir> <out_dir> <manifest.csv>
Rows (kind,name,value): one per patch with the SHA-256 of its DECODED pixels (dtype, shape and bytes; independent of
PNG compression settings), one per split list file (SHA-256 of its text), one per BTC folder (number of entries and
SHA-256 of the sorted file names), and a final 'all' row = SHA-256 over all preceding rows.
"""
import hashlib
import os
import sys

import numpy as np
from PIL import Image

raw, out, dst = sys.argv[1], sys.argv[2], sys.argv[3]
rows = []
p256 = os.path.join(raw, "whu256")
for sub in ("A", "B", "label"):
    for f in sorted(os.listdir(os.path.join(p256, sub))):
        a = np.array(Image.open(os.path.join(p256, sub, f)))
        h = hashlib.sha256(f"{a.dtype}|{a.shape}|".encode() + a.tobytes()).hexdigest()
        rows.append(("patch", f"{sub}/{f}", h))
LD = os.path.join(raw, "lists", "whu")
for f in sorted(os.listdir(LD)):
    rows.append(("list", f, hashlib.sha256(open(os.path.join(LD, f), "rb").read().replace(b"\r\n", b"\n")).hexdigest()))
dirs = [f"whu_semi{r}" for r in (5, 10, 20, 40)] + ["whu_semi5_pilot", "full/whu"]
for d in dirs:
    for split in ("train", "val", "test"):
        for sub in ("A", "B", "label"):
            p = os.path.join(out, d, split, sub)
            names = sorted(os.listdir(p))
            rows.append(("dir", f"{d}/{split}/{sub}", f"{len(names)}:" + hashlib.sha256("\n".join(names).encode()).hexdigest()))
allh = hashlib.sha256("\n".join(",".join(r) for r in rows).encode()).hexdigest()
with open(dst, "w") as fo:
    fo.write("kind,name,value\n")
    for r in rows:
        fo.write(",".join(r) + "\n")
    fo.write(f"all,all,{allh}\n")
print(f"{len(rows)} rows, all = {allh}", flush=True)
