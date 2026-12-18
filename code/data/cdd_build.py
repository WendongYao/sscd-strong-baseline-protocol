"""Build CDD (Lebedev et al. 2018, seasonal real subset) in BTC's folder format with semi-supervised label splits.
PLAN_CN.md 2026-11-30 16:10. Usage: cdd_build.py <unzipped CDD dir> <out_dir (BTC data root)> <splits_dir>

- Official split kept: train 10,000 / val 2,998 / test 3,000 (256 x 256, JPEG). File names repeat across splits, so patches
  are renamed <split>_<name>.png.
- Images A / B: decoded JPEG re-saved as PNG (lossless from here on). Labels (OUT, single-channel JPEG): binarised as
  value > 127 -> 255, else 0; the share of label pixels in the JPEG-artefact band 32..223 is reported.
- Labelled subsets: one random permutation of the 10,000 training names (numpy default_rng(2026)); 5 / 10 / 20 / 40% =
  the first 500 / 1,000 / 2,000 / 4,000 names (nested). Lists written to <splits_dir> (published with the paper).
- BTC folders: cdd_semi{5,10,20,40} (train = labelled subset, val = val, test = test), cdd_semi5_pilot (test folder =
  validation split) and full/cdd (all 10,000 training patches; unlabelled pool and 100% upper bound). Symlinks to one
  patch store <out>/../cdd256.
"""
import os, sys
import numpy as np
from PIL import Image

src, out, sd = sys.argv[1], sys.argv[2], sys.argv[3]
base = os.path.join(src, "Real", "subset")
store = os.path.join(os.path.dirname(os.path.abspath(out)), "cdd256")
if os.path.exists(os.path.join(out, ".cdd_ok")):
    print("CDD already built"); sys.exit(0)
for sub in ("A", "B", "label"):
    os.makedirs(os.path.join(store, sub), exist_ok=True)
names, band, tot, pos = {}, 0, 0, 0
for split in ("train", "val", "test"):
    fs = sorted(os.listdir(os.path.join(base, split, "A")))
    assert fs == sorted(os.listdir(os.path.join(base, split, "B"))) == sorted(os.listdir(os.path.join(base, split, "OUT"))), split
    names[split] = []
    for f in fs:
        n = f"{split}_{os.path.splitext(f)[0]}.png"
        for sub, d in (("A", "A"), ("B", "B")):
            im = Image.open(os.path.join(base, split, d, f)).convert("RGB")
            assert im.size == (256, 256), (split, f, im.size)
            im.save(os.path.join(store, sub, n))
        y = np.array(Image.open(os.path.join(base, split, "OUT", f)).convert("L"))
        band += int(((y >= 32) & (y <= 223)).sum()); tot += y.size
        yb = np.where(y > 127, 255, 0).astype(np.uint8); pos += int((yb > 0).sum())
        Image.fromarray(yb).save(os.path.join(store, "label", n))
        names[split].append(n)
    print(split, len(names[split]), flush=True)
print(f"label pixels in JPEG band 32..223: {band / tot:.5f}; changed-pixel share after binarising: {pos / tot:.4f}", flush=True)
os.makedirs(sd, exist_ok=True)
perm = np.random.default_rng(2026).permutation(len(names["train"]))
train_sorted = names["train"]
order = [train_sorted[i] for i in perm]
for split in ("train", "val", "test"):
    open(os.path.join(sd, f"{split}.txt"), "w").write("\n".join(names[split]) + "\n")
subsets = {}
for r, k in ((5, 500), (10, 1000), (20, 2000), (40, 4000)):
    subsets[r] = order[:k]
    open(os.path.join(sd, f"{r}_labeled.txt"), "w").write("\n".join(subsets[r]) + "\n")
assert set(subsets[5]) < set(subsets[10]) < set(subsets[20]) < set(subsets[40])


def build(name, splits):
    for split, files in splits.items():
        for sub in ("A", "B", "label"):
            d = os.path.join(out, name, split, sub); os.makedirs(d, exist_ok=True)
            for f in files:
                dst = os.path.join(d, f)
                if not os.path.lexists(dst):
                    os.symlink(os.path.join(store, sub, f), dst)
    print("built", name, {k: len(v) for k, v in splits.items()}, flush=True)


for r in (5, 10, 20, 40):
    build(f"cdd_semi{r}", {"train": subsets[r], "val": names["val"], "test": names["test"]})
build("cdd_semi5_pilot", {"train": subsets[5], "val": names["val"], "test": names["val"]})
build(os.path.join("full", "cdd"), {"train": names["train"], "val": names["val"], "test": names["test"]})
for r in (5, 10, 20, 40):
    fr = np.mean([np.array(Image.open(os.path.join(store, "label", f))).mean() / 255 for f in subsets[r]])
    print(f"{r}% labelled: changed-pixel share {fr:.4f}", flush=True)
open(os.path.join(out, ".cdd_ok"), "w").close()
print("done", flush=True)
