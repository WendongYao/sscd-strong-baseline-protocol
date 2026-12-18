"""Build a Hugging Face (ericyu, as used by BTC) change-detection dataset in BTC's folder format with a 10% labelled split.
PLAN_CN.md 2026-12-11 13:40. Usage: nd_build.py <name: clcd|gvlm> <raw dir with train/val/test parquet> <out (BTC data root)> <splits dir>

- Official split kept (train / val / test, 256 x 256). Patch names <split>_<row index, 5 digits>.png in the parquet row order.
- Images A / B: decoded (JPEG in the release) and re-saved as PNG. Labels: single-channel; the value set is checked (must be a
  subset of {0, 255} or {0, 1}); binarised to 0 / 255.
- Labelled subset: one random permutation of the training names (numpy default_rng(2026)); 10% = the first round(0.1 N) names.
  Lists written to <splits dir> (published with the paper).
- BTC folders: <name>_semi10 (train = labelled subset, val, test), <name>_semi10_pilot (test folder = validation split; smoke
  checks only) and full/<name> (all training pairs: unlabelled pool and 100% upper bound). Symlinks to one patch store
  <out>/../<name>256.
"""
import glob, io, os, sys
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

name, raw, out, sd = sys.argv[1:5]
store = os.path.join(os.path.dirname(os.path.abspath(out)), f"{name}256")
ok = os.path.join(out, f".{name}_ok")
if os.path.exists(ok):
    print(f"{name} already built"); sys.exit(0)
for sub in ("A", "B", "label"):
    os.makedirs(os.path.join(store, sub), exist_ok=True)
names, vals, pos, tot = {}, set(), 0, 0
for split in ("train", "val", "test"):
    fs = glob.glob(os.path.join(raw, f"{split}-*.parquet")); assert len(fs) == 1, (split, fs)
    t = pq.read_table(fs[0]); assert t.schema.names[:3] == ["imageA", "imageB", "label"], t.schema.names
    names[split] = []
    for i, r in enumerate(t.to_pylist()):
        n = f"{split}_{i:05d}.png"
        for sub, k in (("A", "imageA"), ("B", "imageB")):
            im = Image.open(io.BytesIO(r[k]["bytes"])).convert("RGB")
            assert im.size == (256, 256), (split, i, im.size)
            im.save(os.path.join(store, sub, n))
        y = np.array(Image.open(io.BytesIO(r["label"]["bytes"])).convert("L"))
        assert y.shape == (256, 256), (split, i, y.shape)
        vals |= set(np.unique(y).tolist())
        yb = np.where(y > 0, 255, 0).astype(np.uint8)
        pos += int((yb > 0).sum()); tot += yb.size
        Image.fromarray(yb).save(os.path.join(store, "label", n))
        names[split].append(n)
    print(split, len(names[split]), flush=True)
print("label values in release:", sorted(vals), flush=True)
assert vals <= {0, 255} or vals <= {0, 1}, f"unexpected label values {sorted(vals)}"
print(f"changed-pixel share (all splits): {pos / tot:.4f}", flush=True)
os.makedirs(sd, exist_ok=True)
perm = np.random.default_rng(2026).permutation(len(names["train"]))
order = [names["train"][i] for i in perm]
k = int(round(0.10 * len(order)))
lab = order[:k]
for split in ("train", "val", "test"):
    open(os.path.join(sd, f"{split}.txt"), "w").write("\n".join(names[split]) + "\n")
open(os.path.join(sd, "10_labeled.txt"), "w").write("\n".join(lab) + "\n")


def build(dname, splits):
    for split, files in splits.items():
        for sub in ("A", "B", "label"):
            d = os.path.join(out, dname, split, sub); os.makedirs(d, exist_ok=True)
            for f in files:
                dst = os.path.join(d, f)
                if not os.path.lexists(dst):
                    os.symlink(os.path.join(store, sub, f), dst)
    print("built", dname, {s: len(v) for s, v in splits.items()}, flush=True)


build(f"{name}_semi10", {"train": lab, "val": names["val"], "test": names["test"]})
build(f"{name}_semi10_pilot", {"train": lab, "val": names["val"], "test": names["val"]})
build(os.path.join("full", name), {"train": names["train"], "val": names["val"], "test": names["test"]})
for lbl, fl in (("10% labelled", lab), ("full train", names["train"]), ("test", names["test"])):
    fr = np.mean([np.array(Image.open(os.path.join(store, "label", f))).mean() / 255 for f in fl])
    pairs = np.mean([np.array(Image.open(os.path.join(store, "label", f))).max() > 0 for f in fl])
    print(f"{lbl}: {len(fl)} pairs, changed-pixel share {fr:.4f}, pairs with change {pairs:.3f}", flush=True)
open(ok, "w").close()
print("done", flush=True)
