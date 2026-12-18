"""Do SemiCD-VL's pre-generated change pseudo-labels line up with OUR patches? (PLAN_CN.md 2026-11-29 16:55)

Reads the pseudo change maps straight from the zips (pseudo_labels/gen_cd_label/*.zip) and our ground-truth labels
(<data>/full/{levir,whu}/{train,val,test}/label), patch by patch under the same file name. Read-only, no training.
For each dataset: value histogram of the pseudo maps; pooled IoU / precision / recall of "pseudo change" against the
ground truth on all patches, and the same with deliberately wrong pairings as controls (random shuffle; for WHU also
the neighbouring grid tiles, index offsets +-1 / +-126 / +-125 / +-127 on the 126-column grid), so that a systematic
offset between SemiCD's and our WHU tiling would show up as a higher IoU at a non-zero offset.
"""
import io, os, random, sys, zipfile
import numpy as np
from PIL import Image

data = sys.argv[1]
Z = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pseudo_labels", "gen_cd_label")
ZIPS = {"levir": "levir-cd_instance_mask-iou_0.0_direct_abs_ignore_0.8.zip", "whu": "whu-cd_instance_mask-iou_0.0_direct_abs_ignore_0.8.zip"}


def gt_paths(ds):
    out = {}
    for split in ("train", "val", "test"):
        d = os.path.join(data, "full", ds, split, "label")
        for f in os.listdir(d):
            out[f] = os.path.join(d, f)
    return out


def load_gt(p):
    y = np.array(Image.open(p)); y = y[..., 0] if y.ndim == 3 else y
    return y > 127


def stats(pairs, pos_rule):
    tp = fp = fn = 0
    for pv, g in pairs:
        pos, ign = pos_rule(pv)
        keep = ~ign
        tp += int((pos & g & keep).sum()); fp += int((pos & ~g & keep).sum()); fn += int((~pos & g & keep).sum())
    return tp / max(tp + fp + fn, 1), tp / max(tp + fp, 1), tp / max(tp + fn, 1)


for ds, zn in ZIPS.items():
    zf = zipfile.ZipFile(os.path.join(Z, zn))
    ps = {os.path.basename(i.filename): i for i in zf.infolist() if not i.is_dir()}
    gt = gt_paths(ds)
    names = sorted(set(ps) & set(gt))
    print(f"==== {ds}: pseudo {len(ps)}, ours {len(gt)}, common names {len(names)}", flush=True)
    P = {n: np.array(Image.open(io.BytesIO(zf.read(ps[n])))) for n in names}
    G = {n: load_gt(gt[n]) for n in names}
    sh = {tuple(v.shape) for v in list(P.values())[:50]} | {tuple(v.shape) for v in list(G.values())[:50]}
    vals, cnt = np.unique(np.concatenate([P[n].ravel() for n in names[::20]]), return_counts=True)
    print("  shapes", sh, "| pseudo values (every 20th patch):", dict(zip(vals.tolist(), cnt.tolist())), flush=True)
    s = set(vals.tolist())
    if 1 in s:
        rule = lambda v: ((v[..., 0] if v.ndim == 3 else v) == 1, (v[..., 0] if v.ndim == 3 else v) == 255)
        print("  rule: change = value 1, ignore = value 255", flush=True)
    else:
        rule = lambda v: ((v[..., 0] if v.ndim == 3 else v) > 127, np.zeros(v.shape[:2], bool))
        print("  rule: change = value > 127, no ignore", flush=True)
    iou, pr, rc = stats([(P[n], G[n]) for n in names], rule)
    print(f"  SAME NAME      IoU {iou:.4f}  precision {pr:.4f}  recall {rc:.4f}", flush=True)
    sh_names = names[:]; random.Random(0).shuffle(sh_names)
    iou, pr, rc = stats([(P[a], G[b]) for a, b in zip(names, sh_names)], rule)
    print(f"  random pairing IoU {iou:.4f}  precision {pr:.4f}  recall {rc:.4f}", flush=True)
    if ds == "whu":
        idx = {n: int(n.split("_")[1].split(".")[0]) for n in names}
        byi = {v: k for k, v in idx.items()}
        for off in (1, -1, 126, -126, 125, -125, 127, -127):
            pairs = [(P[n], G[byi[idx[n] + off]]) for n in names if idx[n] + off in byi]
            iou, pr, rc = stats(pairs, rule)
            print(f"  offset {off:+4d}    IoU {iou:.4f}  precision {pr:.4f}  recall {rc:.4f}  ({len(pairs)} pairs)", flush=True)
print("done", flush=True)
