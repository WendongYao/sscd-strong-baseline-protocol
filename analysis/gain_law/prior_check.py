"""PLAN_CN.md 2026-12-10 11:20: independent re-count of the labelled subsets' change pixels (read-only, CPU).
Written fresh (not priors.py). For each <dataset>_semi<r> folder that training actually read, checks that its train/label
file names equal the authoritative split list (SemiCD-VL splits for LEVIR/WHU, cdd/splits for CDD), records the label
value set, and counts change pixels two ways (> 0 and > 127), pixel-weighted, plus the share of pairs with any change."""
import os, sys, json
import numpy as np
from PIL import Image
root, splits, cdd_splits, out = sys.argv[1:5]
def want(d, r):
    if d == "cdd": f = os.path.join(cdd_splits, f"{r}_labeled.txt")
    elif r == "full": f = os.path.join(splits, d, "train.txt")
    else: f = os.path.join(splits, d, f"{r}%", "labeled.txt")
    return sorted(l.strip() for l in open(f) if l.strip())
res = {}
for d in ("levir", "whu", "cdd"):
    for r in (5, 10, 20, 40, "full"):
        name = f"full/{d}" if r == "full" else f"{d}_semi{r}"
        ld = os.path.join(root, name, "train", "label")
        if not os.path.isdir(ld): print("missing", ld, flush=True); continue
        fs = sorted(os.listdir(ld))
        try: w = want(d, r); same = (fs == w) if d != "cdd" or r != "full" else None
        except FileNotFoundError: w, same = None, None
        vals, pos0, pos127, tot, anych = set(), 0, 0, 0, 0
        for f in fs:
            y = np.asarray(Image.open(os.path.join(ld, f)))
            if y.ndim == 3: y = y[..., 0]
            if len(vals) < 10: vals |= set(np.unique(y).tolist())
            p0, p1 = int((y > 0).sum()), int((y > 127).sum())
            pos0 += p0; pos127 += p1; tot += y.size; anych += p1 > 0
        res[name] = dict(n=len(fs), names_match_split_list=same, n_in_split_list=(len(w) if w else None),
                         label_values=sorted(vals)[:10], frac_gt0=round(pos0 / tot, 5), frac_gt127=round(pos127 / tot, 5),
                         pairs_with_change=round(anych / len(fs), 4), changed_pixels_in_patches=round(pos127 / 65536, 1))
        print(name, res[name], flush=True)
json.dump(res, open(out, "w"), indent=1)
print("DONE", flush=True)
