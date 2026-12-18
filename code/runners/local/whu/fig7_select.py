"""Fig. 7 tile selection (PLAN 2026-12-13 13:40). Uses ground truth only, before any Fig. 7 training.
Usage: python fig7_select.py <test_dir with A/B/label> <out_dir>"""
import json, shutil, sys
from pathlib import Path
import numpy as np
from PIL import Image

test, out = Path(sys.argv[1]), Path(sys.argv[2])
sel_file = out / "selection.json"
if sel_file.exists():
    print("selection exists, unchanged:", sel_file.read_text()); sys.exit(0)
names = sorted(p.name for p in (test / "label").glob("*.png"))
frac = {}
for n in names:
    y = np.array(Image.open(test / "label" / n))
    frac[n] = float((y > 0).mean())
rng = np.random.default_rng(2026)
pos = [n for n in names if frac[n] >= 0.05]
zero = [n for n in names if frac[n] == 0.0]
pick_pos = sorted(rng.choice(pos, size=4, replace=False).tolist())
pick_zero = rng.choice(zero, size=1, replace=False).tolist()
sel = {"rule": "frac>=0.05: 4 tiles; frac==0: 1 tile; sorted names; default_rng(2026), without replacement",
       "n_test": len(names), "n_pos_pool": len(pos), "n_zero_pool": len(zero),
       "tiles": [{"name": n, "gt_frac": round(frac[n], 4)} for n in pick_pos + pick_zero]}
(out / "tiles").mkdir(parents=True, exist_ok=True)
for t in sel["tiles"]:
    for sub in ("A", "B", "label"):
        (out / "tiles" / sub).mkdir(exist_ok=True)
        shutil.copy2(test / sub / t["name"], out / "tiles" / sub / t["name"])
with open(out / "gt_frac_all.csv", "w") as f:
    f.write("tile,gt_frac\n" + "".join(f"{n},{frac[n]:.6f}\n" for n in names))
sel_file.write_text(json.dumps(sel, indent=1))
print(json.dumps(sel, indent=1))
