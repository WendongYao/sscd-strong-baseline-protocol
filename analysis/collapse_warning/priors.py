"""Changed-pixel share of each labelled training subset (the label-free prior a practitioner has). Read-only."""
import os, sys, json
import numpy as np
from PIL import Image
out = sys.argv[1]; res = {}
for name in [f"{d}_semi{r}" for d in ("levir", "whu", "cdd") for r in (5, 10, 20, 40)] + ["full/levir", "full/whu", "full/cdd"]:
    d = os.path.join(out, name, "train", "label")
    if not os.path.isdir(d): continue
    fs = sorted(os.listdir(d)); s = 0.0
    for f in fs:
        y = np.array(Image.open(os.path.join(d, f))); y = y[..., 0] if y.ndim == 3 else y; s += (y > 127).mean()
    res[name] = round(s / len(fs), 5); print(name, len(fs), res[name], flush=True)
json.dump(res, open(sys.argv[2], "w"), indent=1)
