"""Draw Fig. 7 from whu/fig7 (selection.json, tiles/, pred_*/, tiles_*.csv). Usage: python fig7_draw.py"""
import json
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.patches import Patch
from PIL import Image

D = Path(__file__).parent / "fig7"
sel = json.loads((D / "selection.json").read_text())
T = {m: pd.read_csv(D / f"tiles_{m}.csv", dtype={"tile": str}).set_index("tile") for m in ["sup", "fm", "um"]}
plt.rcParams.update({"font.size": 8, "savefig.dpi": 300, "savefig.bbox": "tight"})
cols = ["Time A", "Time B", "Ground truth", "Supervised", "FixMatch-style", "UniMatch-style\n(f1−f2)"]
FP, FN = np.array([228, 26, 28]), np.array([55, 126, 184])
def binmask(p):
    a = np.array(Image.open(p)) > 0
    return a[..., 0] if a.ndim == 3 else a
def overlay(pred, gt):
    o = np.zeros(gt.shape + (3,), np.uint8); o[pred & gt] = 255; o[pred & ~gt] = FP; o[~pred & gt] = FN
    return o
names = [t["name"] for t in sel["tiles"]]
fig, axes = plt.subplots(len(names), 6, figsize=(7.2, 6.45), gridspec_kw=dict(wspace=0.04, hspace=0.06))
for r, n in enumerate(names):
    gt = binmask(D / "tiles/label" / n)
    imgs = [np.array(Image.open(D / "tiles/A" / n).convert("RGB")), np.array(Image.open(D / "tiles/B" / n).convert("RGB")),
            np.repeat((gt * 255).astype(np.uint8)[..., None], 3, 2)] + [overlay(binmask(D / f"pred_{m}" / n), gt) for m in ["sup", "fm", "um"]]
    for c, im in enumerate(imgs):
        ax = axes[r, c]; ax.imshow(im, interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_visible(False)
        if r == 0: ax.set_title(cols[c], fontsize=8)
        if c >= 3:
            t = T[["sup", "fm", "um"][c - 3]].loc[n[:-4]]
            txt = f"FP {int(t.fp)} px" if gt.sum() == 0 else f"IoU {100 * t.iou:.1f}"
            ax.text(0.03, 0.03, txt, transform=ax.transAxes, fontsize=7, va="bottom", bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85))
    axes[r, 0].set_ylabel(f"tile {n[6:11]}\nchange {100 * sel['tiles'][r]['gt_frac']:.1f}%", fontsize=7)
fig.legend(handles=[Patch(fc="white", ec="0.5", label="correct change"), Patch(fc=FP / 255, label="false positive"),
                    Patch(fc=FN / 255, label="false negative"), Patch(fc="black", label="correct no-change")],
           loc="upper center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, 0.085), handlelength=1.2, columnspacing=1.2)
fig.savefig(D / "fig7_whu_qualitative.png")
