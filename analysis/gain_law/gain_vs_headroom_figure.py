"""Exploratory figure (PLAN_CN.md 2026-12-10 11:20): FixMatch-style gain vs headroom and vs labelled change pixels.
Input: gain_by_setting.csv next to this script (one row per dataset x ratio x backbone; built from the raw per-seed CSVs).
Output: fm_gain_vs_headroom.png next to this script."""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
G = pd.read_csv(HERE / "gain_by_setting.csv")
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400,
                     "savefig.bbox": "tight"})
col = {"levir": "#1f77b4", "whu": "#d95f02", "cdd": "#7570b3"}; dsn = {"levir": "LEVIR-CD", "whu": "WHU-CD", "cdd": "CDD"}
mk = {"R50": "o", "Swin-T": "s", "R50-noPT": "^", "DINOv2-S": "D"}

def draw(ax, xcol):
    for _, r in G.iterrows():
        if pd.isna(r[xcol]): continue
        ax.errorbar(r[xcol], r.fm_gain, yerr=[[r.fm_gain - r.fm_gain_min], [r.fm_gain_max - r.fm_gain]], fmt=mk[r.backbone],
                    color=col[r.dataset], mfc=col[r.dataset] if r.backbone == "R50" else "white", ms=5, elinewidth=0.8, zorder=3)
    ax.axhline(0, color="0.6", lw=0.6, zorder=1)

fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0))
ax = axs[0]; draw(ax, "headroom"); xs = np.linspace(0, 30, 10)
for k in (0.25, 0.40):
    ax.plot(xs, k * xs, ls="--", lw=0.7, color="0.55", zorder=1)
    ax.text(29.5, k * 29.5, f"{k:.2f}×", fontsize=7, color="0.4", ha="right", va="bottom")
ax.set_xlabel("Headroom: full-label minus supervised IoU"); ax.set_ylabel("FixMatch-style gain (IoU points)")
ax.set_title("Gain tracks headroom, except on CDD", loc="left"); ax.set_xlim(0, 30.5); ax.margins(y=0.06)
ax = axs[1]; draw(ax, "lab_change_patches"); ax.set_xscale("log")
ax.set_xticks([5, 10, 30, 100, 300]); ax.set_xticklabels(["5", "10", "30", "100", "300"])
ax.set_xlabel("Labelled change pixels (256² patches)"); ax.set_title("Change amount alone does not", loc="left")
ax.annotate("WHU 10%", (17.9, 16.17), xytext=(30, 14.5), fontsize=7, arrowprops=dict(arrowstyle="-", lw=0.5, color="0.4"))
ax.annotate("LEVIR 5%", (15.3, 2.15), xytext=(28, 6.5), fontsize=7, arrowprops=dict(arrowstyle="-", lw=0.5, color="0.4"))
ax.margins(0.06)
for a, l in zip(axs, "ab"):
    a.text(-0.18, 1.02, l, transform=a.transAxes, fontweight="bold", fontsize=10, va="bottom")
h = [Line2D([], [], ls="", marker="o", color=col[d], label=dsn[d], ms=5) for d in col] + \
    [Line2D([], [], ls="", marker=mk[b], mfc="white" if b != "R50" else "0.3", color="0.3", label=b, ms=5) for b in mk]
fig.legend(handles=h, loc="lower center", ncol=7, bbox_to_anchor=(0.5, -0.08), handletextpad=0.2, columnspacing=0.9, frameon=False)
fig.tight_layout(); fig.savefig(HERE / "fm_gain_vs_headroom.png")
