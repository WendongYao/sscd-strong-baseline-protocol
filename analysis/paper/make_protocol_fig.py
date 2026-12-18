"""Section III visual-first overview figure: Dual-track audit, operator-feedback collapse, and epoch-selection check.

Design principle: 3-second readability (minimal text, real aerial imagery thumbnails, clean left-to-right flow,
and an embedded mini epoch-curve graphic rather than dense text boxes).

Outputs:
  analysis/paper/out/fig_protocol.png (400 dpi preview)
  analysis/paper/out/fig_protocol.pdf (vector PDF)
  paper_tex/figures/fig_protocol.pdf  (synced vector PDF)
"""
from __future__ import annotations

from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "analysis/paper/out"
TEX_FIG = ROOT / "paper_tex/figures"
FIG7 = ROOT / "whu/fig7"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 400,
    "savefig.bbox": "tight",
})

BLUE = "#0072B2"
BLUE_BG = "#EDF5FB"
AMBER = "#B87200"
AMBER_EDGE = "#E69F00"
AMBER_BG = "#FFF8E7"
RED = "#C84B11"
RED_BG = "#FDEEE7"
TEAL = "#008562"
TEAL_BG = "#ECF7F3"
SLATE = "#2D3748"
SLATE_BG = "#F3F5F8"
MUTED = "#595959"
LIGHT_BORDER = "#CBD5E1"


def rbox(ax, x, y, w, h, fc="white", ec=LIGHT_BORDER, lw=1.1, ls="-", r=0.014, z=2):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
    )
    ax.add_patch(patch)
    return patch


def arrow(ax, x0, y0, x1, y1, color=SLATE, lw=1.5, rad=0.0, ls="-", ms=12, z=6):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>,head_length=0.5,head_width=0.28",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, mutation_scale=ms, zorder=z,
    )
    ax.add_patch(arr)
    return arr


def load_tile_assets():
    name = "whucd_05233.png"
    img_a = np.array(Image.open(FIG7 / "tiles/A" / name).convert("RGB"))
    img_b = np.array(Image.open(FIG7 / "tiles/B" / name).convert("RGB"))
    gt = np.array(Image.open(FIG7 / "tiles/label" / name)) > 0
    if gt.ndim == 3:
        gt = gt[..., 0]
    pred_um = np.array(Image.open(FIG7 / "pred_um" / name)) > 0
    if pred_um.ndim == 3:
        pred_um = pred_um[..., 0]
    ov = np.zeros(gt.shape + (3,), dtype=np.uint8)
    ov[pred_um & gt] = 255
    ov[pred_um & ~gt] = np.array([228, 26, 28])   # FP red
    ov[~pred_um & gt] = np.array([55, 126, 184])  # FN blue
    return img_a, img_b, ov


def place_image(fig, ax_main, img, x, y, w, h, border_color=SLATE, lw=1.2, label=None, label_color=SLATE):
    # Convert figure-normalized coordinates directly using inset_axes on ax_main
    sub = ax_main.inset_axes([x, y, w, h], zorder=5)
    sub.imshow(img, interpolation="bilinear")
    sub.set_xticks([])
    sub.set_yticks([])
    for sp in sub.spines.values():
        sp.set_edgecolor(border_color)
        sp.set_linewidth(lw)
    if label:
        ax_main.text(x + w / 2, y - 0.025, label, fontsize=8.0, fontweight="bold",
                     color=label_color, ha="center", va="top", zorder=6)
    return sub


def build():
    img_a, img_b, ov_collapse = load_tile_assets()

    W, H = 12.2, 4.15
    fig, ax = plt.subplots(figsize=(W, H))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # =========================================================================
    # Top subtle stage labels (guide the eye left -> right in 1 second)
    # =========================================================================
    stages = [
        (0.070, "1. Inputs"),
        (0.255, "2. Dual-Track Audit"),
        (0.565, "3. Mechanism & Protocol Probe"),
        (0.890, "4. Paper Outputs"),
    ]
    for sx, stitle in stages:
        ax.text(sx, 0.965, stitle, fontsize=10.5, fontweight="bold",
                color=SLATE, ha="center", va="center")

    # =========================================================================
    # STAGE 1: Real Bi-temporal Input Thumbnails (Left)
    # =========================================================================
    rbox(ax, 0.008, 0.10, 0.125, 0.81, fc="#FAFCFE", ec=LIGHT_BORDER, lw=1.1, r=0.015, z=1)
    # Two stacked real aerial images (square in physical inches: w/W == h/H => w = h * H/W)
    im_h = 0.25
    im_w = im_h * (H / W)  # ~0.085
    place_image(fig, ax, img_a, 0.028, 0.60, im_w, im_h, border_color=SLATE, lw=1.1)
    ax.text(0.028 + im_w / 2, 0.865, "Time A", fontsize=8.2, fontweight="bold", color=SLATE, ha="center", va="bottom")
    place_image(fig, ax, img_b, 0.028, 0.28, im_w, im_h, border_color=SLATE, lw=1.1)
    ax.text(0.028 + im_w / 2, 0.545, "Time B", fontsize=8.2, fontweight="bold", color=SLATE, ha="center", va="bottom")

    ax.text(0.0705, 0.185, "5 Datasets\n4 Regimes\n3 Seeds",
            fontsize=8.3, fontweight="bold", color=BLUE, ha="center", va="center", linespacing=1.35, zorder=4)

    # Fork arrows from Inputs to Track 1 (top) and Track 2 (bottom)
    arrow(ax, 0.134, 0.66, 0.165, 0.69, color=BLUE, lw=1.8, ms=13)
    arrow(ax, 0.134, 0.34, 0.165, 0.27, color=SLATE, lw=1.8, ms=13)

    # =========================================================================
    # TOP LANE: Track 1 (Controlled 6k-iter Protocol) -> Operator x Self-Training -> Collapse Map
    # =========================================================================
    # Soft lane background connecting Stage 2 & Stage 3 for Track 1
    rbox(ax, 0.165, 0.455, 0.595, 0.455, fc="#F9FCFF", ec="#B8D2E8", lw=1.2, r=0.016, z=1)
    ax.text(0.178, 0.878, "Track 1 · Controlled Protocol (~6k iters, last-epoch test)",
            fontsize=8.9, fontweight="bold", color=BLUE, ha="left", va="center", zorder=3)

    # Stage 2 (Track 1): Strong Baseline + Methods
    rbox(ax, 0.178, 0.665, 0.155, 0.175, fc=BLUE_BG, ec=BLUE, lw=1.1, r=0.011, z=3)
    ax.text(0.2555, 0.785, "Strong Baseline", fontsize=8.8, fontweight="bold", color=BLUE, ha="center", va="center", zorder=4)
    ax.text(0.2555, 0.715, "R50 / Swin-T + UperNet\nFM (0.99) · UM (0.95)", fontsize=7.6, color=SLATE,
            ha="center", va="center", linespacing=1.3, zorder=4)

    rbox(ax, 0.178, 0.482, 0.155, 0.155, fc="white", ec=BLUE, lw=1.0, ls="--", r=0.011, z=3)
    ax.text(0.2555, 0.592, "Minimal Ports", fontsize=8.6, fontweight="bold", color=BLUE, ha="center", va="center", zorder=4)
    ax.text(0.2555, 0.525, "CutMix-CD · BTC+VL\n(isolated unlabelled loss)", fontsize=7.3, color=MUTED,
            ha="center", va="center", linespacing=1.28, zorder=4)

    # Arrow Stage 2 -> Stage 3 (Track 1)
    arrow(ax, 0.335, 0.69, 0.360, 0.69, color=BLUE, lw=1.6, ms=12)

    # Stage 3 (Track 1): Differencing Switch + Self-Training Loop
    rbox(ax, 0.362, 0.735, 0.106, 0.088, fc=RED_BG, ec=RED, lw=1.3, r=0.010, z=3)
    ax.text(0.415, 0.779, "f1 − f2 (signed)", fontsize=7.8, fontweight="bold", color=RED, ha="center", va="center", zorder=4)

    rbox(ax, 0.479, 0.735, 0.106, 0.088, fc=TEAL_BG, ec=TEAL, lw=1.3, r=0.010, z=3)
    ax.text(0.532, 0.779, "|f1 − f2| (abs.)", fontsize=7.8, fontweight="bold", color=TEAL, ha="center", va="center", zorder=4)

    # Compact Self-Training Loop pill
    rbox(ax, 0.362, 0.525, 0.223, 0.155, fc=AMBER_BG, ec=AMBER_EDGE, lw=1.2, r=0.012, z=3)
    ax.text(0.4735, 0.646, "Self-Training Feedback Loop", fontsize=8.4, fontweight="bold", color=AMBER, ha="center", va="center", zorder=4)
    ax.text(0.4735, 0.588, "Weak  →  Gate (p ≥ τ)  →  Strong + FP", fontsize=7.6, color=SLATE, ha="center", va="center", zorder=4)
    arrow(ax, 0.556, 0.562, 0.391, 0.562, color=RED, lw=1.35, rad=-0.20, ls="--", ms=10)

    # Arrows from operator switch to loop
    arrow(ax, 0.415, 0.733, 0.415, 0.682, color=RED, lw=1.4, ms=10)
    arrow(ax, 0.532, 0.733, 0.532, 0.682, color=TEAL, lw=1.4, ms=10)

    # Real Collapse Thumbnail + Clean Fix Badge on right of Stage 3 (Track 1)
    ov_h = 0.215
    ov_w = ov_h * (H / W)  # ~0.073
    ov_x = 0.646
    ov_y = 0.605
    place_image(fig, ax, ov_collapse, ov_x, ov_y, ov_w, ov_h, border_color=RED, lw=1.6)
    ax.text(ov_x + ov_w / 2, ov_y + ov_h + 0.012, "WHU Collapse", fontsize=8.0, fontweight="bold", color=RED, ha="center", va="bottom")
    ax.text(ov_x + ov_w / 2, ov_y - 0.014, "f1−f2 · 41.3% P", fontsize=7.3, fontweight="bold", color=RED, ha="center", va="top")

    # Stabilizing fix pill right below thumbnail
    rbox(ax, 0.614, 0.472, 0.136, 0.074, fc=TEAL_BG, ec=TEAL, lw=1.1, r=0.009, z=4)
    ax.text(0.682, 0.509, "|f1−f2| / Fixed Teacher\n→ Stable (no drift)", fontsize=6.9, fontweight="bold",
            color=TEAL, ha="center", va="center", linespacing=1.24, zorder=5)

    # Arrows from Loop to Collapse thumbnail & Fix pill
    arrow(ax, 0.586, 0.645, ov_x - 0.004, 0.705, color=RED, lw=1.5, ms=11)
    arrow(ax, 0.586, 0.558, 0.612, 0.509, color=TEAL, lw=1.4, ms=10)

    # =========================================================================
    # BOTTOM LANE: Track 2 (Unchanged Official Repos) -> Mini Epoch-Selection Curve Graphic
    # =========================================================================
    rbox(ax, 0.165, 0.10, 0.595, 0.325, fc="#F8F9FA", ec="#CBD5E1", lw=1.2, r=0.016, z=1)
    ax.text(0.178, 0.392, "Track 2 · Unchanged Official Codebases (3 runs each + author logs)",
            fontsize=8.9, fontweight="bold", color=SLATE, ha="left", va="center", zorder=3)

    # Stage 2 (Track 2): Official repos
    rbox(ax, 0.178, 0.132, 0.155, 0.220, fc=SLATE_BG, ec=SLATE, lw=1.1, r=0.011, z=3)
    ax.text(0.2555, 0.305, "Full Official Repos", fontsize=8.8, fontweight="bold", color=SLATE, ha="center", va="center", zorder=4)
    ax.text(0.2555, 0.215, "UniMatch · SemiCD-VL\nCutMix-CD · PSPNet logs\n(+ 1-line no-.abs() test)",
            fontsize=7.5, color=SLATE, ha="center", va="center", linespacing=1.35, zorder=4)

    # Arrow Stage 2 -> Stage 3 (Track 2)
    arrow(ax, 0.335, 0.242, 0.363, 0.242, color=SLATE, lw=1.6, ms=12)

    # Stage 3 (Track 2): REAL MINI EPOCH-CURVE SCHEMATIC
    sub_curve = ax.inset_axes([0.382, 0.145, 0.185, 0.208], zorder=5)
    ep = np.linspace(0, 80, 80)
    y_norm = 82 - 48 * np.exp(-ep / 6.0) - 0.04 * np.maximum(ep - 30, 0)
    y_col = np.where(ep < 23, 66 - 38 * np.exp(-ep / 5.0), 66 - 34 * (1 - np.exp(-(ep - 23) / 7.0)))
    sub_curve.plot(ep, y_norm, color=BLUE, lw=1.6)
    sub_curve.plot(ep, y_col, color=RED, lw=1.6)
    sub_curve.scatter([22], [65.5], marker="^", s=42, color=RED, edgecolor="k", lw=0.6, zorder=6)
    sub_curve.scatter([79], [32.2], marker="o", s=36, color=RED, edgecolor="k", lw=0.6, zorder=6)
    sub_curve.annotate("", xy=(79, 36), xytext=(79, 65),
                       arrowprops=dict(arrowstyle="<->", color=RED, lw=1.1, ls="--"))
    sub_curve.text(53, 84, "official", fontsize=6.5, fontweight="bold", color=BLUE, va="bottom")
    sub_curve.text(27, 62, "▲ Best", fontsize=6.5, fontweight="bold", color=RED, va="center")
    sub_curve.text(52, 20, "● Last (no .abs())", fontsize=6.2, fontweight="bold", color=RED, va="center")
    sub_curve.set_xlim(0, 86)
    sub_curve.set_ylim(12, 96)
    sub_curve.set_xticks([])
    sub_curve.set_yticks([])
    sub_curve.set_xlabel("Epoch", fontsize=7.4, color=SLATE, labelpad=2)
    sub_curve.set_ylabel("Test IoU", fontsize=7.4, color=SLATE, labelpad=2)
    sub_curve.spines["top"].set_visible(False)
    sub_curve.spines["right"].set_visible(False)
    sub_curve.set_facecolor("white")

    # Crisp callout next to mini-curve
    rbox(ax, 0.585, 0.145, 0.165, 0.205, fc="white", ec=SLATE, lw=1.0, r=0.011, z=4)
    ax.text(0.6675, 0.312, "Epoch-Selection Gap", fontsize=8.3, fontweight="bold", color=SLATE, ha="center", va="center", zorder=5)
    ax.text(0.6675, 0.220, "Unmodified: 0.8–7.9 pts\nNo-.abs() collapse:\n41.69 masked as 71.92",
            fontsize=7.3, color=RED, fontweight="bold", ha="center", va="center", linespacing=1.35, zorder=5)

    # =========================================================================
    # STAGE 4: Three Clean Outputs (Right)
    # =========================================================================
    arrow(ax, 0.761, 0.68, 0.790, 0.62, color=BLUE, lw=1.7, ms=13)
    arrow(ax, 0.761, 0.26, 0.790, 0.38, color=SLATE, lw=1.7, ms=13)

    rbox(ax, 0.792, 0.10, 0.200, 0.81, fc="#F7FBF9", ec="#B2DACB", lw=1.2, r=0.015, z=1)

    cards = [
        (0.675, BLUE, BLUE_BG, "1. Gain Decomposition", "G = A + B + C\n9/11 > 0.5 (Table II)"),
        (0.410, RED, RED_BG, "2. Collapse Diagnosis", "Operator × feedback\n+ official check (Sec. V)"),
        (0.145, TEAL, TEAL_BG, "3. Five Guidelines", "Fixed protocol rules\n+ public logs (Table VII)"),
    ]
    for cy, col, bg, head, body in cards:
        rbox(ax, 0.806, cy, 0.172, 0.205, fc=bg, ec=col, lw=1.2, r=0.012, z=3)
        ax.text(0.892, cy + 0.148, head, fontsize=8.8, fontweight="bold", color=col, ha="center", va="center", zorder=4)
        ax.text(0.892, cy + 0.068, body, fontsize=7.8, color=SLATE, ha="center", va="center", linespacing=1.32, zorder=4)

    OUT.mkdir(parents=True, exist_ok=True)
    TEX_FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig_protocol.png", dpi=400, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT / "fig_protocol.pdf", bbox_inches="tight", pad_inches=0.04)
    shutil.copyfile(OUT / "fig_protocol.pdf", TEX_FIG / "fig_protocol.pdf")
    plt.close(fig)
    print("Saved visual-first fig_protocol.png and synced fig_protocol.pdf")


if __name__ == "__main__":
    build()
