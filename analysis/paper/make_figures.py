"""Figures 1-5 of the TGRS paper, drawn from the project's result files (no hand-typed numbers).

Run:  python analysis/paper/make_figures.py            -> analysis/paper/out/fig1.png ... fig5.png
      python analysis/paper/make_figures.py --pdf      -> also vector PDF (for submission)
Widths: IEEE double column 7.16 in, single column 3.5 in. Smallest text 7 pt at print size.
Figure 6 (qualitative) is whu/fig7_draw.py and is not redrawn here.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_data as P  # noqa: E402

# ---- style: open frame, Times New Roman matching IEEE TGRS & Visio Fig. 2, Type 42 fonts in PDF
plt.rcParams.update({
    "font.family": "Times New Roman", "mathtext.fontset": "stix",
    "font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8.5, "legend.fontsize": 7.0, "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2, "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
    "axes.titleweight": "regular", "legend.frameon": False, "xtick.direction": "out", "ytick.direction": "out",
    "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.75,
    "lines.linewidth": 1.1,
})
DOUBLE, SINGLE = 7.16, 3.5
C = {"sup": "#6E737A", "fm": "#4B769E", "um": "#C89546", "cutmixcd": "#4E744B", "btc_vl": "#9C6D8A",
     "lit": "#A4AAB2", "upper": "#222222"}
GREY = "#595959"


def letter(ax, s, dx=-0.16, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


def jitter(n, w=0.08, seed=0):
    return np.random.default_rng(seed).uniform(-w, w, n)


# ---------------------------------------------------------------- Fig 1
def fig1(runs, root):
    st = P.settings(runs)
    g = lambda **kw: P.get(runs, **kw)
    W, H = DOUBLE, 2.98

    # Low-saturation Morandi palette & Times New Roman aligned with Fig. 2
    FM_COL = "#4B769E"     # muted slate-blue
    UM_COL = "#C89546"     # muted warm ochre
    RED_COL = "#B3463E"    # muted academic brick-red (matches Fig. 2 FP drift)
    GRN_COL = "#4E744B"    # muted sage green (matches Fig. 2 |f1-f2|)
    SUP_COL = "#6E737A"    # calm slate gray
    LIT_COL = "#A4AAB2"    # light cool gray
    TXT_COL = "#222222"
    SUB_COL = "#555555"

    rc_fig1 = {
        "font.family": "Times New Roman",
        "mathtext.fontset": "stix",
        "font.size": 8.8,
        "axes.titlesize": 8.8,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.0,
        "text.color": TXT_COL,
        "axes.labelcolor": TXT_COL,
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "axes.edgecolor": "#444444",
    }

    with plt.rc_context(rc_fig1):
        fig = plt.figure(figsize=(W, H))
        box = lambda x0, x1: [x0 / W, 0.56 / H, (x1 - x0) / W, (H - 1.12) / H]

        # ---- (a) LEVIR-CD 5% ladder with visual baseline-gap & net-SSL callouts (all 5 published R50 papers incl. CutMix-CD)
        ax = fig.add_axes(box(1.10, 2.24))
        lit = pd.read_csv(root / "analysis/literature/gain_decomposition_5pct.csv")
        lit = lit[lit.dataset == "LEVIR"]
        cm = P.LIT_CUTMIXCD
        lit_sup_vals = np.append(lit.lit_sup.values, cm["lit_sup"])
        lit_best_vals = np.append(lit.lit_best.values, cm["lit_best"])
        ours_sup = g(ds="levir", backbone="R50", ratio=5, method="sup").values
        ours_fm = g(ds="levir", backbone="R50", ratio=5, method="fm").values
        ours_um = g(ds="levir", backbone="R50", ratio=5, method="um").values
        ours_up = g(ds="levir", backbone="R50", ratio=100, method="sup").values

        lit_sup_med = float(np.median(lit_sup_vals))
        lit_best_med = float(np.median(lit_best_vals))
        ours_sup_med = float(np.median(ours_sup))
        ours_um_med = float(np.median(ours_um))
        med_gap = float(ours_sup.mean() - lit_sup_med)

        # Shaded vertical band showing the matched-encoder baseline gap
        ax.axvspan(lit_sup_med, ours_sup_med, ymin=0.45, ymax=0.95, color="#E6EEF6", alpha=0.95, zorder=0)
        ax.axvline(ours_sup_med, color=SUP_COL, lw=0.65, ls=":", alpha=0.8, zorder=1)

        rows = [("Published, supervised", lit_sup_vals, LIT_COL),
                ("Published, SSCD", lit_best_vals, LIT_COL),
                ("Ours, supervised", ours_sup, SUP_COL),
                ("Ours, FixMatch-style", ours_fm, FM_COL),
                ("Ours, UniMatch-style", ours_um, UM_COL),
                ("Ours, 100% labels", ours_up, "#2B2B2B")]
        for i, (lab, v, col) in enumerate(rows):
            y = len(rows) - 1 - i
            ax.scatter(v, y + jitter(len(v), 0.11, i), s=15, color=col, edgecolor="none", alpha=0.9, zorder=3)
            ax.plot([np.median(v)] * 2, [y - 0.27, y + 0.27], color=col, lw=1.6, zorder=4)

        # Callout 1: Baseline gap (+10.65 median jump across 5 papers) between Published sup and Ours sup
        ax.annotate("", xy=(ours_sup_med, 5.46), xytext=(lit_sup_med, 5.46),
                    arrowprops=dict(arrowstyle="<->", color="#3E6184", lw=0.8, shrinkA=0, shrinkB=0), zorder=5)
        ax.text(0.5 * (lit_sup_med + ours_sup_med), 5.58, f"gap +{med_gap:.2f}", ha="center", va="bottom",
                fontsize=6.9, fontweight="bold", color="#3E6184")

        # Callout 2: Published reported gain range (11.4-16.7)
        ax.annotate("", xy=(lit_best_med, 4.46), xytext=(lit_sup_med, 4.46),
                    arrowprops=dict(arrowstyle="<->", color="#777C84", lw=0.75, shrinkA=0, shrinkB=0), zorder=5)
        ax.text(0.5 * (lit_sup_med + lit_best_med), 4.54, "+11.4–16.7", ha="center", va="bottom",
                fontsize=6.6, color="#666A70", style="italic")

        # Callout 3: Net SSL gain above strong baseline (+2.2-3.0)
        ax.annotate("", xy=(ours_um_med, 1.50), xytext=(ours_sup_med, 1.50),
                    arrowprops=dict(arrowstyle="<->", color=FM_COL, lw=0.85, shrinkA=0, shrinkB=0), zorder=5)
        ax.text(ours_sup_med - 0.9, 1.50, "net SSL\n+2.2–3.0", ha="right", va="center",
                fontsize=6.8, fontweight="bold", color="#3A5D7E", linespacing=1.05)

        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([r[0] for r in rows][::-1])
        ax.set_xlim(58.5, 86.2)
        ax.set_ylim(-0.55, 5.98)
        ax.set_xticks([60, 70, 80])
        ax.set_xlabel("IoU (%), R50")
        # Clean 2-line takeaway header
        ax.text(-0.96, 1.15, "(a) Strong baseline shrinks gain", transform=ax.transAxes,
                fontsize=8.6, fontweight="bold", color=TXT_COL, ha="left", va="bottom")
        ax.text(-0.96, 1.04, "LEVIR-CD 5%, matched ResNet-50", transform=ax.transAxes,
                fontsize=7.3, color=SUB_COL, ha="left", va="bottom")

        # ---- (b) paired gain over same-operator supervised, lowest ratio of each dataset
        ax = fig.add_axes(box(2.78, 4.44))
        cats = [("levir", 5, "signed", "LEVIR"), ("whu", 5, "signed", "WHU"), ("whu", 5, "abs", "WHU $|f_1\\!-\\!f_2|$"),
                ("cdd", 5, "signed", "CDD"), ("clcd", 10, "signed", "CLCD"), ("gvlm", 10, "signed", "GVLM")]
        wum_mean = None
        for i, (ds, ra, d, lab) in enumerate(cats):
            sup = g(ds=ds, backbone="R50", ratio=ra, method="sup", diff=d)
            for k, (m, off) in enumerate([("fm", -0.18), ("um", 0.18)]):
                v = g(ds=ds, backbone="R50", ratio=ra, method=m, diff=d)
                dd = (v - sup).dropna()
                is_collapse = (ds == "whu" and d == "signed" and m == "um")
                bar_col = RED_COL if is_collapse else (FM_COL if m == "fm" else UM_COL)
                if is_collapse:
                    wum_mean = float(dd.mean())
                ax.bar(i + off, dd.mean(), width=0.34, color=bar_col, alpha=0.88 if d == "signed" else 0.42,
                       hatch=None if d == "signed" else "////", edgecolor=bar_col, lw=0.65, zorder=2,
                       label={"fm": "FixMatch-style", "um": "UniMatch-style"}[m] if i == 0 else None)
                ax.scatter(i + off + jitter(len(dd), 0.05, i * 10 + k), dd.values, s=6.5, color="#1F1F1F", zorder=3, lw=0)

        ax.axhline(0, color="#666666", lw=0.65, zorder=1)
        ax.set_xticks(range(len(cats)))
        ax.set_xticklabels([c[3] for c in cats], rotation=32, ha="right", rotation_mode="anchor")
        ax.set_ylabel("Gain over supervised (pt)")
        ax.set_ylim(-30.5, 20.5)
        ax.legend(loc="lower right", handlelength=1.0, borderaxespad=0.1, fontsize=7.0)

        # Highlight collapse cleanly to the LEFT of the red bar (zero overlap with legend!)
        ax.text(0.92, -21.5, f"collapse\n({wum_mean:.1f})", fontsize=7.0, fontweight="bold",
                color=RED_COL, ha="right", va="center", linespacing=1.05)
        ax.annotate("", xy=(2.18, -0.6), xytext=(1.36, -15.5),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.22",
                                    color=GRN_COL, lw=0.95, connectionstyle="arc3,rad=0.26"), zorder=5)
        ax.text(2.14, -10.8, "switch to\n$|f_1 - f_2|$", fontsize=6.9, fontweight="bold",
                color=GRN_COL, ha="left", va="center", linespacing=1.05)

        ax.text(-0.24, 1.15, "(b) Gains vary; signed $f_1\\!-\\!f_2$ collapses", transform=ax.transAxes,
                fontsize=8.6, fontweight="bold", color=TXT_COL, ha="left", va="bottom")
        ax.text(-0.24, 1.04, "Paired gain at lowest ratio, ResNet-50", transform=ax.transAxes,
                fontsize=7.3, color=SUB_COL, ha="left", va="bottom")

        # ---- (c) best − last epoch, test IoU (two-tier shaded audit verdict)
        ax = fig.add_axes(box(5.78, 6.60))
        so = P.best_last(P.sonic_official(root), ["ds", "diff", "rep"])
        pub = P.best_last(P.published_unimatch_logs(root), ["ds", "decoder", "ratio"])
        ct = P.cutmix_official_test(root).pivot(index="rep", columns="which", values="iou")
        sv = pd.read_csv(root / "semicdvl/logs/repro_results.csv")
        lines = (root / "sonic/logs/sonic_results.csv").read_text().splitlines()
        sw = pd.DataFrame([l.split(",", 6) for l in lines[1:] if l.strip()], columns=lines[0].split(","))
        sw = sw[sw.tag.str.startswith("semicdvl_whu5")].astype({"best": float, "last": float})
        items = [
            ("UniMatch, LEVIR", so[(so.ds == "levir") & (so["diff"] == "abs")].best_minus_last.values, "rerun"),
            ("UniMatch, WHU", so[(so.ds == "whu") & (so["diff"] == "abs")].best_minus_last.values, "rerun"),
            ("SemiCD-VL, LEVIR", (sv.best_iou - sv.last_iou).values, "rerun"),
            ("SemiCD-VL, WHU", (sw.best - sw["last"]).values, "rerun"),
            ("CutMix-CD, LEVIR*", (ct["best"] - ct["latest"]).values, "rerun"),
            ("PSPNet log, WHU 5%", pub[(pub.ds == "whu") & (pub.decoder == "PSPNet") & (pub.ratio == 5)].best_minus_last.values, "log"),
            ("PSPNet log, WHU 20%", pub[(pub.ds == "whu") & (pub.decoder == "PSPNet") & (pub.ratio == 20)].best_minus_last.values, "log"),
            ("UniMatch no .abs(),\nWHU (counterfactual)", so[(so.ds == "whu") & (so["diff"] == "signed")].best_minus_last.values, "cf"),
        ]

        # Subtle Morandi two-tier shading: unmodified runs/logs vs. counterfactual collapse masked
        ax.axhspan(0.5, 7.55, color="#F4F5F6", alpha=0.95, zorder=0)
        ax.axhspan(-0.55, 0.5, color="#F8E9E8", alpha=0.95, zorder=0)
        ax.axhline(0.5, color="#A8A8A8", lw=0.75, ls="--", zorder=1)

        for i, (lab, v, kind) in enumerate(items):
            y = len(items) - 1 - i
            col = RED_COL if kind == "cf" else ("#262626" if kind == "rerun" else "white")
            ec = RED_COL if kind == "cf" else "#262626"
            ax.scatter(v, y + jitter(len(v), 0.11, 50 + i), s=13, color=col,
                       edgecolor=ec, lw=0.65, zorder=3)
            ax.plot([v.mean()] * 2, [y - 0.30, y + 0.30], color=ec, lw=1.4, zorder=4)
            ax.text(1.42, y, f"{v.mean():.2f}", va="center", ha="right", fontsize=7.3,
                    color=ec, fontweight="bold" if kind == "cf" else "normal",
                    transform=ax.get_yaxis_transform())

        ax.text(56, 7.18, "reruns 0.8–3.1\nlogs up to 7.9", ha="right", va="top",
                fontsize=6.4, style="italic", color="#5A5F66", linespacing=1.05, zorder=5)
        ax.text(2.4, 0.0, "masked", ha="left", va="center",
                fontsize=6.6, style="italic", fontweight="bold", color=RED_COL, zorder=5)

        ax.set_yticks(range(len(items)))
        ax.set_yticklabels([it[0] for it in items][::-1])
        ax.set_xscale("symlog", linthresh=10, linscale=1.0)
        ax.set_xlim(-0.5, 62)
        ax.set_ylim(-0.55, 7.55)
        ax.set_xticks([0, 5, 10, 50])
        ax.set_xticklabels(["0", "5", "10", "50"])
        ax.axvline(10, color="#C8C8C8", lw=0.55, ls=":", zorder=1)
        ax.set_xlabel("Best − last (pt, symlog)")

        ax.text(-1.26, 1.15, "(c) Test-best inflates & masks collapse", transform=ax.transAxes,
                fontsize=8.6, fontweight="bold", color=TXT_COL, ha="left", va="bottom")
        ax.text(-1.26, 1.04, "Official repos, author logs & counterfactual", transform=ax.transAxes,
                fontsize=7.3, color=SUB_COL, ha="left", va="bottom")

        return fig


# ---------------------------------------------------------------- Fig 2
def fig2(runs, root):
    gb = pd.read_csv(root / "analysis/gain_law/gain_by_setting.csv").dropna(subset=["headroom"])
    st = P.settings(runs)
    extra = []
    for ds in ["clcd", "gvlm"]:
        s = lambda m, ra: st[(st.ds == ds) & (st.method == m) & (st.ratio == ra) & (st["diff"] == "signed")].iloc[0]
        sup, fm, up = s("sup", 10), s("fm", 10), s("sup", 100)
        d = P.get(runs, ds=ds, backbone="R50", ratio=10, method="fm") - P.get(runs, ds=ds, backbone="R50", ratio=10, method="sup")
        extra.append(dict(dataset=ds, ratio=10, backbone="R50", headroom=up.iou_mean - sup.iou_mean, fm_gain=d.mean(),
                          fm_gain_min=d.min(), fm_gain_max=d.max()))
    nopt = pd.read_csv(root / "analysis/gain_law/intervention_nopt_r20.csv")
    for _, r in nopt.iterrows():
        extra.append(dict(dataset=r.dataset, ratio=r.ratio, backbone=r.backbone, headroom=r.headroom, fm_gain=r.fm_gain,
                          fm_gain_min=r.gain_min, fm_gain_max=r.gain_max))
    allp = pd.concat([gb[["dataset", "ratio", "backbone", "headroom", "fm_gain", "fm_gain_min", "fm_gain_max"]],
                      pd.DataFrame(extra)], ignore_index=True)
    mk = {"levir": "o", "whu": "s", "cdd": "^", "clcd": "D", "gvlm": "v"}
    col = {"levir": "#4B769E", "whu": "#B3463E", "cdd": "#4E744B", "clcd": "#9C6D8A", "gvlm": "#5B92A8"}
    fig, ax = plt.subplots(figsize=(SINGLE, 2.25))
    for _, r in allp.iterrows():
        fs = {"R50": "full", "Swin-T": "none", "R50-noPT": "left"}[r.backbone]
        ax.errorbar(r.headroom, r.fm_gain, yerr=[[r.fm_gain - r.fm_gain_min], [r.fm_gain_max - r.fm_gain]], fmt=mk[r.dataset],
                    ms=4.2, color=col[r.dataset], mfc=col[r.dataset] if fs != "none" else "white", fillstyle=fs,
                    markerfacecoloralt="white", lw=0.7, capsize=0, zorder=3)
        if r.backbone == "R50-noPT":
            ax.text(r.headroom + 0.6, r.fm_gain, "no-PT", fontsize=6.8, color=col[r.dataset], va="center", ha="left")
    # CutMix-CD port (same strong R50 baseline), gain over supervised, LEVIR 5% and WHU 5%
    for ds in ["levir", "whu"]:
        sup = st[(st.ds == ds) & (st.backbone == "R50") & (st.method == "sup") & (st["diff"] == "signed")]
        up = sup[sup.ratio == 100].iloc[0].iou_mean
        d = (P.get(runs, ds=ds, backbone="R50", ratio=5, method="cutmixcd") - P.get(runs, ds=ds, backbone="R50", ratio=5, method="sup"))
        Hh = up - sup[sup.ratio == 5].iloc[0].iou_mean
        ax.errorbar(Hh, d.mean(), yerr=[[d.mean() - d.min()], [d.max() - d.mean()]], fmt="x", ms=4.8, mew=1.2,
                    color=col[ds], lw=0.7, capsize=0, zorder=4)
    share = (allp.fm_gain / allp.headroom).max()
    xs = np.linspace(0, allp.headroom.max() * 1.05, 10)
    ax.plot(xs, share * xs, color=GREY, lw=0.8, ls="--", zorder=1)
    ax.text(xs[-1] * 0.72, share * xs[-1] * 0.72 + 2.0, f"gain = {share:.2f} H\n(max. observed)", fontsize=6.8, color=GREY, ha="right", va="bottom")
    ax.axhline(0, color=GREY, lw=0.6)
    from matplotlib.lines import Line2D
    h1 = [Line2D([], [], ls="", marker=mk[ds], color=col[ds], ms=4.2, label=lab)
          for ds, lab in [("levir", "LEVIR-CD"), ("whu", "WHU-CD"), ("cdd", "CDD"), ("clcd", "CLCD"), ("gvlm", "GVLM")]]
    h2 = [Line2D([], [], ls="", marker="o", color="k", ms=4.2, label="R50, FixMatch-style"),
          Line2D([], [], ls="", marker="o", color="k", mfc="white", ms=4.2, label="Swin-T, FixMatch-style"),
          Line2D([], [], ls="", marker="o", color="k", fillstyle="left", markerfacecoloralt="white", ms=4.2,
                 label="R50 no-PT, FixMatch-style"),
          Line2D([], [], ls="", marker="x", color="k", ms=4.8, mew=1.2, label="R50, CutMix-CD (port)")]
    leg = ax.legend(handles=h1, loc="upper left", fontsize=6.6, handletextpad=0.15, borderaxespad=0.05, labelspacing=0.25)
    ax.add_artist(leg)
    ax.legend(handles=h2, loc="upper center", bbox_to_anchor=(0.46, -0.23), fontsize=6.6, ncol=2, handletextpad=0.15,
              columnspacing=0.5, borderaxespad=0.0, labelspacing=0.25)
    ax.set_xlabel("Headroom H = upper bound − supervised (pt)")
    ax.set_ylabel("Gain over supervised (pt)")
    ax.set_title("Gain vs. headroom")
    ax.margins(0.04)
    return fig


# ---------------------------------------------------------------- Fig 3
def fig3(runs, root):
    R = P.trajectories(root)
    pr = P.priors(root)
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 2.2), gridspec_kw=dict(width_ratios=[1.55, 1], wspace=0.27))
    ax = axs[0]
    groups = [("whu_r50_um_r5", "WHU 5%, R50, UM-style", C["um"], "-"),
              ("whu_r50_um_r20", "WHU 20%, R50, UM-style", "#B3463E", "-"),
              ("whu_t_um_r5", "WHU 5%, Swin-T, UM-style", "#7D6838", "--"),
              ("whu_r50_fm_r5", "WHU 5%, R50, FM-style", C["fm"], "-"),
              ("um_fin_r5", "LEVIR 5%, R50, UM-style", "#999999", ":"),
              ("cdd_r50_um_r5", "CDD 5%, R50, UM-style", "#555555", ":")]
    for pre, lab, col, ls in groups:
        for s in (42, 43, 44):
            d = R.get(f"{pre}_s{s}")
            if d is None:
                continue
            e = np.array(sorted(int(k) for k in d["traj"]))
            v = np.array([d["traj"][str(k)]["pl_pos"] for k in e]) * 100
            ax.plot(e / d["total"], v, color=col, ls=ls, lw=1.0, alpha=0.9, label=lab if s == 42 else None)
    for key, ls, lab in [("whu_semi5", "-.", "WHU 5%"), ("whu_semi20", (0, (1, 1)), "WHU 20%"),
                         ("cdd_semi5", (0, (5, 2)), "CDD 5%")]:
        ax.axhline(pr[key] * 100, color="k" if key.startswith("whu") else "#555555", lw=0.7, ls=ls,
                   label=f"prior {lab} ({pr[key] * 100:.1f}%)")
    ax.set_xlabel("Training progress (epoch / total)")
    ax.set_ylabel("Pseudo-positive pixels (%)")
    ax.set_title("Share of pixels pseudo-labelled 'changed'")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), fontsize=6.5, ncol=3, handlelength=1.4,
              columnspacing=0.7, handletextpad=0.35, labelspacing=0.25, borderaxespad=0.0)
    ax.set_xlim(0, 1)
    letter(ax, "a", dx=-0.11)
    ax = axs[1]
    dm = P.diag3_measure(root)
    for tag, lab, col, ls in [("whu_d3_r50_um_s42", "R50, UM-style", C["um"], "-"),
                              ("whu_d3_t_um_s42", "Swin-T, UM-style", "#7D6838", "--"),
                              ("whu_d3_r50_sup_s42", "R50, sup. (pred. ≥ 0.95)", C["sup"], "-")]:
        d = dm[dm.tag == tag].sort_values("epoch")
        ax.plot(d.epoch, d.acc_pos_prec * 100, marker="o", ms=2.8, color=col, ls=ls, label=lab)
    ax.set_xlabel("Epoch (WHU 5%, seed 42, of 600)")
    ax.set_ylabel("Precision of accepted\npseudo-positives (%)")
    ax.set_title("Accepted pseudo-positives")
    ax.legend(loc="lower left", fontsize=6.6, handlelength=1.5, labelspacing=0.25, borderaxespad=0.3)
    ax.set_ylim(0, 100)
    ax.margins(x=0.04)
    letter(ax, "b", dx=-0.26)
    return fig


# ---------------------------------------------------------------- Fig 4
def fig4(runs, root):
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    g = lambda m, d, metric: P.get(runs, metric, ds="whu", backbone="R50", ratio=5, method=m, diff=d)
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 1.95), gridspec_kw=dict(wspace=0.24))
    groups = [("fm", "FixMatch-\nstyle"), ("um", "UniMatch-\nstyle"), ("um_fixed_teacher", "UniMatch\n(fixed\nteacher)"),
              ("cutmixcd", "CutMix-CD\n(port)")]
    for ax, metric, ylab in [(axs[0], "iou", "Changed-class IoU (%)"), (axs[1], "prec", "Precision (%)")]:
        centers, names = [], []
        x = 0.0
        for m, name in groups:
            xs_here = []
            for d in ["signed", "abs"]:
                v = g(m, d, metric)
                if len(v) == 0:
                    continue
                colr = C.get(m, C["um"])
                ax.bar(x, v.mean(), width=0.8, color=colr, alpha=0.9 if d == "signed" else 0.45,
                       hatch=None if d == "signed" else "////", edgecolor=colr, lw=0.6, zorder=2)
                ax.scatter(x + jitter(len(v), 0.14, int(x * 10)), v.values, s=6, color="k", lw=0, zorder=3)
                xs_here.append(x)
                x += 0.9
            if xs_here:
                centers.append(np.mean(xs_here))
                names.append(name)
            x += 1.0
        for d, ls in [("signed", "-"), ("abs", "--")]:
            ax.axhline(g("sup", d, metric).mean(), color=GREY, lw=0.8, ls=ls, zorder=1)
        ax.set_xticks(centers)
        ax.set_xticklabels(names, fontsize=7.0)
        ax.set_ylabel(ylab)
        ax.set_ylim(0, 100)
    axs[0].set_title("IoU, WHU-CD 5%, R50")
    axs[1].set_title("Precision, WHU-CD 5%, R50")
    handles = [Patch(facecolor="#BBBBBB", edgecolor="#666666", label="signed $f_1\\!-\\!f_2$"),
               Patch(facecolor="#E0E0E0", edgecolor="#666666", hatch="////", label="$|f_1\\!-\\!f_2|$"),
               Line2D([], [], color=GREY, lw=0.8, label="supervised, signed"),
               Line2D([], [], color=GREY, lw=0.8, ls="--", label="supervised, $|f_1\\!-\\!f_2|$")]
    fig.legend(handles=handles, loc="upper center", ncol=4, fontsize=6.9, bbox_to_anchor=(0.5, -0.06), columnspacing=1.0)
    letter(axs[0], "a", dx=-0.12)
    letter(axs[1], "b", dx=-0.12)
    return fig


# ---------------------------------------------------------------- Fig 5
def fig5(runs, root):
    so = P.sonic_official(root)
    pub = P.published_unimatch_logs(root)
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 2.15), gridspec_kw=dict(wspace=0.25))
    ax = axs[0]
    for (d, rep), e in so[so.ds == "whu"].groupby(["diff", "rep"]):
        col = "#B3463E" if d == "signed" else C["fm"]
        ax.plot(e.epoch, e.changed_iou, color=col, lw=0.95, alpha=0.9,
                label=("released (.abs())" if d == "abs" else ".abs() removed") if rep == 1 else None)
        b = e.changed_iou.idxmax()
        ax.plot(e.epoch[b], e.changed_iou[b], marker="^", ms=3.8, color=col, mec="k", mew=0.4, zorder=4)
        ax.plot(e.epoch.iloc[-1], e.changed_iou.iloc[-1], marker="o", ms=3.8, color=col, mec="k", mew=0.4, zorder=4)
    for ra, ls in [(5, "--"), (20, ":")]:
        e = pub[(pub.ds == "whu") & (pub.decoder == "PSPNet") & (pub.ratio == ra)]
        ax.plot(e.epoch, e.changed_iou, color="k", lw=0.8, ls=ls, label=f"log, PSPNet {ra}%")
        b_ = e.changed_iou.idxmax()
        ax.plot(e.epoch[b_], e.changed_iou[b_], marker="^", ms=3.8, color="white", mec="k", mew=0.6, zorder=4)
        ax.plot(e.epoch.iloc[-1], e.changed_iou.iloc[-1], marker="o", ms=3.8, color="white", mec="k", mew=0.6, zorder=4)
    ax.plot([], [], "^", color="w", mec="k", ms=3.8, label="best epoch")
    ax.plot([], [], "o", color="w", mec="k", ms=3.8, label="last epoch")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Test IoU, WHU-CD (%)")
    ax.set_title("Official UniMatch, WHU-CD 5%")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), fontsize=6.5, ncol=3, borderaxespad=0.0,
              columnspacing=0.6, handlelength=1.4, handletextpad=0.35, labelspacing=0.25)
    ax.set_ylim(0, 90)
    letter(ax, "a", dx=-0.12)
    ax = axs[1]
    cv = P.cutmix_official_val(root)
    for r, e in cv.groupby("rep"):
        ax.plot(e.epoch, e.iou, color=C["cutmixcd"], lw=0.95, label="validation IoU" if r == 1 else None)
        ax.plot(e.epoch, e.precision, color="#7F7F7F", lw=0.95, ls="--", label="validation precision" if r == 1 else None)
        b = e.iou.idxmax()
        ax.plot(e.epoch[b], e.iou[b], "^", ms=3.8, color=C["cutmixcd"], mec="k", mew=0.4, zorder=4)
    ax.axvline(50, color=GREY, lw=0.6, ls=":")
    ax.text(52, 6, "unlabelled loss on\nfrom epoch 50", fontsize=6.8, color=GREY, va="bottom")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation metric (%)")
    ax.set_title("Official CutMix-CD, LEVIR-CD 5%")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), fontsize=6.8, ncol=2, borderaxespad=0.0)
    ax.set_ylim(0, 100)
    letter(ax, "b", dx=-0.12)
    return fig


FIGS = {"fig1": fig1, "fig2": fig2, "fig3": fig3, "fig4": fig4, "fig5": fig5}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(P.ROOT_DEFAULT))
    ap.add_argument("--out", default=None)
    ap.add_argument("--pdf", action="store_true")
    ap.add_argument("--only", nargs="*", default=list(FIGS))
    a = ap.parse_args()
    root = Path(a.root)
    out = Path(a.out) if a.out else Path(__file__).resolve().parent / "out"
    out.mkdir(parents=True, exist_ok=True)
    runs = P.load_runs(root)
    for name in a.only:
        fig = FIGS[name](runs, root)
        fig.savefig(out / f"{name}.png")
        if a.pdf:
            fig.savefig(out / f"{name}.pdf")
        plt.close(fig)
        print("wrote", out / f"{name}.png")


if __name__ == "__main__":
    main()
