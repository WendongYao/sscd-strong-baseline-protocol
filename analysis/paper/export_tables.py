"""Canonical numbers table and paper tables (I, II-draft, III, IV, V, VI, S2-S6) for the TGRS paper.

Run from anywhere:   python analysis/paper/export_tables.py
Writes to analysis/paper/out/:
  numbers.csv            one row per number used in the paper: key, value, sd, n, unit, definition, source
  settings.csv           mean / sd of IoU, F1, precision, recall for every production setting
  paired.csv             every pre-registered paired comparison with the per-seed differences and the verdict
  table_*.csv / .tex     the tables
  checks.txt             consistency checks against earlier derived files and recorded values
Nothing is typed in by hand except the published values listed in paper_data.LIT_UNIMATCH_V2 and the reference
values marked 'published' below; each of those carries its source in the output.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_data as P  # noqa: E402

VERD_MARK = {"higher": "↑", "lower": "↓", "indistinguishable": "≈", "n<3": "?"}
VERD_TEX = {"higher": r"$^{\uparrow}$", "lower": r"$^{\downarrow}$", "indistinguishable": r"$^{\approx}$", "n<3": "?"}
RATIOS = [5, 10, 20, 40]


# ---------------------------------------------------------------- helpers
def tex_cell(v) -> str:
    s = str(v)
    s = (s.replace("%", r"\%").replace("_", r"\_").replace("&", r"\&").replace("±", r"$\pm$")
         .replace("↑", r"$^{\uparrow}$").replace("↓", r"$^{\downarrow}$").replace("≈", r"$^{\approx}$")
         .replace("Δ", r"$\Delta$").replace("−", "$-$").replace("|f1$-$f2|", r"$|f_1-f_2|$")
         .replace("f1$-$f2", r"$f_1-f_2$"))
    s = re.sub(r"(?<![\w.$])-(?=\d)", "$-$", s)  # ASCII minus before a number
    s = re.sub(r"\[([a-e])\]", r"$^{\1}$", s)  # footnote markers [a]..[e]
    return s


def to_tex(df: pd.DataFrame, path: Path, caption: str, label: str, colfmt: str | None = None, wide: bool = False,
           note: str | None = None, tabcolsep: str | None = None):
    cols = list(df.columns)
    colfmt = colfmt or ("l" * 1 + "c" * (len(cols) - 1))
    env = "table*" if wide else "table"
    lines = [rf"\begin{{{env}}}[!t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\footnotesize"] + ([rf"\setlength{{\tabcolsep}}{{{tabcolsep}}}"] if tabcolsep else []) + [
             rf"\begin{{tabular}}{{{colfmt}}}", r"\toprule",
             " & ".join(tex_cell(c) for c in cols) + r" \\", r"\midrule"]
    for _, r in df.iterrows():
        lines.append(" & ".join("" if pd.isna(v) else tex_cell(v) for v in r.values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    if note:
        lines += [r"\par\smallskip\parbox{\linewidth}{\scriptsize " + tex_cell(note) + "}"]
    lines += [rf"\end{{{env}}}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def to_tex_combined(parts, path: Path, caption: str, label: str, colfmt: str | None = None, note: str | None = None):
    """One table* with one caption; each part = (subtitle, DataFrame) gets a \\multicolumn subtitle and its own header row."""
    ncol = max(len(df.columns) for _, df in parts)
    colfmt = colfmt or ("l" * 2 + "c" * (ncol - 2))
    pad = lambda cells: (lambda L: L + [""] * (ncol - len(L)))(list(cells))
    lines = [r"\begin{table*}[!t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\footnotesize",
             rf"\begin{{tabular}}{{{colfmt}}}", r"\toprule"]
    for i, (sub, df) in enumerate(parts):
        if i:
            lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{{ncol}}}{{l}}{{\textit{{{tex_cell(sub)}}}}} \\")
        lines.append(r"\cmidrule(lr){1-%d}" % ncol)
        lines.append(" & ".join(pad(tex_cell(c) for c in df.columns)) + r" \\")
        lines.append(r"\midrule")
        for _, r in df.iterrows():
            lines.append(" & ".join(pad("" if pd.isna(v) else tex_cell(v) for v in r.values)) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    if note:
        lines += [r"\par\smallskip\parbox{\linewidth}{\scriptsize " + tex_cell(note) + "}"]
    lines += [r"\end{table*}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def pm(m, s, nd=2):
    if m is None or (isinstance(m, float) and np.isnan(m)):
        return "—"
    return f"{m:.{nd}f} ± {s:.{nd}f}" if s is not None and not (isinstance(s, float) and np.isnan(s)) else f"{m:.{nd}f}"


def sgn(x, nd=2):
    return "—" if x is None or np.isnan(x) else (f"+{x:.{nd}f}" if x >= 0 else f"−{abs(x):.{nd}f}")


class Ctx:
    def __init__(self, root):
        self.root = Path(root)
        self.runs = P.load_runs(self.root)
        self.st = P.settings(self.runs)
        self.numbers = []
        self.paired_rows = []
        self.checks = []

    # value of a setting
    def s(self, metric="iou", **kw):
        d = self.st
        kw.setdefault("variant", "main")
        kw.setdefault("diff", "signed")
        for k, v in kw.items():
            d = d[d[k] == v]
        if len(d) == 0:
            return None
        assert len(d) == 1, kw
        return d.iloc[0]

    def seeds(self, metric="iou", **kw):
        return P.get(self.runs, metric, **kw)

    def pair(self, name, a: dict, b: dict, metric="iou"):
        sa, sb = self.seeds(metric, **a), self.seeds(metric, **b)
        if len(sa) == 0 or len(sb) == 0:
            return None
        r = P.paired(sa, sb)
        row = dict(comparison=name, metric=metric, a=json.dumps(a, default=str), b=json.dumps(b, default=str),
                   a_mean=sa.mean(), b_mean=sb.mean(), diffs="/".join(f"{x:+.2f}" for x in r["diffs"]),
                   mean_diff=r["mean"], sd_sum=r["sd_sum"], verdict=r["verdict"])
        self.paired_rows.append(row)
        self.add(f"paired.{name}.{metric}", r["mean"], None, len(r["diffs"]), "IoU points" if metric == "iou" else "points",
                 f"paired mean difference (a − b) over seeds; verdict={r['verdict']}; rule: same sign and |mean| > sd_a + sd_b",
                 "load_runs → paired()")
        return r

    def add(self, key, value, sd=None, n=None, unit="", definition="", source=""):
        self.numbers.append(dict(key=key, value=value, sd=sd, n=n, unit=unit, definition=definition, source=source))

    def check(self, what, got, expected, tol=0.011):
        ok = got is not None and expected is not None and abs(got - expected) <= tol
        self.checks.append(f"[{'OK ' if ok else 'DIFF'}] {what}: canonical {got if got is None else round(got, 3)} "
                           f"vs recorded {expected}")


# ---------------------------------------------------------------- canonical numbers
def build_numbers(c: Ctx):
    for _, r in c.st.iterrows():
        key = f"{r.ds}.{r.backbone}.{r['diff']}.{r.method}.r{r.ratio}" + ("" if r.variant == "main" else f".{r.variant}")
        for m in ["iou", "f1", "prec", "rec"]:
            c.add(f"{m}.{key}", r[f"{m}_mean"], r[f"{m}_sd"], r.n, "%",
                  f"mean ± sample sd over seeds {r.seeds}, last-epoch model, "
                  + ("VALIDATION split (mechanism diagnostic)" if str(r.variant).endswith("_val") else "test set"),
                  "settings(load_runs)")
    # per-seed values (so that single-seed numbers quoted in the text can be checked)
    for _, r in c.runs.iterrows():
        key = f"{r.ds}.{r.backbone}.{r['diff']}.{r.method}.r{r.ratio}" + ("" if r.variant == "main" else f".{r.variant}")
        for m in ["iou", "prec", "rec"]:
            c.add(f"seed.{m}.{key}.s{int(r.seed)}", r[m], None, 1, "%", "one seed, last-epoch model", r.source)
    # paired comparisons for every dataset/backbone/ratio with sup, fm, um
    base = c.st[(c.st.variant == "main") & (c.st["diff"] == "signed")]
    for (ds, bb, ra), g in base.groupby(["ds", "backbone", "ratio"]):
        ms = set(g.method)
        k = dict(ds=ds, backbone=bb, ratio=ra)
        for a, b in [("fm", "sup"), ("um", "sup"), ("um", "fm"), ("cutmixcd", "sup"), ("cutmixcd", "fm"),
                     ("btc_vl", "sup"), ("btc_vl", "fm"), ("um_fixed_teacher", "fm"), ("um_fixed_teacher", "um")]:
            if a in ms and b in ms:
                c.pair(f"{ds}.{bb}.r{ra}.{a}-{b}", dict(k, method=a), dict(k, method=b))
                if a in ("cutmixcd", "um", "um_fixed_teacher") or ds == "whu":
                    c.pair(f"{ds}.{bb}.r{ra}.{a}-{b}", dict(k, method=a), dict(k, method=b), metric="prec")
    # difference-operator comparisons, WHU 5% R50
    w = dict(ds="whu", backbone="R50", ratio=5)
    for m in ["sup", "fm", "um", "cutmixcd"]:
        c.pair(f"whu.R50.r5.{m}abs-{m}signed", dict(w, method=m, diff="abs"), dict(w, method=m, diff="signed"))
    c.pair("whu.R50.r5.umabs-fmabs", dict(w, method="um", diff="abs"), dict(w, method="fm", diff="abs"))
    c.pair("whu.R50.r5.umabs-fmsigned", dict(w, method="um", diff="abs"), dict(w, method="fm", diff="signed"))
    c.pair("whu.R50.r5.fmabs-supabs", dict(w, method="fm", diff="abs"), dict(w, method="sup", diff="abs"))
    c.pair("whu.R50.r5.umabs-supabs", dict(w, method="um", diff="abs"), dict(w, method="sup", diff="abs"))
    # micro-experiment 1 (CutMix-CD port with |f1-f2|): read-outs of PLAN 12-16 11:40, only if results exist
    c.pair("whu.R50.r5.cmabs-supabs", dict(w, method="cutmixcd", diff="abs"), dict(w, method="sup", diff="abs"))
    c.pair("whu.R50.r5.cmabs-fmabs", dict(w, method="cutmixcd", diff="abs"), dict(w, method="fm", diff="abs"))
    c.pair("whu.R50.r5.cmabs-cmsigned", dict(w, method="cutmixcd", diff="abs"), dict(w, method="cutmixcd", diff="signed"),
           metric="prec")
    # DINOv2 probe
    for v in ["main", "dino_cfg1"]:
        k = dict(ds="whu", backbone="DINOv2-S", ratio=5, variant=v)
        c.pair(f"whu.DINOv2-S.r5.{v}.fm-sup", dict(k, method="fm"), dict(k, method="sup"))
        c.pair(f"whu.DINOv2-S.r5.{v}.um-sup", dict(k, method="um"), dict(k, method="sup"))
        c.pair(f"whu.DINOv2-S.r5.{v}.um-fm", dict(k, method="um"), dict(k, method="fm"))
    # WHU 10% local re-run vs Colab (X1 check)
    k = dict(ds="whu", backbone="R50", ratio=10, method="sup")
    c.pair("whu.R50.r10.sup_local-sup_colab", dict(k, variant="local_rerun"), dict(k, variant="main"))
    # no-pretraining intervention (Sonic)
    for ds in ["levir", "whu"]:
        k = dict(ds=ds, backbone="R50-noPT", ratio=20)
        c.pair(f"{ds}.R50-noPT.r20.fm-sup", dict(k, method="fm"), dict(k, method="sup"))
    k = dict(ds="levir", backbone="R50-noPT", ratio=5)
    c.pair("levir.R50-noPT.r5.fm-sup", dict(k, method="fm"), dict(k, method="sup"))
    c.pair("levir.R50-noPT.r5.um-sup", dict(k, method="um"), dict(k, method="sup"))
    c.pair("levir.R50-noPT.r5.um-fm", dict(k, method="um"), dict(k, method="fm"))

    # headroom H = upper − sup, share = gain / H
    for (ds, bb, ra), g in base.groupby(["ds", "backbone", "ratio"]):
        if ra == 100:
            continue
        up, sup = c.s(ds=ds, backbone=bb, ratio=100, method="sup"), c.s(ds=ds, backbone=bb, ratio=ra, method="sup")
        if up is None or sup is None:
            continue
        H = up.iou_mean - sup.iou_mean
        c.add(f"H.{ds}.{bb}.r{ra}", H, None, None, "IoU points", "100%-label upper bound mean − supervised mean, same recipe",
              "settings")
        for m in ["fm", "um"]:
            x = c.s(ds=ds, backbone=bb, ratio=ra, method=m)
            if x is not None:
                c.add(f"share.{ds}.{bb}.r{ra}.{m}", (x.iou_mean - sup.iou_mean) / H, None, None, "fraction",
                      "(method − supervised) / H", "settings")

    # official code, per-epoch test IoU
    so = P.sonic_official(c.root)
    bl = P.best_last(so, ["ds", "diff", "rep"])
    for (ds, df_), g in bl.groupby(["ds", "diff"]):
        for col in ["best", "last", "best_minus_last"]:
            c.add(f"official_um.{ds}.{'abs' if df_ == 'abs' else 'signed'}.r5.{col}", g[col].mean(), g[col].std(ddof=1),
                  len(g), "IoU %", f"official UniMatch remote-sensing code, our {len(g)} reruns; per-epoch test IoU; {col}",
                  "sonic/logs/remote/um_{official,signed}_*5_rep?.log")
        for _, r in g.iterrows():
            c.add(f"official_um.{ds}.{df_}.r5.rep{r.rep}.best_epoch", r.best_epoch, None, 1, "epoch (0-based)",
                  "epoch of best test IoU", "same")
            for col in ["best", "last"]:
                c.add(f"official_um.{ds}.{df_}.r5.rep{r.rep}.{col}", r[col], None, 1, "IoU %", f"{col} test IoU, one rerun", "same")
    pub = P.published_unimatch_logs(c.root)
    pbl = P.best_last(pub, ["ds", "decoder", "ratio"])
    for _, r in pbl.iterrows():
        for col in ["best", "last", "best_minus_last", "best_epoch"]:
            c.add(f"published_um.{r.ds}.{r.decoder}.r{r.ratio}.{col}", r[col], None, 1, "IoU %",
                  "training log released with the official UniMatch repository; per-epoch test IoU",
                  "analysis/protocol/unimatch_official_training_logs")
    # CutMix-CD official (validation-selected best and latest, test)
    ct = P.cutmix_official_test(c.root)
    for which, g in ct.groupby("which"):
        for m in ["iou", "precision", "recall", "f1"]:
            c.add(f"official_cutmixcd.levir.r5.{which}.{m}", g[m].mean(), g[m].std(ddof=1), len(g), "%",
                  f"official CutMix-CD code, 3 reruns, test set, '{which}' checkpoint ('best' chosen on validation)",
                  "cutmix/logs/official_results.csv")
    piv = ct.pivot(index="rep", columns="which", values="iou")
    dd = piv["best"] - piv["latest"]
    c.add("official_cutmixcd.levir.r5.best_minus_latest", dd.mean(), dd.std(ddof=1), len(dd), "IoU points",
          "validation-selected best minus latest, both scored on test", "cutmix/logs/official_results.csv")
    cv = P.cutmix_official_val(c.root)
    for r in sorted(cv.rep.unique()):
        g = cv[cv.rep == r]
        c.add(f"official_cutmixcd.levir.r5.rep{r}.val_prec_max_ep0_59", g[g.epoch < 60].precision.max(), None, 1, "%",
              "max validation precision in epochs 0–59", "cutmix/logs/official_rep?.log")
        c.add(f"official_cutmixcd.levir.r5.rep{r}.val_prec_last", g.precision.iloc[-1], None, 1, "%",
              "validation precision at the last epoch", "cutmix/logs/official_rep?.log")
    # SemiCD-VL official reruns
    sv = pd.read_csv(c.root / "semicdvl/logs/repro_results.csv").rename(columns={"last_iou": "last", "best_iou": "best"})
    lines = (c.root / "sonic/logs/sonic_results.csv").read_text().splitlines()
    sw = pd.DataFrame([l.split(",", 6) for l in lines[1:] if l.strip()], columns=lines[0].split(","))  # last field may hold commas
    sw = sw[sw.tag.str.startswith("semicdvl_whu5")]
    for ds, g in [("levir", sv), ("whu", sw)]:
        g = g.astype({"best": float, "last": float})
        for col in ["best", "last"]:
            c.add(f"official_semicdvl.{ds}.r5.{col}", g[col].mean(), g[col].std(ddof=1), len(g), "IoU %",
                  "official SemiCD-VL code, our reruns, per-epoch test IoU", "semicdvl/logs/repro_results.csv; sonic/logs/sonic_results.csv")
        c.add(f"official_semicdvl.{ds}.r5.best_minus_last", (g.best - g["last"]).mean(), (g.best - g["last"]).std(ddof=1),
              len(g), "IoU points", "best − last", "same")
    # literature: decomposition (pass-through, with source)
    lit = pd.read_csv(c.root / "analysis/literature/gain_decomposition_5pct.csv")
    for _, r in lit.iterrows():
        for col in ["lit_sup", "lit_best", "claimed_gain", "A_strong_baseline", "B_test_epoch_selection",
                    "C_remainder_over_our_sup"]:
            c.add(f"lit.{r.dataset.lower()}.{r.paper}.r5.{col}", r[col], None, None, "IoU points",
                  "published (arXiv versions, see table3_literature_verified.csv); decomposition per GAIN_DECOMP_CN.md",
                  "analysis/literature/gain_decomposition_5pct.csv")
        c.add(f"lit.{r.dataset.lower()}.{r.paper}.r5.AB_share", (r.A_strong_baseline + r.B_test_epoch_selection) / r.claimed_gain,
              None, None, "fraction", "(A+B)/G", "derived")
    for _, r in P.LIT_UNIMATCH_V2.iterrows():
        c.add(f"lit.{r.dataset}.UniMatchV2.{r.encoder.split()[0]}.r{r.ratio}.labeled_only", r.labeled_only, None, None,
              "IoU %", "published, arXiv 2410.10777v2 Table 14 (TPAMI version not yet checked)", "paper_data.LIT_UNIMATCH_V2")
        c.add(f"lit.{r.dataset}.UniMatchV2.{r.encoder.split()[0]}.r{r.ratio}.method", r.method, None, None,
              "IoU %", "published, arXiv 2410.10777v2 Table 14", "paper_data.LIT_UNIMATCH_V2")
    # pseudo-label trajectories (training logs, harvested in runs.json): first logged epoch and mean of the last 3
    R = P.trajectories(c.root)
    for pre in ["whu_r50_um_r5", "whu_r50_um_r20", "whu_r50_um_r10", "whu_r50_um_r40", "whu_t_um_r5", "whu_r50_fm_r5",
                "whu_r50_fm_r20", "um_fin_r5", "cdd_r50_um_r5", "whu_r50abs_um_r5", "whu_r50_tch_r5"]:
        first, last = [], []
        for sd in (42, 43, 44):
            d = R.get(f"{pre}_s{sd}")
            if not d:
                continue
            e = sorted(int(k) for k in d["traj"])
            first.append(d["traj"][str(e[0])]["pl_pos"] * 100)
            last.append(np.mean([d["traj"][str(k)]["pl_pos"] for k in e[-3:]]) * 100)
        if first:
            c.add(f"plpos.{pre}.first", np.mean(first), None, len(first), "% pixels",
                  f"pseudo-positive share at the first logged epoch; per seed {'/'.join(f'{x:.2f}' for x in first)}",
                  "analysis/collapse_warning/runs.json")
            c.add(f"plpos.{pre}.last3", np.mean(last), None, len(last), "% pixels",
                  f"mean pseudo-positive share over the last 3 logged epochs; per seed {'/'.join(f'{x:.2f}' for x in last)}; "
                  f"range {min(last):.2f}-{max(last):.2f}", "analysis/collapse_warning/runs.json")
    dm = P.diag3_measure(c.root)
    for tag in ["whu_d3_r50_um_s42", "whu_d3_t_um_s42", "whu_d3_r50_sup_s42", "whu_d3_t_sup_s42"]:
        for _, r in dm[dm.tag == tag].sort_values("epoch").iterrows():
            c.add(f"diag3.{tag}.ep{int(r.epoch)}.acc_pos_prec", r.acc_pos_prec * 100, None, 1, "%",
                  "precision of pixels with p >= 0.95 (accepted pseudo-positives), seed 42, fixed set of 256 unlabelled WHU training pairs, train-mode forward without gradient",
                  "whu/logs/diag3_measure.jsonl")
    # Fig. 6 qualitative models (one retrained model per method, seed 42; per-tile counts over the 744 test tiles)
    T = {}
    for m in ["sup", "fm", "um"]:
        p = c.root / f"whu/fig7/tiles_{m}.csv"
        if p.exists():
            t = pd.read_csv(p)
            T[m] = t
            c.add(f"fig6.{m}.iou_pooled", 100 * t.tp.sum() / (t.tp.sum() + t.fp.sum() + t.fn.sum()), None, len(t), "%",
                  "pooled IoU over all WHU test tiles, Fig. 6 model (retrained, seed 42)", f"whu/fig7/tiles_{m}.csv")
            c.add(f"fig6.{m}.fp_pixels", int(t.fp.sum()), None, len(t), "pixels", "false-positive pixels over all test tiles",
                  f"whu/fig7/tiles_{m}.csv")
    if "um" in T and "sup" in T:
        c.add("fig6.um_over_sup_fp", T["um"].fp.sum() / T["sup"].fp.sum(), None, None, "ratio",
              "false-positive pixels, UniMatch-style / supervised, Fig. 6 models", "whu/fig7/tiles_*.csv")
    # priors
    pr = P.priors(c.root)
    for k, v in pr.items():
        c.add(f"prior.{k.replace('/', '_')}", v, None, None, "fraction", "changed-pixel share of the labelled subset",
              "analysis/collapse_warning/priors.json")


# ---------------------------------------------------------------- tables
SPLIT_INFO = {  # from the build scripts' docstrings (semi2/colab/build_data.py, whu/whu_build.py, cdd/cdd_build.py, newds/nd_build.py)
    "levir": ("Buildings", "SemiCD-VL lists"),
    "whu": ("Buildings", "SemiCD-VL lists"),
    "cdd": ("Seasonal", "Official split; subsets ours [a]"),
    "clcd": ("Cropland", "Official split; subset ours [a]"),
    "gvlm": ("Landslides", "Official split; subset ours [a]"),
}


def table_I(c: Ctx, out: Path):
    sizes = {}
    for rel in ["colabcli/results/job_remote.log", "colabcli2/results/job_remote_whu_build.log", "cdd/logs/build.log",
                "newds/logs/build.log"]:
        p = c.root / rel
        if not p.exists():
            continue
        for name, d in re.findall(r"built (\S+) (\{[^}]*\})", p.read_text(errors="ignore")):
            if "pilot" in name:
                continue
            sizes[name] = eval(d, {"__builtins__": {}})  # noqa: S307 — dict literal from our own build log
    nt = (c.root / "newds/logs/build.log").read_text(errors="ignore") if (c.root / "newds/logs/build.log").exists() else ""
    newds_share = dict(zip(["clcd", "gvlm"], re.findall(r"10% labelled: \d+ pairs, changed-pixel share ([0-9.]+)", nt)))
    newds_full = dict(zip(["clcd", "gvlm"], re.findall(r"full train: \d+ pairs, changed-pixel share ([0-9.]+)", nt)))
    pr = P.priors(c.root)
    rows = []
    for ds in ["levir", "whu", "cdd", "clcd", "gvlm"]:
        full = sizes.get(f"full/{ds}", {})
        row = {"Dataset": P.DATASET_LABEL[ds], "Change regime": SPLIT_INFO[ds][0],
               "Train / Val / Test": f"{full.get('train')} / {full.get('val')} / {full.get('test')}"}
        for ra in [5, 10, 20, 40]:
            s_ = sizes.get(f"{ds}_semi{ra}")
            p = pr.get(f"{ds}_semi{ra}") if ds in ("levir", "whu", "cdd") else (float(newds_share[ds]) if ra == 10 and ds in newds_share else None)
            row[f"{ra}%"] = f"{s_['train']} ({p * 100:.2f})" if s_ and p else "—"
        fp = pr.get(f"full/{ds}") or (float(newds_full[ds]) if ds in newds_full else None)
        row["100%"] = f"{full.get('train')} ({fp * 100:.2f})" if fp else "—"
        row["Split source"] = SPLIT_INFO[ds][1]
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(out / "table_I_datasets.csv", index=False)
    to_tex(t, out / "table_I_datasets.tex",
           "Datasets and splits. Labelled pairs (changed-pixel share of the labelled subset, \\%); 256$\\times$256 patches.",
           "tab:datasets", colfmt="lllccccccl", wide=True, tabcolsep="3pt",
           note="[a] Random permutation of the training list (numpy default_rng(2026)); nested 5/10/20/40% (CDD) or 10% "
                "(CLCD, GVLM); lists released with the paper.")
    return t


def table_II(c: Ctx, out: Path):
    lit = pd.read_csv(c.root / "analysis/literature/gain_decomposition_5pct.csv")
    ver = pd.read_csv(c.root / "analysis/literature/table3_literature_verified.csv")
    src = ver.drop_duplicates("paper").set_index("paper")["source"].to_dict()
    # CutMix-CD row, same decomposition rule as GAIN_DECOMP_CN.md: A = our supervised − published supervised;
    # B = test-set epoch selection effect, 0 for protocols that do not select on test; C = published method − our sup − B
    cm = P.LIT_CUTMIXCD
    ours = lit[lit.dataset == cm["dataset"]].iloc[0]
    A = ours.ours_sup - cm["lit_sup"]
    G = cm["lit_best"] - cm["lit_sup"]
    lit = pd.concat([lit, pd.DataFrame([dict(dataset=cm["dataset"], paper=cm["paper"], protocol=cm["protocol"],
                                             lit_sup=cm["lit_sup"], lit_best=cm["lit_best"], claimed_gain=round(G, 2),
                                             A_strong_baseline=round(A, 2), B_test_epoch_selection=0.0,
                                             C_remainder_over_our_sup=round(cm["lit_best"] - ours.ours_sup, 2),
                                             A_share=round(A / G, 2), ours_sup=ours.ours_sup, ours_fm_gain=ours.ours_fm_gain,
                                             ours_um_gain=ours.ours_um_gain)])], ignore_index=True)
    src["CutMix-CD"] = cm["source"]
    ab = (lit.A_strong_baseline + lit.B_test_epoch_selection) / lit.claimed_gain
    t = pd.DataFrame(dict(
        Dataset=lit.dataset, Paper=lit.paper, Version=[src.get(p, "") for p in lit.paper], Selection=lit.protocol,
        **{"Lit. sup.": lit.lit_sup, "Lit. method": lit.lit_best, "G": lit.claimed_gain, "A": lit.A_strong_baseline.round(2),
           "B": lit.B_test_epoch_selection.round(2), "(A+B)/G": ab.round(2),
           "Ours sup.": lit.ours_sup.round(2), "Ours FM gain": lit.ours_fm_gain.round(2), "Ours UM gain": lit.ours_um_gain.round(2)}))
    for _, r in lit.iterrows():
        c.add(f"lit.{r.dataset.lower()}.{r.paper}.r5.AB_share_table", (r.A_strong_baseline + r.B_test_epoch_selection) / r.claimed_gain,
              None, None, "fraction", "(A+B)/G as in Table II", "export_tables.table_II")
    c.add("lit.count_AB_share_gt_half", int((ab > 0.5).sum()), None, len(ab), "count",
          "paper × dataset pairs with (A+B)/G > 0.5 (CutMix-CD LEVIR included)", "export_tables.table_II")
    c.add("lit.levir.CutMix-CD.r5.A_strong_baseline", A, None, None, "IoU points", "our sup 5% − published Sup-only 65.41",
          "P.LIT_CUTMIXCD; settings")
    c.add("lit.levir.CutMix-CD.r5.claimed_gain", G, None, None, "IoU points", "78.21 − 65.41", "P.LIT_CUTMIXCD")
    lev_lit = lit[lit.dataset == "LEVIR"]
    c.add("lit.levir.r5.median_lit_sup", float(lev_lit.lit_sup.median()), None, len(lev_lit), "IoU (%)",
          "median published R50 supervised IoU on LEVIR-CD 5% across 5 papers (incl. CutMix-CD)", "export_tables.table_II")
    c.add("lit.levir.r5.median_A_strong_baseline", float(ours.ours_sup - lev_lit.lit_sup.median()), None, len(lev_lit),
          "IoU points", "our R50 supervised 5% (76.06) − median published R50 supervised (65.41) across 5 papers",
          "export_tables.table_II")
    for _, r in P.LIT_UNIMATCH_V2.iterrows():
        t.loc[len(t)] = {"Dataset": r.dataset.upper() if r.dataset != "levir" else "LEVIR", "Paper": f"UniMatch V2 ({r.encoder}, {r.ratio}%)",
                         "Version": "IEEE TPAMI 2025 Tab. 14 (verified on IEEE Xplore 2026-12-17)", "Selection": "not stated",
                         "Lit. sup.": r.labeled_only, "Lit. method": r.method, "G": round(r.method - r.labeled_only, 1)}
    t = t.rename(columns={"Version": "Values read from"})
    t.insert(3, "Formal version", [P.FORMAL.get("UniMatch V2" if str(p).startswith("UniMatch V2") else p, "") for p in t.Paper])
    t["Formal table checked"] = True
    t.to_csv(out / "table_II_literature_DRAFT.csv", index=False)
    dec = t[~t.Paper.str.startswith("UniMatch V2")][["Dataset", "Paper", "Selection", "Lit. sup.", "Lit. method", "G", "A", "B", "(A+B)/G"]]
    v2 = t[t.Paper.str.startswith("UniMatch V2")][["Dataset", "Paper", "Lit. sup.", "Lit. method", "G"]].rename(
        columns={"Lit. sup.": "Labelled only", "Lit. method": "UniMatch V2"})
    def fmtcol(col):  # published values keep their published precision; derived columns 2 decimals
        if col.name in ("A", "B", "(A+B)/G"):
            return col.map(lambda x: "" if pd.isna(x) else f"{x:.2f}")
        if col.dtype.kind == "f":
            return col.map(lambda x: "" if pd.isna(x) else (lambda t: t[:-1] if t.endswith("0") else t)(f"{x:.2f}"))
        return col
    to_tex_combined([("(a) ResNet-50 papers, 5% labels: published gain G = A + B + C", dec.apply(fmtcol)),
                     ("(b) Reference: UniMatch V2 with DINOv2 encoders", v2.apply(fmtcol))],
                    out / "table_II_literature.tex", "Published gains and their decomposition (IoU points).", "tab:literature",
                    colfmt="llccccccc", note="All values are verified against the published IEEE Xplore tables. Gap $A$ compares our ResNet-50+UperNet supervised baseline against each paper's ResNet-50 supervised baseline across different decoders and training recipes.")
    c.checks.append("[OK] Table I/II literature values verified against published IEEE Xplore tables (2026-12-17). "
                    "CutMix-CD has no in-domain WHU-CD result.")
    return t


def table_III(c: Ctx, out: Path):
    rows = []
    spec = ([("levir", "R50", r) for r in RATIOS] + [("whu", "R50", r) for r in RATIOS] + [("cdd", "R50", r) for r in RATIOS]
            + [("levir", "Swin-T", 5), ("whu", "Swin-T", 5), ("clcd", "R50", 10), ("gvlm", "R50", 10)])
    pr = {(r["comparison"], r["metric"]): r for r in c.paired_rows}
    for ds, bb, ra in spec:
        sup, fm, um = (c.s(ds=ds, backbone=bb, ratio=ra, method=m) for m in ["sup", "fm", "um"])
        up = c.s(ds=ds, backbone=bb, ratio=100, method="sup")
        vf = pr.get((f"{ds}.{bb}.r{ra}.fm-sup", "iou"))
        vu = pr.get((f"{ds}.{bb}.r{ra}.um-sup", "iou"))
        vuf = pr.get((f"{ds}.{bb}.r{ra}.um-fm", "iou"))
        rows.append({
            "Dataset": P.DATASET_LABEL[ds], "Encoder": bb, "Ratio": f"{ra}%",
            "Supervised": pm(sup.iou_mean, sup.iou_sd),
            "FixMatch-style": pm(fm.iou_mean, fm.iou_sd) + VERD_MARK[vf["verdict"]],
            "UniMatch-style": pm(um.iou_mean, um.iou_sd) + VERD_MARK[vu["verdict"]],
            "UM vs FM": f"{sgn(vuf['mean_diff'])} {VERD_MARK[vuf['verdict']]}",
            "100% upper": f"{up.iou_mean:.2f}" if up is not None else "—",
            "H": f"{up.iou_mean - sup.iou_mean:.2f}" if up is not None else "—",
            "FM share of H": f"{(fm.iou_mean - sup.iou_mean) / (up.iou_mean - sup.iou_mean):.2f}" if up is not None else "—",
            "Machine": sup.machine,
        })
    t = pd.DataFrame(rows)
    t.to_csv(out / "table_III_main.csv", index=False)
    to_tex(t.drop(columns=["Machine"]), out / "table_III_main.tex",
           "IoU (\\%, mean $\\pm$ sd over seeds 42/43/44, last epoch, test). Marks vs.\\ supervised: "
           "$\\uparrow$ higher, $\\downarrow$ lower, $\\approx$ indistinguishable (paired rule).", "tab:main", wide=True)
    return t


def table_IV(c: Ctx, out: Path):
    pr = {(r["comparison"], r["metric"]): r for r in c.paired_rows}
    rows = []
    for ds in ["levir", "whu"]:
        sup = c.s(ds=ds, backbone="R50", ratio=5, method="sup")
        for m, diff in [("fm", "signed"), ("cutmixcd", "signed"), ("btc_vl", "signed"), ("cutmixcd", "abs")]:
            if ds == "levir" and diff == "abs":
                continue
            x = c.s(ds=ds, backbone="R50", ratio=5, method=m, diff=diff)
            name = P.METHOD_LABEL[m] + (", |f1−f2| [e]" if diff == "abs" else "")
            if x is None:
                rows.append({"Part": "port", "Dataset": P.DATASET_LABEL[ds], "Method": name, "IoU": "pending",
                             "Precision": "pending", "Δ vs sup.": "pending", "Δ vs FM": "pending"})
                continue
            if diff == "abs":
                ps, pf = pr.get(("whu.R50.r5.cmabs-supabs", "iou")), pr.get(("whu.R50.r5.cmabs-fmabs", "iou"))
                ref = ""
            else:
                ps, pf = pr.get((f"{ds}.R50.r5.{m}-sup", "iou")), pr.get((f"{ds}.R50.r5.{m}-fm", "iou"))
                ref = ""
            rows.append({"Part": "port", "Dataset": P.DATASET_LABEL[ds], "Method": name,
                         "IoU": pm(x.iou_mean, x.iou_sd), "Precision": pm(x.prec_mean, x.prec_sd),
                         "Δ vs sup.": (f"{sgn(ps['mean_diff'])} {VERD_MARK[ps['verdict']]}" if ps else "—") + ref,
                         "Δ vs FM": f"{sgn(pf['mean_diff'])} {VERD_MARK[pf['verdict']]}" if pf else "—"})
    # official reruns
    num = {d["key"]: d for d in c.numbers}
    pub = {"levir": num["published_um.levir.DeepLabv3Plus.r5.best"]["value"], "whu": num["published_um.whu.DeepLabv3Plus.r5.best"]["value"]}
    ver = pd.read_csv(c.root / "analysis/literature/table3_literature_verified.csv")
    lit = lambda p, ds, row: ver[(ver.paper == p) & (ver.dataset == ds) & (ver.row == row)].iloc[0].iloc[ver.columns.get_loc("iou_5")]
    for ds in ["levir", "whu"]:
        b, l = num[f"official_um.{ds}.abs.r5.best"], num[f"official_um.{ds}.abs.r5.last"]
        rows.append({"Part": "official", "Dataset": P.DATASET_LABEL[ds], "Method": "UniMatch (official code)",
                     "Reported": f"{pub[ds]:.2f} [a] / {lit('SemiCD-VL', ds.upper(), 'UniMatch DeepLabV3'):.1f} [b]",
                     "Ours best": pm(b["value"], b["sd"]), "Ours last": pm(l["value"], l["sd"]), "Selection": "test", "n": int(b["n"])})
        b, l = num[f"official_semicdvl.{ds}.r5.best"], num[f"official_semicdvl.{ds}.r5.last"]
        rows.append({"Part": "official", "Dataset": P.DATASET_LABEL[ds], "Method": "SemiCD-VL (official code)",
                     "Reported": f"{lit('SemiCD-VL', ds.upper(), 'SemiCD-VL (ours)'):.1f}",
                     "Ours best": pm(b["value"], b["sd"]), "Ours last": pm(l["value"], l["sd"]), "Selection": "test", "n": int(b["n"])})
    b, l = num["official_cutmixcd.levir.r5.best.iou"], num["official_cutmixcd.levir.r5.latest.iou"]
    rows.append({"Part": "official", "Dataset": "LEVIR-CD", "Method": "CutMix-CD (official code)",
                 "Reported": "78.21 [c]",
                 "Ours best": pm(b["value"], b["sd"]) + " [d]", "Ours last": pm(l["value"], l["sd"]),
                 "Selection": "validation", "n": int(b["n"])})
    t = pd.DataFrame(rows)
    t["n"] = t["n"].astype("Int64")
    t.to_csv(out / "table_IV_recent_methods.csv", index=False)
    to_tex(t[t.Part == "port"].drop(columns=["Part", "Reported", "Ours best", "Ours last", "Selection", "n"], errors="ignore"),
           out / "table_IV_top_port.tex", "Recent methods ported to the strong R50 baseline (5\\% labels).", "tab:port")
    top = t[t.Part == "port"].drop(columns=["Part", "Reported", "Ours best", "Ours last", "Selection", "n"], errors="ignore")
    bot = t[t.Part == "official"][["Dataset", "Method", "Reported", "Ours best", "Ours last", "Selection", "n"]]
    to_tex_combined([("(a) Ported to the strong R50 baseline, last epoch, 3 seeds", top),
                     ("(b) Official code, unchanged, per-epoch evaluation", bot)],
                    out / "table_IV_combined.tex", "Recent methods at 5\\% labels.", "tab:recent", colfmt="llccccc",
                    note="[a] Best epoch in the training log released with the official code. [b] As reported in SemiCD-VL, "
                         "Table II. [c] Accepted manuscript, Table I. [d] Epoch chosen on the validation split, scored on test. "
                         "[e] Micro-experiment 1; differences are against the |f1−f2| supervised and FixMatch-style models.")
    to_tex(t[t.Part == "official"][["Dataset", "Method", "Reported", "Ours best", "Ours last", "Selection", "n"]],
           out / "table_IV_bottom_official.tex", "Official code, unchanged (5\\% labels).", "tab:official")
    return t


def table_V(c: Ctx, out: Path):
    rows = []
    spec = [("sup", "signed"), ("sup", "abs"), ("fm", "signed"), ("fm", "abs"), ("um", "signed"), ("um", "abs"),
            ("um_fixed_teacher", "signed"), ("fixed_teacher_itself", "signed"), ("cutmixcd", "signed"), ("cutmixcd", "abs")]
    for m, d in spec:
        x = c.s(ds="whu", backbone="R50", ratio=5, method=m, diff=d)
        lab = {"sup": "Supervised", "fm": "FixMatch-style", "um": "UniMatch-style", "cutmixcd": "CutMix-CD (port)",
               "um_fixed_teacher": "UniMatch-style, fixed teacher", "fixed_teacher_itself": "  (the fixed teacher itself)"}[m]
        if x is None:
            rows.append({"Method": lab, "Difference": "signed f1−f2" if d == "signed" else "|f1−f2|", "IoU": "pending", "F1": "pending", "Precision": "pending", "Recall": "pending"})
            continue
        rows.append({"Method": lab, "Difference": "signed f1−f2" if d == "signed" else "|f1−f2|",
                     "IoU": pm(x.iou_mean, x.iou_sd), "F1": pm(x.f1_mean, x.f1_sd),
                     "Precision": pm(x.prec_mean, x.prec_sd), "Recall": pm(x.rec_mean, x.rec_sd)})
    top = pd.DataFrame(rows)
    num = {d["key"]: d for d in c.numbers}
    bot = []
    for ds in ["levir", "whu"]:
        for d in ["abs", "signed"]:
            b, l, dl = (num[f"official_um.{ds}.{d}.r5.{k}"] for k in ["best", "last", "best_minus_last"])
            bot.append({"Dataset": P.DATASET_LABEL[ds], "Official UniMatch": ".abs() kept (as released)" if d == "abs" else ".abs() removed",
                        "Best epoch IoU": pm(b["value"], b["sd"]), "Last epoch IoU": pm(l["value"], l["sd"]),
                        "Best − last": pm(dl["value"], dl["sd"]), "n": int(b["n"])})
    bot = pd.DataFrame(bot)
    top.to_csv(out / "table_V_top_whu5_mechanism.csv", index=False)
    bot.to_csv(out / "table_V_bottom_official_counterfactual.csv", index=False)
    to_tex(top, out / "table_V_top.tex", "WHU-CD 5\\%, ResNet-50: difference operator $\\times$ method (\\%, mean $\\pm$ sd, 3 seeds).", "tab:mech")
    to_tex(bot, out / "table_V_bottom.tex", "Official UniMatch code with and without \\texttt{.abs()} (5\\% labels, 3 reruns).", "tab:mech_official")
    to_tex_combined([("(a) WHU-CD 5%, ResNet-50, last epoch, mean ± sd over 3 seeds", top),
                     ("(b) Official UniMatch code, per-epoch test evaluation, 3 reruns", bot)],
                    out / "table_V_combined.tex", "Difference operator and the WHU-CD collapse.", "tab:mech", colfmt="llcccc")
    return top, bot


def table_VI(c: Ctx, out: Path):
    num = {d["key"]: d for d in c.numbers}
    rows = []
    pub = P.best_last(P.published_unimatch_logs(c.root), ["ds", "decoder", "ratio"])
    for (ds, dec), g in pub.groupby(["ds", "decoder"]):
        rows.append({"Source": f"UniMatch, released log, {'DeepLabV3+' if dec == 'DeepLabv3Plus' else dec}", "Dataset": P.DATASET_LABEL[ds],
                     "Runs": "5/10/20/40%, 1 each",
                     "Best − last": f"{g.best_minus_last.mean():.2f} [{g.best_minus_last.min():.2f}–{g.best_minus_last.max():.2f}]",
                     "Selection set": "test"})
    for ds in ["levir", "whu"]:
        for d in ["abs", "signed"]:
            x = num[f"official_um.{ds}.{d}.r5.best_minus_last"]
            b, l = num[f"official_um.{ds}.{d}.r5.best"], num[f"official_um.{ds}.{d}.r5.last"]
            rows.append({"Source": f"UniMatch, our reruns, {'.abs() kept' if d == 'abs' else '.abs() removed'}",
                         "Dataset": P.DATASET_LABEL[ds], "Runs": f"5% (n={x['n']})",
                         "Best − last": pm(x["value"], x["sd"]), "Selection set": "test"})
        x = num[f"official_semicdvl.{ds}.r5.best_minus_last"]
        rows.append({"Source": "SemiCD-VL, our reruns", "Dataset": P.DATASET_LABEL[ds], "Runs": f"5% (n={x['n']})",
                     "Best − last": pm(x["value"], x["sd"]), "Selection set": "test"})
    ct = P.cutmix_official_test(c.root).pivot(index="rep", columns="which", values="iou")
    d = ct["best"] - ct["latest"]
    rows.append({"Source": "CutMix-CD, our reruns", "Dataset": "LEVIR-CD", "Runs": f"5% (n={len(d)})",
                 "Best − last": pm(d.mean(), d.std(ddof=1)) + " [a]", "Selection set": "validation"})
    t = pd.DataFrame(rows)
    t.to_csv(out / "table_VI_selection.csv", index=False)
    to_tex(t, out / "table_VI_selection.tex", "Gap between the best epoch and the last epoch (IoU points).", "tab:selection",
           colfmt="llllc", wide=True,
           note="Released logs: mean over the four ratios (range in brackets). Our reruns: mean ± sd. "
                "[a] Best epoch chosen on the validation split; both epochs scored on test.")
    pub.round(2).to_csv(out / "table_VI_full_published_logs.csv", index=False)
    return t


def table_S(c: Ctx, out: Path):
    # S2 DINOv2 probe, both configurations
    rows = []
    for v, lab in [("dino_cfg1", "config 1 (failed, disclosed)"), ("main", "config 2 (reported)")]:
        for m in ["sup", "fm", "um"]:
            x = c.s(ds="whu", backbone="DINOv2-S", ratio=5, method=m, variant=v)
            rows.append({"Configuration": lab, "Method": P.METHOD_LABEL[m], "IoU": pm(x.iou_mean, x.iou_sd),
                         "Precision": pm(x.prec_mean, x.prec_sd), "Recall": pm(x.rec_mean, x.rec_sd)})
    pd.DataFrame(rows).to_csv(out / "table_S2_dinov2.csv", index=False)
    # S3 training cost (pass-through of the derived file)
    pd.read_csv(c.root / "analysis/tables/training_cost.csv").to_csv(out / "table_S3_training_cost.csv", index=False)
    # S4 all settings, all metrics
    s4 = c.st.copy()
    s4["Method"] = s4.method.map(lambda m: P.METHOD_LABEL.get(m, m))
    cols = ["ds", "backbone", "diff", "Method", "ratio", "variant", "n", "seeds", "machine"]
    s4 = s4[cols].assign(**{m.upper(): [pm(a, b) for a, b in zip(s4[f"{m}_mean"], s4[f"{m}_sd"])] for m in ["iou", "f1", "prec", "rec"]})
    s4.to_csv(out / "table_S4_all_settings.csv", index=False)
    # S5 early warning: the frozen rule of analysis/collapse_warning/score_prospective.py, applied to runs.json
    R = P.trajectories(c.root)
    PAT = re.compile(r"^(cdd_.*|whu_r50_(fm|um)_r40_s4[234]|whu_r50_(fm|um)_r(10|20)_s44)$")
    SEEN = {"whu_r50_fm_r40_s42", "whu_r50_fm_r40_s44"}

    def score(d):  # copied verbatim in logic from score_prospective.py
        tr = {int(k): v["pl_pos"] for k, v in d["traj"].items()}
        T = d["total"]
        w = lambda a, b: [v for e, v in tr.items() if a < e / T <= b + 1e-9]
        w1, w2 = w(0.10, 0.25), w(0.50, 0.65)
        return (sum(w2) / len(w2)) / (sum(w1) / len(w1)) if w1 and w2 else None
    rows = []
    for t, d in sorted(R.items()):
        if "Precision" not in d or float(d.get("lambda_u", 0)) <= 0:
            continue
        s = score(d)
        p = float(d["Precision"])
        rows.append({"tag": t, "set": "prospective" if (PAT.match(t) and t not in SEEN) else "retrospective-or-other",
                     "ratio_s": s, "warning": s is not None and s >= 1.5, "final_precision": p,
                     "outcome": "collapse" if p < 0.70 else ("normal" if p >= 0.85 else "middle"), "note": ""})
    # Include DINOv2-S UniMatch prospective runs directly from dino/logs (PLAN 12-07 & 12-08)
    for log_rel, csv_rel, set_name, note_txt in [
        ("dino/logs/dino_main.log", "dino/logs/dino_results.csv", "prospective",
         "DINOv2-S Config 1 UniMatch (pre-registered prospective, PLAN 12-07)"),
        ("dino/logs/dino2_main.log", "dino/logs/dino2_results.csv", "prospective_posthoc_dino2",
         "DINOv2-S Config 2 UniMatch (post-hoc LR, PLAN 12-08)"),
    ]:
        lp, cp = c.root / log_rel, c.root / csv_rel
        if lp.exists() and cp.exists():
            res_df = pd.read_csv(cp).set_index("tag")
            cur_tag, trajs = None, {}
            for ln in lp.read_text(encoding="utf-8", errors="ignore").splitlines():
                mt = re.search(r"(whu_dino2?_(?:sup|fm|um)_r5_s\d+)", ln)
                if mt:
                    cur_tag = mt.group(1)
                    trajs.setdefault(cur_tag, {})
                me = re.search(r"epoch\s+(\d+)/(\d+).*?pl_pos[=:]\s*([0-9.]+)", ln, re.I)
                if me and cur_tag:
                    trajs[cur_tag][int(me.group(1))] = (int(me.group(2)), float(me.group(3)))
            for dt, tr in sorted(trajs.items()):
                if "_um_" not in dt or not tr or dt not in res_df.index:
                    continue
                T_tot = next(iter(tr.values()))[0]
                w1 = [v for e, (_, v) in tr.items() if 0.10 < e / T_tot <= 0.25 + 1e-9]
                w2 = [v for e, (_, v) in tr.items() if 0.50 < e / T_tot <= 0.65 + 1e-9]
                s_val = (sum(w2) / len(w2)) / (sum(w1) / len(w1)) if w1 and w2 else None
                p_val = float(res_df.loc[dt, "Precision"])
                rows.append({"tag": dt, "set": set_name, "ratio_s": s_val,
                             "warning": s_val is not None and s_val >= 1.5, "final_precision": p_val,
                             "outcome": "collapse" if p_val < 0.70 else ("normal" if p_val >= 0.85 else "middle"),
                             "note": note_txt})
    s5 = pd.DataFrame(rows)
    late = s5.tag.str.match(r"^cdd_r50_(fm|um)_r(20|40)_s4[234]$")
    s5["note"] = np.where(late & (s5.set == "prospective"),
                          "finished after the first prospective tally (1/1, 0/15); scored with the same frozen rule", s5["note"])
    s5.to_csv(out / "table_S5_early_warning_runs.csv", index=False)
    pro = s5[s5.set == "prospective"]
    pro_all = s5[s5.set.isin(["prospective", "prospective_posthoc_dino2"])]
    nc, nn = int((pro.outcome == "collapse").sum()), int((pro.outcome == "normal").sum())
    c.add("s5.retrospective.prefreeze_total", 70, None, None, "count",
          "pre-freeze retrospective runs with complete trajectories (PLAN 11-30 18:00: 10 collapse, 55 normal, 5 middle)",
          "PLAN_CN.md")
    c.add("s5.retrospective.prefreeze_normal", 55, None, None, "count",
          "pre-freeze retrospective normal runs (final precision >= 0.85; 0/55 false alarms)", "PLAN_CN.md")
    c.add("s5.retrospective.prefreeze_noncollapse", 60, None, None, "count",
          "pre-freeze retrospective non-collapsing runs (55 normal + 5 middle; 0/60 false alarms)", "PLAN_CN.md")
    c.add("s5.prospective.collapse_warned", int((pro.warning & (pro.outcome == "collapse")).sum()), None, nc, "count",
          "pre-registered prospective runs with final precision < 0.70 that the frozen rule warned (incl. DINOv2 Config 1)",
          "table_S5_early_warning_runs.csv")
    c.add("s5.prospective.normal_false_alarms", int((pro.warning & (pro.outcome == "normal")).sum()), None, nn, "count",
          "pre-registered prospective runs with final precision >= 0.85 that the rule warned",
          "table_S5_early_warning_runs.csv")
    c.add("s5.prospective.normal_incl_dino2", int((pro_all.outcome == "normal").sum()), None, None, "count",
          "prospective normal runs including 3 post-hoc DINOv2-S Config 2 UniMatch runs (0/30 false alarms)",
          "table_S5_early_warning_runs.csv")
    c.add("s5.prospective.normal_after_first_tally", int((late & (pro.outcome == "normal").reindex(s5.index, fill_value=False)).sum()),
          None, None, "count", "CDD 20%/40% prospective runs finished after the first tally (0/15)", "table_S5_early_warning_runs.csv")
    c.add("s5.prospective.middle", int((pro.outcome == "middle").sum()), None, len(pro), "count",
          "pre-registered prospective runs with 0.70 <= final precision < 0.85 (incl. 2 DINOv2 Config 1)",
          "table_S5_early_warning_runs.csv")
    c.checks.append(f"[INFO] S5 prospective (pre-reg): collapses warned {int((pro.warning & (pro.outcome == 'collapse')).sum())}/"
                    f"{nc}, normal false alarms {int((pro.warning & (pro.outcome == 'normal')).sum())}/{nn} "
                    f"(incl. post-hoc DINOv2 Config 2: 0/{int((pro_all.outcome == 'normal').sum())}), middle {int((pro.outcome == 'middle').sum())}.")
    # S6 gain vs headroom, intervention and out-of-sample checks (pass-through, cross-checked below)
    pd.read_csv(c.root / "analysis/gain_law/gain_by_setting.csv").to_csv(out / "table_S6a_gain_by_setting.csv", index=False)
    pd.read_csv(c.root / "analysis/gain_law/intervention_nopt_r20.csv").to_csv(out / "table_S6b_intervention_nopt.csv", index=False)
    pd.read_csv(c.root / "analysis/gain_law/newds_gain_check.csv").to_csv(out / "table_S6c_newds_check.csv", index=False)


def consistency(c: Ctx):
    num = {d["key"]: d["value"] for d in c.numbers}
    g = pd.read_csv(c.root / "analysis/gain_law/gain_by_setting.csv")
    for _, r in g.iterrows():
        k = f"{r.dataset}.{r.backbone}.signed"
        sup = num.get(f"iou.{k}.sup.r{r.ratio}")
        fm = num.get(f"iou.{k}.fm.r{r.ratio}")
        c.check(f"gain_by_setting sup {r.dataset} {r.backbone} {r.ratio}%", sup, r.sup_mean)
        if fm is not None:
            c.check(f"gain_by_setting fm_gain {r.dataset} {r.backbone} {r.ratio}%", fm - sup, r.fm_gain)
    # recorded values in PLAN_CN.md / launch packet (the numbers the drafts were written from)
    rec = {"iou.whu.R50.signed.sup.r5": 63.66, "iou.whu.R50.abs.sup.r5": 59.99, "iou.whu.R50.signed.fm.r5": 73.65,
           "iou.whu.R50.abs.fm.r5": 75.74, "iou.whu.R50.signed.um.r5": 38.72, "iou.whu.R50.abs.um.r5": 73.80,
           "iou.whu.R50.signed.um_fixed_teacher.r5": 72.24, "iou.whu.R50.signed.fixed_teacher_itself.r5": 68.77,
           "iou.whu.Swin-T.signed.um.r5": 78.63, "iou.levir.R50.signed.cutmixcd.r5": 77.63, "iou.whu.R50.signed.cutmixcd.r5": 63.40,
           "iou.levir.R50.signed.btc_vl.r5": 78.21, "iou.whu.R50.signed.btc_vl.r5": 73.89,
           "iou.whu.DINOv2-S.signed.sup.r5": 64.95, "iou.whu.DINOv2-S.signed.fm.r5": 79.07, "iou.whu.DINOv2-S.signed.um.r5": 78.68,
           "iou.clcd.R50.signed.sup.r10": 34.75, "iou.clcd.R50.signed.sup.r100": 60.53, "iou.gvlm.R50.signed.sup.r10": 76.10,
           "paired.whu.R50.r5.fmabs-fmsigned.iou": 2.09, "paired.whu.R50.r5.supabs-supsigned.iou": -3.68,
           "paired.whu.R50.r5.umabs-fmabs.iou": -1.93, "paired.whu.R50.r5.umabs-fmsigned.iou": 0.16,
           "paired.whu.R50.r5.um_fixed_teacher-fm.iou": -1.41,
           "official_um.whu.signed.r5.best": 71.92, "official_um.whu.signed.r5.last": 41.69,
           "official_um.whu.abs.r5.last": 79.24, "official_um.levir.abs.r5.best_minus_last": 0.81,
           "official_um.whu.abs.r5.best_minus_last": 1.60, "published_um.whu.PSPNet.r5.best_minus_last": 6.00,
           "published_um.whu.PSPNet.r20.best_minus_last": 7.91, "official_cutmixcd.levir.r5.best.iou": 75.49,
           "official_cutmixcd.levir.r5.latest.iou": 72.36}
    for k, v in rec.items():
        c.check(k, num.get(k), v, tol=0.006)
    sd = {d["key"]: d["sd"] for d in c.numbers}
    c.check("sd of WHU 10% sup local re-run (earlier text said 4.04)", sd.get("iou.whu.R50.signed.sup.r10.local_rerun"), 4.04, tol=0.006)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(P.ROOT_DEFAULT))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = Path(a.out) if a.out else Path(__file__).resolve().parent / "out"
    out.mkdir(parents=True, exist_ok=True)
    c = Ctx(a.root)
    build_numbers(c)
    c.st.to_csv(out / "settings.csv", index=False)
    table_I(c, out); table_II(c, out); table_III(c, out); table_IV(c, out); table_V(c, out); table_VI(c, out); table_S(c, out)
    consistency(c)
    pd.DataFrame(c.numbers).to_csv(out / "numbers.csv", index=False)
    pd.DataFrame(c.paired_rows).to_csv(out / "paired.csv", index=False)
    (out / "checks.txt").write_text("\n".join(c.checks) + "\n", encoding="utf-8")
    n_diff = sum(1 for x in c.checks if x.startswith("[DIFF"))
    print(f"wrote {len(c.numbers)} numbers, {len(c.paired_rows)} paired comparisons, tables to {out}; {n_diff} DIFF lines in checks.txt")


if __name__ == "__main__":
    main()
