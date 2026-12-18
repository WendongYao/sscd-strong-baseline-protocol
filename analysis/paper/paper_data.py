"""Shared loaders for the TGRS paper's tables and figures (analysis/paper/).

Every number used in the paper is read here from a results file of this project; nothing is typed in by hand
except published values of other papers, which come from analysis/literature/*.csv and, for UniMatch V2
(arXiv 2410.10777v2, Table 14; TPAMI 2025), from LIT_UNIMATCH_V2 below.

Usage from the other scripts:  from paper_data import load_runs, settings, paired, ...
All metrics are returned x100 (IoU, F1, precision, recall in %).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DEFAULT = Path(__file__).resolve().parents[2]  # .../Exp_CD_20261120

# Production result files: (path relative to ROOT, machine). Every row has the BTC results columns
# tag,dataset,seed,epochs,labelled,lambda_u,tau,cutmix_p,F1,Precision,Recall,cIoU,train_seconds,resumes,peak_gpu_gb
RESULT_FILES = [
    ("r50/logs/semi_results.csv", "local"),
    ("unimatch/logs/main_results.csv", "local"),
    ("colabcli/results/results_r50_10.csv", "Colab"),
    ("colabcli2/results/results_r50_20.csv", "Colab"),
    ("colabcli/results/results_r50_40.csv", "Colab"),
    ("colabcli/results/results_r50_full.csv", "Colab"),
    ("colabcli2/results/results_swin_5.csv", "Colab"),
    ("colabcli/results/results_swin_full.csv", "Colab"),
    ("colabcli/results/results_r50np_5.csv", "Colab"),
    ("r50np_full/logs/results.csv", "local"),
    ("whu/logs/main_results.csv", "local"),
    ("whu/logs/confirm_results.csv", "local"),
    ("whu/logs/full_results.csv", "local"),
    ("colabcli2/results/results_whu_r50_r10a.csv", "Colab"),
    ("colabcli3/results/results_whu_r50_b1.csv", "Colab"),
    ("colabcli2/results/results_whu_r50_b2.csv", "Colab"),
    ("colabcli3/results/results_whu_r50_r20a.csv", "Colab"),
    ("colabcli3/results/results_whu_r50_r40a.csv", "Colab"),
    ("cdd/logs/main_results.csv", "local"),
    ("cdd/logs/full_results.csv", "Colab"),
    ("extra/logs/extra_results.csv", "local"),
    ("newds/logs/main_results.csv", "local"),
    ("newds/logs/full_results.csv", "local"),
    ("cutmix/logs/port_results.csv", "local"),
    ("cutmix/logs/abs_results.csv", "local"),          # micro-experiment 1 (may not exist yet)
    ("semicdvl/btc_vl/logs/results.csv", "local"),
    ("dino/logs/dino_results.csv", "local"),
    ("dino/logs/dino2_results.csv", "local"),
    # mechanism diagnostics: evaluated on the VALIDATION split (whu_semi5_pilot: test folder = validation), 1-2 seeds
    ("whu/logs/diag2_results.csv", "local"),
    ("whu/logs/diag3_results.csv", "local"),
    ("whu/logs/diag4_results.csv", "local"),
    ("whu/logs/diag5_results.csv", "local"),
]
_DIAG_M = {"um_full": "um", "um": "um", "fm": "fm", "sup": "sup", "tch": "um_fixed_teacher", "nofp": "um_nofp",
           "um_nofp": "um_nofp", "um_single": "um_single"}
SONIC_GLOB = "sonic/logs/remote/btcnp_res_*.csv"

# tag -> (dataset, backbone, diff, method, ratio, variant); first match wins
_TAG_RULES = [
    (r"^whu_d([2-5])_(r50|r50abs|t)_(um_full|um_nofp|um_single|fm|sup|um|tch|nofp)_s\d+$",
     lambda m: ("whu", "Swin-T" if m[2] == "t" else "R50", "abs" if m[2] == "r50abs" else "signed", _DIAG_M[m[3]], "5",
                f"diag{m[1]}_val")),
    (r"^r50semi_(sup|fm)_r(5)_s\d+$", lambda m: ("levir", "R50", "signed", m[1], m[2], "main")),
    (r"^um_fin_r(5)_s\d+$", lambda m: ("levir", "R50", "signed", "um", m[1], "main")),
    (r"^r50_(sup|fm|um)_r(\d+)_s\d+$", lambda m: ("levir", "R50", "signed", m[1], m[2], "main")),
    (r"^r50_sup_full_s\d+$", lambda m: ("levir", "R50", "signed", "sup", "100", "main")),
    (r"^swin_(sup|fm|um)_r(\d+)_s\d+$", lambda m: ("levir", "Swin-T", "signed", m[1], m[2], "main")),
    (r"^swin_sup_full_s\d+$", lambda m: ("levir", "Swin-T", "signed", "sup", "100", "main")),
    (r"^r50np_(sup|fm|um)_r(\d+)_s\d+$", lambda m: ("levir", "R50-noPT", "signed", m[1], m[2], "main")),
    (r"^r50np_sup_full_s\d+$", lambda m: ("levir", "R50-noPT", "signed", "sup", "100", "main")),
    (r"^whu_r50np_(sup|fm)_r(\d+)_s\d+$", lambda m: ("whu", "R50-noPT", "signed", m[1], m[2], "main")),
    (r"^whu_r50np_sup_full_s\d+$", lambda m: ("whu", "R50-noPT", "signed", "sup", "100", "main")),
    (r"^whu_r50_(sup|fm|um)_r(\d+)_s\d+$", lambda m: ("whu", "R50", "signed", m[1], m[2], "main")),
    (r"^whu_r50_sup_r(\d+)_local_s\d+$", lambda m: ("whu", "R50", "signed", "sup", m[1], "local_rerun")),
    (r"^whu_r50_sup_full_s\d+$", lambda m: ("whu", "R50", "signed", "sup", "100", "main")),
    (r"^whu_r50abs_(sup|fm|um)_r(\d+)_s\d+$", lambda m: ("whu", "R50", "abs", m[1], m[2], "main")),
    (r"^whu_r50_tch_r(\d+)_s\d+$", lambda m: ("whu", "R50", "signed", "um_fixed_teacher", m[1], "main")),
    (r"^whu_t_teacher_r(\d+)_s\d+$", lambda m: ("whu", "R50", "signed", "fixed_teacher_itself", m[1], "main")),
    (r"^whu_t_(sup|fm|um)_r(\d+)_s\d+$", lambda m: ("whu", "Swin-T", "signed", m[1], m[2], "main")),
    (r"^whu_t_sup_full_s\d+$", lambda m: ("whu", "Swin-T", "signed", "sup", "100", "main")),
    (r"^whu_r50vl_fm_r(\d+)_s\d+$", lambda m: ("whu", "R50", "signed", "btc_vl", m[1], "main")),
    (r"^r50vl_fm_r(\d+)_s\d+$", lambda m: ("levir", "R50", "signed", "btc_vl", m[1], "main")),
    (r"^whu_dino2_(sup|fm|um)_r(\d+)_s\d+$", lambda m: ("whu", "DINOv2-S", "signed", m[1], m[2], "main")),
    (r"^whu_dino_(sup|fm|um)_r(\d+)_s\d+$", lambda m: ("whu", "DINOv2-S", "signed", m[1], m[2], "dino_cfg1")),
    (r"^(cdd|clcd|gvlm)_r50_(sup|fm|um)_r(\d+)_s\d+$", lambda m: (m[1], "R50", "signed", m[2], m[3], "main")),
    (r"^(cdd|clcd|gvlm)_r50_sup_full_s\d+$", lambda m: (m[1], "R50", "signed", "sup", "100", "main")),
    (r"^cm_btc_r50_(levir|whu)_r(\d+)_s\d+$", lambda m: (m[1], "R50", "signed", "cutmixcd", m[2], "main")),
    (r"^cm_btc_r50abs_(levir|whu)_r(\d+)_s\d+$", lambda m: (m[1], "R50", "abs", "cutmixcd", m[2], "main")),
]

METHOD_LABEL = {"sup": "Supervised", "fm": "FixMatch-style", "um": "UniMatch-style", "cutmixcd": "CutMix-CD (port)",
                "btc_vl": "BTC+VL (port)", "um_fixed_teacher": "UniMatch-style, fixed teacher",
                "fixed_teacher_itself": "Fixed teacher (supervised, used as teacher)",
                "um_nofp": "UniMatch-style, no feature perturbation", "um_single": "UniMatch-style, one strong view"}
DATASET_LABEL = {"levir": "LEVIR-CD", "whu": "WHU-CD", "cdd": "CDD", "clcd": "CLCD", "gvlm": "GVLM"}

# Published values of UniMatch V2 (IEEE TPAMI 47(4), 3031-3048, 2025, Table 14; verified on IEEE Xplore 2026-12-17).
LIT_UNIMATCH_V2 = pd.DataFrame([
    dict(dataset="levir", ratio=5, encoder="DINOv2-S (DPT)", labeled_only=78.1, method=82.1),
    dict(dataset="levir", ratio=5, encoder="DINOv2-B (DPT)", labeled_only=79.5, method=83.3),
    dict(dataset="whu", ratio=20, encoder="DINOv2-S (DPT)", labeled_only=79.5, method=86.1),
    dict(dataset="whu", ratio=40, encoder="DINOv2-S (DPT)", labeled_only=82.6, method=87.6),
])


# Published CutMix-CD values (Shu et al., IEEE TGRS 63, 4400915, 2025, doi 10.1109/TGRS.2024.3520630), Table I
# (verified against IEEE Xplore formal PDF on 2026-12-17); ResNet-50 encoder (ResNet-CD). LEVIR-CD only:
# the paper has no WHU-CD in-domain experiment (WHU appears only as a cross-dataset target / unlabelled source).
# Checkpoint selection is not stated in the paper; the official code selects the best epoch on the validation split.
LIT_CUTMIXCD = dict(dataset="LEVIR", paper="CutMix-CD", protocol="not stated (code: validation)", lit_sup=65.41,
                    lit_best=78.21, source="Shu et al., IEEE TGRS 2025, Table I (verified on IEEE Xplore 2026-12-17)")


# Formal publication records, resolved through Crossref on 2026-12-16 (DOIs verified) and verified against the
# published IEEE Xplore tables on 2026-12-17 (0 numerical discrepancies across all 6 Table I papers).
FORMAL = {
    "SemiCD": "IGARSS 2026, pp. 5275-5279, doi:10.1109/IGARSS60577.2026.11730883",
    "SemiCD-VL": "IEEE TGRS 63 (2025), doi:10.1109/TGRS.2024.3512548",
    "AdaSemiCD": "IEEE TGRS 63 (2025), doi:10.1109/TGRS.2025.3551504",
    "GTPC-SSCD": "IEEE ICME 2025, doi:10.1109/ICME59968.2025.11209264",
    "HSACNet": "IEEE ICME 2025, doi:10.1109/ICME59968.2025.11209170",
    "CutMix-CD": "IEEE TGRS 63 (2025), Art. 4400915, doi:10.1109/TGRS.2024.3520630",
    "UniMatch V2": "IEEE TPAMI 47(4), 3031-3048 (2025), doi:10.1109/TPAMI.2025.3528453",
}


def _parse_tag(tag: str):
    for pat, fn in _TAG_RULES:
        m = re.match(pat, tag)
        if m:
            return fn(m)
    return None


def load_runs(root: Path = ROOT_DEFAULT) -> pd.DataFrame:
    """All production runs, one row per (tag), with normalised fields and metrics in %."""
    root = Path(root)
    frames = []
    for rel, machine in RESULT_FILES:
        p = root / rel
        if p.exists():
            frames.append(pd.read_csv(p).assign(source=rel, machine=machine))
    for p in sorted(root.glob(SONIC_GLOB)):
        frames.append(pd.read_csv(p).assign(source=str(p.relative_to(root)), machine="Sonic"))
    df = pd.concat(frames, ignore_index=True).drop_duplicates("tag", keep="last")
    parsed = df.tag.map(_parse_tag)
    df = df[parsed.notna()].copy()
    parsed = parsed[parsed.notna()]
    df[["ds", "backbone", "diff", "method", "ratio", "variant"]] = pd.DataFrame(parsed.tolist(), index=df.index)
    df["ratio"] = df.ratio.astype(int)
    df["seed"] = df.seed.astype(int)
    for src, dst in [("cIoU", "iou"), ("F1", "f1"), ("Precision", "prec"), ("Recall", "rec")]:
        df[dst] = df[src].astype(float) * 100
    return df.reset_index(drop=True)


KEY = ["ds", "backbone", "diff", "method", "ratio", "variant"]


def settings(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean and sample sd (ddof=1) per setting, for the four metrics; seeds listed."""
    g = runs.groupby(KEY)
    out = g.agg(n=("seed", "size"), seeds=("seed", lambda s: "/".join(map(str, sorted(s)))),
                machine=("machine", lambda s: "/".join(sorted(set(s)))),
                epochs=("epochs", "first"), labelled=("labelled", "first"),
                train_h=("train_seconds", lambda s: s.mean() / 3600), resumes=("resumes", "sum"))
    for m in ["iou", "f1", "prec", "rec"]:
        out[f"{m}_mean"] = g[m].mean()
        out[f"{m}_sd"] = g[m].std()
    return out.reset_index()


def get(runs, metric="iou", **kw) -> pd.Series:
    """Per-seed values of one setting, indexed by seed."""
    d = runs
    kw.setdefault("variant", "main")
    kw.setdefault("diff", "signed")
    for k, v in kw.items():
        d = d[d[k] == v]
    return d.set_index("seed")[metric].sort_index()


def paired(a: pd.Series, b: pd.Series) -> dict:
    """Pre-registered paired rule: all seed differences of one sign and |mean| > sd(a) + sd(b)."""
    d = (a - b).dropna()
    thr = a.std() + b.std()
    if len(d) < 3:
        verdict = "n<3"
    elif (d > 0).all() and d.mean() > thr:
        verdict = "higher"
    elif (d < 0).all() and -d.mean() > thr:
        verdict = "lower"
    else:
        verdict = "indistinguishable"
    return dict(diffs=[round(x, 2) for x in d], mean=d.mean(), sd_sum=thr, verdict=verdict)


def priors(root: Path = ROOT_DEFAULT) -> dict:
    return json.loads((Path(root) / "analysis/collapse_warning/priors.json").read_text())


# ---------- official code: per-epoch logs ----------
def unimatch_epochs(path: Path) -> pd.DataFrame:
    """Per-epoch TEST evaluation of the official UniMatch remote-sensing code (changed IoU, unchanged IoU, OA)."""
    t = Path(path).read_text(errors="ignore")
    ch = [float(x) for x in re.findall(r"Changed IoU: ([0-9.]+)\s*$", t, re.M)]
    un = [float(x) for x in re.findall(r"Unchanged IoU: ([0-9.]+)\s*$", t, re.M)]
    oa = [float(x) for x in re.findall(r"Evaluation \*\*\*\*\* >>>> Overall Accuracy: ([0-9.]+)\s*$", t, re.M)]
    n = min(len(ch), len(un), len(oa))
    return pd.DataFrame(dict(epoch=range(n), changed_iou=ch[:n], unchanged_iou=un[:n], oa=oa[:n]))


def sonic_official(root: Path = ROOT_DEFAULT) -> pd.DataFrame:
    """Our reruns of the official UniMatch (unchanged |f1-f2| and without .abs()), per-epoch, from the Sonic logs."""
    rows = []
    for p in sorted((Path(root) / "sonic/logs/remote").glob("um_*5_rep?.log")):
        m = re.match(r"um_(official|signed)_(levir|whu)5_rep(\d)", p.stem)
        e = unimatch_epochs(p).assign(diff="abs" if m[1] == "official" else "signed", ds=m[2], rep=int(m[3]))
        rows.append(e)
    return pd.concat(rows, ignore_index=True)


def published_unimatch_logs(root: Path = ROOT_DEFAULT) -> pd.DataFrame:
    """Per-epoch TEST IoU in the training logs released with the official UniMatch repository."""
    rows = []
    base = Path(root) / "analysis/protocol/unimatch_official_training_logs"
    for p in sorted(base.glob("*/*/*.log")):
        e = unimatch_epochs(p).assign(ds=p.parts[-3].split("-")[0].lower(), decoder=p.parts[-2],
                                      ratio=int(p.stem.rstrip("%")))
        rows.append(e)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def best_last(df: pd.DataFrame, group, col="changed_iou") -> pd.DataFrame:
    def f(g):
        g = g.sort_values("epoch")
        b = g[col].idxmax()
        return pd.Series(dict(best=g.loc[b, col], best_epoch=int(g.loc[b, "epoch"]), last=g[col].iloc[-1],
                              n_epochs=len(g)))
    out = df.groupby(group).apply(f).reset_index()
    out["best_minus_last"] = out.best - out["last"]
    return out


def cutmix_official_val(root: Path = ROOT_DEFAULT) -> pd.DataFrame:
    """Per-epoch VALIDATION metrics printed by the official CutMix-CD train_LEVIR.py (our 3 repeats)."""
    rows = []
    for r in (1, 2, 3):
        p = Path(root) / f"cutmix/logs/official_rep{r}.log"
        if not p.exists():
            continue
        for i, line in enumerate(re.findall(r"^val: (\{.*\})$", p.read_text(errors="ignore"), re.M)):
            d = {k: float(v) for k, v in re.findall(r"'(\w+)': (?:np\.float\d+\()?([0-9.eE+-]+)", line)}
            rows.append(dict(rep=r, epoch=i, **d))
    df = pd.DataFrame(rows)
    for c in ["precision", "recall", "f1", "iou"]:
        df[c] = df[c] * 100
    return df


def cutmix_official_test(root: Path = ROOT_DEFAULT) -> pd.DataFrame:
    df = pd.read_csv(Path(root) / "cutmix/logs/official_results.csv")
    for c in ["precision", "recall", "f1", "iou"]:
        df[c] = df[c] * 100
    return df


def trajectories(root: Path = ROOT_DEFAULT) -> dict:
    """Pseudo-label positive share (pl_pos) per logged epoch, harvested from the training logs
    (analysis/collapse_warning/runs.json)."""
    return json.loads((Path(root) / "analysis/collapse_warning/runs.json").read_text())


def diag3_measure(root: Path = ROOT_DEFAULT) -> pd.DataFrame:
    rows = [json.loads(l) for l in (Path(root) / "whu/logs/diag3_measure.jsonl").read_text().splitlines() if l.strip()]
    return pd.DataFrame([r for r in rows if r.get("type") != "bins"])


def fmt(mean, sd, nd=2):
    return f"{mean:.{nd}f} ± {sd:.{nd}f}" if pd.notna(sd) else f"{mean:.{nd}f}"
