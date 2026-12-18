"""Prospective test of the collapse early-warning rule (PLAN_CN.md 2026-11-30 18:10). Fixed before any prospective run
reached its mid window; do not edit after that. Read-only: re-runs harvest.py, then scores the prospective runs.

Rule: s = mean(pl_pos over logged epochs e with 0.50 < e/T <= 0.65) / mean(pl_pos over 0.10 < e/T <= 0.25)
      (T = total epochs; pl_pos = share of pseudo-positive pixels in the training log). Warning if s >= 1.5.
Outcome from the run's own final (test) precision: collapse < 0.70, normal >= 0.85, otherwise middle.
Prospective runs: semi-supervised runs (lambda_u > 0) whose tag starts with 'cdd_' (all CDD runs), plus WHU-CD R50
runs whu_r50_{fm,um}_r40_s{42,43,44} and whu_r50_{fm,um}_r{10,20}_s44, except whu_r50_fm_r40_s42 / _s44 (already finished
and seen in the retrospective analysis before this registration).
"""
import json, os, re, subprocess, sys
H = os.path.dirname(os.path.abspath(__file__))
subprocess.run([sys.executable, os.path.join(H, "harvest.py")], check=True, stdout=subprocess.DEVNULL)
R = json.load(open(os.path.join(H, "runs.json")))
PAT = re.compile(r"^(cdd_.*|whu_r50_(fm|um)_r40_s4[234]|whu_r50_(fm|um)_r(10|20)_s44)$")
SEEN = {"whu_r50_fm_r40_s42", "whu_r50_fm_r40_s44"}   # finished and already seen in the retrospective table: excluded


def score(d):
    tr = {int(k): v["pl_pos"] for k, v in d["traj"].items()}; T = d["total"]
    w = lambda a, b: [v for e, v in tr.items() if a < e / T <= b + 1e-9]
    w1, w2 = w(0.10, 0.25), w(0.50, 0.65)
    return (sum(w2) / len(w2)) / (sum(w1) / len(w1)) if w1 and w2 else None


rows = []
for t, d in sorted(R.items()):
    if not PAT.match(t) or t in SEEN or "Precision" not in d or float(d.get("lambda_u", 0)) <= 0:
        continue
    s = score(d); p = float(d["Precision"])
    out = "collapse" if p < 0.70 else ("normal" if p >= 0.85 else "middle")
    rows.append((t, d["dataset"], s, s is not None and s >= 1.5, p, out))
    print(f"{t:30s} {d['dataset']:12s} s={'NA' if s is None else f'{s:.2f}'} warn={rows[-1][3]!s:5s} P={p:.3f} {out}")
for grp in ("cdd", "whu", "all"):
    g = [r for r in rows if grp == "all" or r[1].startswith(grp)]
    col = [r for r in g if r[5] == "collapse"]; nor = [r for r in g if r[5] == "normal"]; mid = [r for r in g if r[5] == "middle"]
    hit = sum(r[3] for r in col); fa = sum(r[3] for r in nor)
    if not g:
        continue
    if not col:
        verdict = "no collapse occurred: hits not testable; " + ("no false alarm" if fa == 0 else f"{fa} false alarm(s)")
    else:
        sens, far = hit / len(col), fa / max(len(nor), 1)
        ok_sens = hit == len(col) if len(col) < 5 else sens >= 0.8
        if ok_sens and fa <= 1 and far <= 0.05:
            verdict = "rule HOLDS"
        elif sens >= 0.5 and far <= 0.10:
            verdict = "rule PARTLY holds"
        else:
            verdict = "rule does NOT hold"
    print(f"[{grp}] runs {len(g)}: collapse {len(col)} (warned {hit}), normal {len(nor)} (warned {fa}), middle {len(mid)} (warned {sum(r[3] for r in mid)}) -> {verdict}")
