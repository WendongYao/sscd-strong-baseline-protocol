"""Readout of the second DINOv2 set (backbone lr 1e-5, gate 12-08 12:10); same readings as the DINOv2 probe, PLAN_CN.md 2026-12-07 14:30, readings 1-4 (written before any run)."""
import csv, re, statistics as st
rows = {r["tag"]: r for r in csv.DictReader(open("logs/dino2_results.csv"))}
traj, cur = {}, None
for line in open("logs/dino2_main.log", encoding="utf-8", errors="replace"):
    m = re.match(r"^---- \S+ \S+ (whu_dino2_\w+?):", line)
    if m: cur = m.group(1); traj[cur] = {}; continue
    m = re.search(r"epoch (\d+)/(\d+) .*pl_pos=([0-9.]+)", line)
    if m and cur: traj[cur][int(m.group(1))] = float(m.group(3))
S = [42, 43, 44]
iou = {k: [float(rows[f"whu_dino2_{k}_r5_s{s}"]["cIoU"]) for s in S] for k in ("sup", "fm", "um")}
prec = {k: [float(rows[f"whu_dino2_{k}_r5_s{s}"]["Precision"]) for s in S] for k in ("sup", "fm", "um")}
sc = lambda x: x * 100 if x <= 1.0 else x   # cIoU may be stored as a fraction
iou = {k: [sc(v) for v in vs] for k, vs in iou.items()}
ms = lambda v: (st.mean(v), st.stdev(v))
out = []
P = out.append
for k in ("sup", "fm", "um"):
    m, s = ms(iou[k]); P(f"{k}: IoU " + " / ".join(f"{v:.2f}" for v in iou[k]) + f"  mean {m:.2f} ± {s:.2f}; precision " + " / ".join(f"{v:.3f}" for v in prec[k]))
def judge(a, b, pos_word, neg_word):
    d = [x - y for x, y in zip(iou[a], iou[b])]; thr = ms(iou[a])[1] + ms(iou[b])[1]; m = st.mean(d)
    if all(x > 0 for x in d) and m > thr: v = pos_word
    elif neg_word and all(x < 0 for x in d) and abs(m) > thr: v = neg_word
    else: v = "不可分辨" if neg_word else "无可测增益"
    return f"{a} − {b}: " + " / ".join(f"{x:+.2f}" for x in d) + f", mean {m:+.2f}, threshold {thr:.2f} → {v}"
P("读法 1: " + judge("fm", "sup", "有可测增益", None))
P("读法 1: " + judge("um", "sup", "有可测增益", None))
P("读法 2: " + judge("um", "fm", "优于", "劣于"))
drift = []
for s, p in zip(S, prec["um"]):
    t = traj[f"whu_dino2_um_r5_s{s}"]; a, b = t.get(500), t.get(600)
    if (a is not None and a >= 0.08 or b is not None and b >= 0.08) and p < 0.70: d = "漂移"
    elif a is not None and b is not None and a < 0.06 and b < 0.06 and p >= 0.85: d = "无漂移"
    else: d = "不确定"
    T = max(t); w = lambda lo, hi: [v for e, v in t.items() if lo < e / T <= hi + 1e-9]
    w1, w2 = w(0.10, 0.25), w(0.50, 0.65); sval = (st.mean(w2) / st.mean(w1)) if w1 and w2 else None
    out_ = "collapse" if p < 0.70 else ("normal" if p >= 0.85 else "middle")
    drift.append(d)
    P(f"读法 3 s{s}: pl_pos@500 {a}, @600 {b}, precision {p:.3f} → {d}; 早期预警 s = {sval:.2f} warn={sval >= 1.5} outcome={out_}")
n = drift.count("漂移")
P("读法 3 合计: " + ("DINOv2 下崩溃仍出现" if n >= 2 else "DINOv2 下未见崩溃" if drift.count("无漂移") == 3 else f"漂移 {n} 次,其余如实报"))
R50 = {"sup": 63.66, "fm": 73.65, "um": 38.72}; SWT = {"sup": 71.95, "fm": 78.03, "um": 78.63}
m = {k: ms(iou[k])[0] for k in iou}
P("读法 4(并报): mean DINOv2 / R50 / Swin-T: " + "; ".join(f"{k} {m[k]:.2f} / {R50[k]} / {SWT[k]}" for k in ("sup", "fm", "um")))
P("读法 4(并报): gain over sup DINOv2 / R50 / Swin-T: " + "; ".join(f"{k} {m[k]-m['sup']:+.2f} / {R50[k]-R50['sup']:+.2f} / {SWT[k]-SWT['sup']:+.2f}" for k in ("fm", "um")))
print("\n".join(out))
