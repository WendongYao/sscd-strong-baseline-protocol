"""WHU-CD R50 5/10/20/40% readout (PLAN_CN.md 2026-11-29 17:20 readings + 2026-11-30 17:30 ceiling readings).
Reads only finished result CSVs and remote training logs; no training. Prints a markdown report to stdout."""
import csv, json, os, re, statistics as st, sys

B = sys.argv[1]  # Exp_CD_20261120
CSV = [f"{B}/whu/logs/main_results.csv", f"{B}/colabcli2/results/results_whu_r50_r10a.csv",
       f"{B}/colabcli3/results/results_whu_r50_r20a.csv", f"{B}/colabcli3/results/results_whu_r50_r40a.csv",
       f"{B}/colabcli3/results/results_whu_r50_b1.csv", f"{B}/colabcli2/results/results_whu_r50_b2.csv"]
LOGS = [f"{B}/colabcli2/results/job_remote_whu_r50_r10a.log", f"{B}/colabcli3/results/job_remote_whu_r50_r20a.log",
        f"{B}/colabcli3/results/job_remote_whu_r50_r40a.log", f"{B}/colabcli3/results/job_remote.log",
        f"{B}/colabcli2/results/job_remote_whu_r50_b2.log"]
FULL = f"{B}/whu/logs/full_results.csv"
LEVIR_FM_FRAC = {5: 0.30, 10: 0.28, 20: 0.30, 40: 0.24}

R = {}
for p in CSV:
    with open(p) as f:
        for r in csv.DictReader(f):
            if r["tag"].startswith("whu_r50_"):
                R[r["tag"]] = (100 * float(r["cIoU"]), float(r["Precision"]))

PL = {}  # tag -> {epoch: pl_pos}
ep_re = re.compile(r"epoch (\d+)/(\d+) .*pl_pos=([0-9.]+)")
for p in LOGS:
    buf = {}
    with open(p, errors="replace") as f:
        for line in f:
            m = ep_re.search(line)
            if m:
                buf[int(m.group(1))] = (int(m.group(2)), float(m.group(3)))
            elif "RESULT {" in line:
                tag = json.loads(line.split("RESULT ", 1)[1])["tag"]
                if buf:
                    PL[tag] = buf
                buf = {}

full = {}
with open(FULL) as f:
    for r in csv.DictReader(f):
        full[r["tag"]] = 100 * float(r["cIoU"])
C_r50 = st.mean(v for k, v in full.items() if k.startswith("whu_r50_sup_full"))
C_t = st.mean(v for k, v in full.items() if k.startswith("whu_t_sup_full"))

def sd(x): return st.stdev(x)
def gain(a, b):
    d = [x - y for x, y in zip(a, b)]
    m, thr = st.mean(d), sd(a) + sd(b)
    return d, m, thr
def verdict_gain(d, m, thr): return "有可测增益" if all(x > 0 for x in d) and m > thr else "无可测增益"
def verdict_vs(d, m, thr):
    if all(x > 0 for x in d) and m > thr: return "优于"
    if all(x < 0 for x in d) and -m > thr: return "劣于"
    return "不可分辨"
def drift(tag, prec):
    s = PL.get(tag)
    if not s: return "NA", None, None
    T = next(iter(s.values()))[0]
    e2 = max(s); e1 = min(s, key=lambda e: (abs(e - 5 * T / 6), -e))
    p1, p2 = s[e1][1], s[e2][1]
    if max(p1, p2) >= 0.08 and prec < 0.70: v = "漂移"
    elif p1 < 0.06 and p2 < 0.06 and prec >= 0.85: v = "无漂移"
    else: v = "不确定"
    return v, (e1, p1), (e2, p2)

print(f"# WHU-CD R50 各比例读法(只读已完成结果;{os.path.basename(__file__)})\n")
print(f"全量上限 C:R50 {C_r50:.2f},Swin-T {C_t:.2f}\n")
print("| 比例 | 纯监督 | FixMatch | UniMatch 式 | FM−纯监督 | 判定 | UM−纯监督 | 判定 | UM−FM | 判定 |")
print("|---|---|---|---|---|---|---|---|---|---|")
rows = {}
for r in (5, 10, 20, 40):
    g = {m: [R[f"whu_r50_{m}_r{r}_s{s}"][0] for s in (42, 43, 44)] for m in ("sup", "fm", "um")}
    rows[r] = g
    a = gain(g["fm"], g["sup"]); b = gain(g["um"], g["sup"]); c = gain(g["um"], g["fm"])
    f = lambda x: f"{st.mean(x):.2f} ± {sd(x):.2f}"
    dd = lambda t: "/".join(f"{x:+.2f}" for x in t[0]) + f"(均值 {t[1]:+.2f},门限 {t[2]:.2f})"
    print(f"| {r}% | {f(g['sup'])} | {f(g['fm'])} | {f(g['um'])} | {dd(a)} | {verdict_gain(*a)} | {dd(b)} | {verdict_gain(*b)} | {dd(c)} | {verdict_vs(*c)} |")

print("\n## UniMatch 式漂移(10–40%:第 5T/6 附近的记录轮与最后一轮;精确率为测试集)\n")
print("| 运行 | 测试 IoU | 精确率 | pl_pos(轮) | pl_pos(最后) | 判定 |")
print("|---|---|---|---|---|---|")
for r in (10, 20, 40):
    for s in (42, 43, 44):
        t = f"whu_r50_um_r{r}_s{s}"; iou, prec = R[t]
        v, a, b = drift(t, prec)
        fa = f"{a[1]:.4f}(第 {a[0]} 轮)" if a else "NA"; fb = f"{b[1]:.4f}(第 {b[0]} 轮)" if b else "NA"
        print(f"| {t} | {iou:.2f} | {prec:.3f} | {fa} | {fb} | {v} |")

print("\n## 全量上限读法 1(R50 FixMatch 可提升空间占比,对 LEVIR R50 ± 0.10)\n")
print("| 比例 | 可提升空间 H | FM 占比 | LEVIR R50 | 是否在 ± 0.10 内 | UM 占比(只报数值) |")
print("|---|---|---|---|---|---|")
ok = []
fail3 = any(st.mean(rows[r]["fm"]) > C_r50 for r in rows)
for r in (5, 10, 20, 40):
    H = C_r50 - st.mean(rows[r]["sup"])
    fm = (st.mean(rows[r]["fm"]) - st.mean(rows[r]["sup"])) / H
    um = (st.mean(rows[r]["um"]) - st.mean(rows[r]["sup"])) / H
    inside = abs(fm - LEVIR_FM_FRAC[r]) <= 0.10
    if H >= 1.0: ok.append(inside)
    print(f"| {r}% | {H:.2f} | {fm:.3f} | {LEVIR_FM_FRAC[r]:.2f} | {'是' if inside else '否'}{'' if H >= 1.0 else '(H<1.0,不参加)'} | {um:.3f} |")
print(f"\n读法 3:C 是否低于任一比例 FM 均值 → {'是,上限定义失效' if fail3 else '否,上限有效'}")
print(f"读法 1:{'WHU 与 LEVIR 的 FixMatch 占比相近' if ok and all(ok) else '不同'}")
Ht = C_t - 71.95
print(f"\n## 全量上限读法 2(Swin-T 5%)\n\nH = {Ht:.2f};FixMatch 占比 {6.08 / Ht:.3f},UniMatch 式 {6.68 / Ht:.3f};LEVIR Swin-T 5% 为 0.30 / 0.375。")
