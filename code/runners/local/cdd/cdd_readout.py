"""CDD R50 5% / 10% readout, PLAN_CN.md 2026-11-30 18:20 readings 1-3 (reading 4 after the upper bound). Reads only
logs/main_results.csv and logs/main.log; no training. Usage: python3 cdd_readout.py [C_upper_bound]"""
import csv, json, re, statistics as st, sys
R = {r["tag"]: (100 * float(r["cIoU"]), float(r["Precision"])) for p in ("logs/main_results.csv", "../extra/logs/extra_results.csv") for r in csv.DictReader(open(p))}
PL, buf = {}, {}
for line in [l for p in ("logs/main.log", "../extra/logs/extra.log") for l in open(p, errors="replace")]:
    m = re.search(r"epoch (\d+)/(\d+) .*pl_pos=([0-9.]+)", line)
    if m: buf[int(m.group(1))] = float(m.group(3))
    elif "RESULT {" in line:
        t = json.loads(line.split("RESULT ", 1)[1])["tag"]
        if buf: PL[t] = buf
        buf = {}
P0 = {5: 0.1200, 10: 0.1201, 20: 0.1202, 40: 0.1255}; LEV = {5: 0.30, 10: 0.28, 20: 0.30, 40: 0.24}
C = float(sys.argv[1]) if len(sys.argv) > 1 else None
sd = st.stdev
def cmp(a, b):
    d = [x - y for x, y in zip(a, b)]; m = st.mean(d); t = sd(a) + sd(b)
    return d, m, t
def g(d, m, t): return "有可测增益" if all(x > 0 for x in d) and m > t else "无可测增益"
def v(d, m, t): return "优于" if all(x > 0 for x in d) and m > t else ("劣于" if all(x < 0 for x in d) and -m > t else "不可分辨")
f = lambda x: f"{st.mean(x):.2f} ± {sd(x):.2f}"
dd = lambda t: "/".join(f"{x:+.2f}" for x in t[0]) + f"(均值 {t[1]:+.2f},门限 {t[2]:.2f})"
print("# CDD R50 5% / 10% / 20% / 40% 读法(cdd_readout.py;只读已完成结果)\n")
print("| 比例 | 纯监督 | FixMatch | UniMatch 式 | FM−纯监督 | 判定 | UM−纯监督 | 判定 | UM−FM | 判定 |\n|---|---|---|---|---|---|---|---|---|---|")
G = {}
for r in (5, 10, 20, 40):
    x = {m: [R[f"cdd_r50_{m}_r{r}_s{s}"][0] for s in (42, 43, 44)] for m in ("sup", "fm", "um")}; G[r] = x
    a, b, c = cmp(x["fm"], x["sup"]), cmp(x["um"], x["sup"]), cmp(x["um"], x["fm"])
    print(f"| {r}% | {f(x['sup'])} | {f(x['fm'])} | {f(x['um'])} | {dd(a)} | {g(*a)} | {dd(b)} | {g(*b)} | {dd(c)} | {v(*c)} |")
print("\n## 漂移(相对门限;p0 = 标注集变化像素占比;精确率为测试集;UniMatch 式按写定判,FixMatch 并报)\n")
print("| 运行 | IoU | 精确率 | 最后记录点 pl_pos | pl_pos / p0 | 判定 |\n|---|---|---|---|---|---|")
for r in (5, 10, 20, 40):
    for m in ("um", "fm"):
        for s in (42, 43, 44):
            t = f"cdd_r50_{m}_r{r}_s{s}"; iou, p = R[t]; e = max(PL[t]); q = PL[t][e]; k = q / P0[r]
            j = "漂移" if p < 0.70 and k >= 1.5 else ("无漂移" if p >= 0.85 and k < 1.2 else "不确定")
            print(f"| {t} | {iou:.2f} | {p:.3f} | {q:.4f}(第 {e} 轮) | {k:.2f} | {j} |")
if C:
    print(f"\n## 可提升空间(C = {C:.2f})\n\n| 比例 | H | FM 占比 | LEVIR R50 | ± 0.10 内 | UM 占比 |\n|---|---|---|---|---|---|")
    for r in (5, 10, 20, 40):
        s0 = st.mean(G[r]["sup"]); H = C - s0; fm = (st.mean(G[r]["fm"]) - s0) / H; um = (st.mean(G[r]["um"]) - s0) / H
        print(f"| {r}% | {H:.2f} | {fm:.3f} | {LEV[r]:.2f} | {'是' if abs(fm - LEV[r]) <= 0.10 else '否'} | {um:.3f} |")
    print("上限有效" if all(C >= st.mean(G[r]["fm"]) for r in G) else "上限定义失效")
