"""Retrospective harvest (PLAN 2026-11-30 17:40): pl_pos trajectories and final test/val metrics of every semi-supervised run
whose training log survives. Read-only. Writes runs.json next to this file."""
import json, os, re, glob
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
files = sorted(set(glob.glob(f"{ROOT}/**/*.log", recursive=True)) | set(glob.glob(f"{ROOT}/semi2/colab/*.ipynb")))
runs = {}
hdr = re.compile(r"^---- (?:\S+ \S+ (?:UTC )?)?(\S+?):")
ep = re.compile(r"epoch (\d+)/(\d+) .*?pl_pos=([0-9.]+)")
keep = re.compile(r"keep=([0-9.]+)")
plprec = re.compile(r"pl_prec=([0-9.]+)")
for f in files:
    txt = open(f, errors="ignore").read()
    if f.endswith(".ipynb"):
        try:
            nb = json.loads(txt); txt = "\n".join("".join(o.get("text", "")) if isinstance(o.get("text", ""), list) else o.get("text", "")
                                                   for c in nb["cells"] for o in c.get("outputs", []))
        except Exception:
            continue
    cur = None
    for line in txt.splitlines():
        m = hdr.match(line)
        if m and "smoke" not in m.group(1):
            cur = m.group(1); continue
        if "RESULT {" in line:
            try:
                r = json.loads(line.split("RESULT ", 1)[1])
            except Exception:
                continue
            t = r["tag"]; d = runs.setdefault(t, {"traj": {}, "src": set()})
            d.update({k: r[k] for k in ("dataset", "seed", "epochs", "lambda_u", "tau", "Precision", "Recall", "cIoU")}); d["src"].add(os.path.relpath(f, ROOT))
            continue
        m = ep.search(line)
        if m and cur and "smoke" not in cur:
            d = runs.setdefault(cur, {"traj": {}, "src": set()})
            e, tot = int(m.group(1)), int(m.group(2))
            k = keep.search(line); p = plprec.search(line)
            d["traj"][e] = {"pl_pos": float(m.group(3)), "keep": float(k.group(1)) if k else None, "pl_prec": float(p.group(1)) if p else None}
            d["total"] = tot; d["src"].add(os.path.relpath(f, ROOT))
out = {t: {**{k: v for k, v in d.items() if k != "src"}, "src": sorted(d["src"]), "traj": {str(k): v for k, v in sorted(d["traj"].items())}}
       for t, d in runs.items() if d["traj"]}
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs.json"), "w"), indent=1)
for t, d in sorted(out.items()):
    tr = d["traj"]; ks = sorted(int(k) for k in tr)
    print(f"{t:32s} {d.get('dataset','?'):16s} tot {d.get('total')} n {len(ks):3d} P {d.get('Precision',float('nan')):.3f} IoU {d.get('cIoU',float('nan')):.4f} pl_pos first/last {tr[str(ks[0])]['pl_pos']:.3f}/{tr[str(ks[-1])]['pl_pos']:.3f}")
