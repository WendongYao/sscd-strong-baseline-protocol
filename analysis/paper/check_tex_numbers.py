"""Check every number written in the paper text against analysis/paper/out/numbers.csv.

Usage:
  python analysis/paper/check_tex_numbers.py                      # all paper_tex/sections/*.tex (+ abstract in main.tex)
  python analysis/paper/check_tex_numbers.py paper_tex/sections/sec4_gains.tex
  python analysis/paper/check_tex_numbers.py --ints               # also check integers (off by default)

What is checked: numbers in non-comment text (decimals, and anything followed by % or \\%), after removing
\\label, \\ref, \\cite, \\input, \\includegraphics, environment names, lengths and \\input'ed tables.
A number matches a numbers.csv row if, rounded to the decimals as written, it equals the row's value or sd
(sign ignored, since the text may write "lower by 1.93"); for rows whose unit is 'fraction', value x 100 is tried too.
Integers / constants that are protocol settings (seeds, thresholds) can be listed in paper_tex/number_whitelist.txt.
Exit code 1 if any number is not found.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
NUM = re.compile(r"(?<![\w.\\])([-−+]?\d+(?:\.\d+)?)(\s*\\?%)?")
STRIP = [r"\\(?:label|ref|eqref|cite|citep|citet|nocite|input|include|bibliography|bibliographystyle|url|href)\*?(?:\[[^\]]*\])?\{[^}]*\}",
         r"\\includegraphics(?:\[[^\]]*\])?\{[^}]*\}", r"\\(?:begin|end)\{[^}]*\}(?:\[[^\]]*\])?(?:\{[^}]*\})?",
         r"\\(?:hspace|vspace|setlength|addtolength)\*?\{[^}]*\}(?:\{[^}]*\})?", r"[-\d.]+\s*\\(?:linewidth|textwidth|columnwidth)",
         r"\\[a-zA-Z]+\d+"]


def strip_comments(line: str) -> str:
    out, i = [], 0
    while i < len(line):
        if line[i] == "\\" and i + 1 < len(line):
            out.append(line[i:i + 2]); i += 2; continue
        if line[i] == "%":
            break
        out.append(line[i]); i += 1
    return "".join(out)


def load_candidates(path: Path):
    n = pd.read_csv(path)
    rows = []
    for _, r in n.iterrows():
        for col in ("value", "sd"):
            v = r[col]
            if pd.isna(v):
                continue
            rows.append((abs(float(v)), f"{r.key}{'' if col == 'value' else ' (sd)'}"))
            if str(r.unit) == "fraction":
                rows.append((abs(float(v)) * 100, f"{r.key} (x100)"))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--numbers", default=str(ROOT / "analysis/paper/out/numbers.csv"))
    ap.add_argument("--ints", action="store_true", help="also check integers without % sign")
    ap.add_argument("--show-ok", action="store_true")
    a = ap.parse_args()
    files = [Path(f) for f in a.files] or sorted((ROOT / "paper_tex/sections").glob("*.tex")) + [ROOT / "paper_tex/main.tex"]
    cand = load_candidates(Path(a.numbers))
    wl_path = ROOT / "paper_tex/number_whitelist.txt"
    whitelist = set()
    if wl_path.exists():
        for line in wl_path.read_text(encoding="utf-8").splitlines():
            line = line.split("#")[0].strip()
            if line:
                whitelist.add(line)
    bad = ok = 0
    for f in files:
        in_abstract = f.name != "main.tex"
        for ln, raw in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if f.name == "main.tex":
                if r"\begin{abstract}" in raw:
                    in_abstract = True
                    continue
                if r"\end{abstract}" in raw:
                    in_abstract = False
                if not in_abstract:
                    continue
            text = strip_comments(raw)
            text = re.sub(r"(?<=\d)\s*(?:--|–|—)\s*(?=[-$]*\d)", " ~ ", text)  # ranges a--b: both ends positive
            for pat in STRIP:
                text = re.sub(pat, " ", text)
            for m in NUM.finditer(text):
                s, pct = m.group(1).replace("−", "-"), m.group(2)
                if "." not in s and not pct and not a.ints:
                    continue
                if s.lstrip("+-") in whitelist:
                    continue
                d = len(s.split(".")[1]) if "." in s else 0
                x = abs(float(s))
                hits = [k for v, k in cand if round(v, d) == round(x, d)]
                if hits:
                    ok += 1
                    if a.show_ok:
                        print(f"OK    {f.name}:{ln}  {s}  <- {', '.join(hits[:3])}{' ...' if len(hits) > 3 else ''}")
                else:
                    bad += 1
                    near = sorted(cand, key=lambda t: abs(t[0] - x))[:3]
                    print(f"CHECK {f.name}:{ln}  {s}{pct or ''}  not in numbers.csv at {d} decimals; nearest: "
                          + "; ".join(f"{k} = {v:.{max(d, 2)}f}" for v, k in near))
    print(f"\n{ok} matched, {bad} to check ({len(files)} files)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
