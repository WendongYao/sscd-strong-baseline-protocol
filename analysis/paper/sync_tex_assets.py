"""Copy the exported figures and tables into paper_tex/ (run after export_tables.py and make_figures.py --pdf).

Usage:  python analysis/paper/sync_tex_assets.py [--root <Exp_CD_20261120>]
Copies only generated assets; never touches paper_tex/sections/, main.tex, refs.bib or tables/table_VII_guidelines.tex.
"""
import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIGS = {f"analysis/paper/out/fig{i}.pdf": f"figures/fig{i}.pdf" for i in range(1, 6)}
FIGS["whu/fig7/fig7_whu_qualitative.png"] = "figures/fig6_whu_qualitative.png"
TABLES = ["table_I_datasets", "table_II_literature", "table_III_main", "table_IV_combined", "table_V_combined",
          "table_VI_selection"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    root = Path(ap.parse_args().root)
    pt = root / "paper_tex"
    (pt / "figures").mkdir(parents=True, exist_ok=True)
    (pt / "tables").mkdir(parents=True, exist_ok=True)
    pairs = list(FIGS.items()) + [(f"analysis/paper/out/{t}.tex", f"tables/{t}.tex") for t in TABLES]
    missing = 0
    for src, dst in pairs:
        s = root / src
        if not s.exists():
            print("MISSING", src)
            missing += 1
            continue
        shutil.copyfile(s, pt / dst)
        print("copied", src, "->", "paper_tex/" + dst)
    print("done" if not missing else f"done, {missing} missing (run 1_paper_export.bat first)")


if __name__ == "__main__":
    main()
