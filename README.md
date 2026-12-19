# sscd-strong-baseline-protocol

Code, split lists, result tables and training logs for the manuscript
*Revisiting Semi-Supervised Remote Sensing Change Detection Under Strong Supervised Baselines and Fixed Evaluation Protocols*
(Wendong Yao, Binhua Huang, Soumyabrata Dev; under review). Archived on Zenodo: [10.5281/zenodo.25390593](https://doi.org/10.5281/zenodo.25390593) (all versions; resolves to the latest).

No imagery is redistributed. All datasets are rebuilt from their official sources with the scripts in `code/data/`.

## Contents

| Path | What it holds |
|---|---|
| `code/btc_ext/` | Our training code. Each file sits next to `train.py` in the BTC repository and imports BTC's modules unchanged: `semi_train.py` (FixMatch-style), `unimatch_train.py` (UniMatch-style), `cutmixcd_btc.py` (CutMix-CD port), `vl_train.py` (BTC+VL port), `dinov2_pyramid.py` (DINOv2-S probe), `unimatch_diag*.py` (mechanism diagnostics) |
| `code/data/` | Dataset download / rebuild scripts (LEVIR-CD, WHU-CD, CDD, CLCD, GVLM) and manifest checks |
| `code/runners/` | The exact launch scripts used: `local/` (RTX 3090 Ti, WSL), `colab/` (Colab jobs and notebooks), `hpc/` (Slurm jobs; login names replaced by placeholders) |
| `splits/` | Labelled-subset lists we generated for CDD, CLCD and GVLM (seed 2026). LEVIR-CD and WHU-CD use the SemiCD-VL lists; see `splits/SEMICDVL_LISTS_SHA256.txt` |
| `results/` | Every per-run result CSV (tag, dataset, seed, epochs, F1, precision, recall, IoU, run time, resumes) in the original folder layout |
| `analysis/paper/` | `paper_data.py`, `export_tables.py`, `make_figures.py`, `check_tex_numbers.py`; `out/numbers.csv` holds every number used in the manuscript with its source file |
| `analysis/` (other) | Early-warning rule, gain-vs-headroom checks, literature values with their sources, protocol notes |
| `logs/training_logs.zip` | Our training / evaluation logs (249 files) |
| `prereg/` | Pre-registration and deviation log (`PLAN_CN.md`, in Chinese) and per-experiment result notes |

## Reproducing

1. Clone BTC at the commit used here and copy `code/btc_ext/*` next to its `train.py`:
   `git clone https://github.com/blaz-r/BTC-change-detection.git && git -C BTC-change-detection checkout db41090f2f26b84b2bd803b517756a10f0805b2f`
2. Environment (as used on Colab and locally): `torch==2.7.0+cu118 torchvision==0.22.0+cu118 lightning==2.6.6 torchmetrics==1.7.2 albumentations==2.0.8 transformers==4.48.3 timm==1.0.31` (full list in `code/runners/colab/colabcli/job_r50_10.py`, `PKGS`).
3. Build the data with `code/data/` (LEVIR-CD from the Hugging Face copy used by BTC, WHU-CD from the official archive, CDD from the official release, CLCD / GVLM from the Hugging Face releases used by BTC); the scripts check manifests.
4. Launch commands, seeds (42, 43, 44) and configurations are in `code/runners/`. Results are written as one CSV row per run.
5. Regenerate the tables, figures and `numbers.csv`: `python analysis/paper/export_tables.py --root <project root>` and `python analysis/paper/make_figures.py --pdf`.
6. Regenerate Supplementary Tables S1-S7: `python analysis/paper/export_supplementary.py --root <project root>` (Fig. S1 additionally needs the rebuilt WHU-CD tiles and the seed-42 predictions, which are not redistributed).

Protocol: about 6,000 iterations per low-label setting, last-epoch model, test split scored once, three seeds, paired rule (all three per-seed differences share a sign and the absolute mean difference exceeds the sum of the two sample standard deviations).

## Official-code reruns

The official repositories were run unchanged and are not copied here: UniMatch (commit 0324f3dd), SemiCD-VL (commit 7379e5d8), CutMix-CD (release archive CutMixCD_097cd102). Our launch scripts are in `code/runners/local/semicdvl/`, `code/runners/local/cutmix/` and `code/runners/hpc/`. See `THIRD_PARTY.md`.

## Licence

Code: MIT (`LICENSE`). Split lists, result tables, logs and analysis outputs: CC BY 4.0 (`LICENSE-data`). Third-party code and datasets keep their own terms (`THIRD_PARTY.md`).
