# Third-party code and data (not redistributed here)

| Item | Source | Version used | Use in this project |
|---|---|---|---|
| BTC | https://github.com/blaz-r/BTC-change-detection | commit db41090f2f26b84b2bd803b517756a10f0805b2f | Supervised recipe; `code/btc_ext/` imports its modules |
| UniMatch | https://github.com/LiheYoung/UniMatch | commit 0324f3dd | Unchanged reruns; one-line `.abs()` counterfactual; its released training logs were read, not copied |
| SemiCD-VL | https://github.com/likyoo/SemiCD-VL | commit 7379e5d8 | Unchanged reruns; LEVIR-CD / WHU-CD split lists (referenced by sha256); offline pseudo-labels used by BTC+VL (not copied) |
| CutMix-CD | https://github.com/SQD1/CutMixCD | release archive CutMixCD_097cd102 | Unchanged reruns (plus `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` for torch >= 2.6); port in `code/btc_ext/cutmixcd_btc.py` |
| LEVIR-CD | Chen and Shi, Remote Sensing 2020 | Hugging Face copy used by BTC | Rebuilt by `code/data/build_levir.py` |
| WHU-CD | Ji et al., IEEE TGRS 2019 | official archive (gpcv.whu.edu.cn) | Rebuilt by `code/data/whu_build.py` |
| CDD | Lebedev et al., ISPRS Archives 2018 | official release, real subset | Rebuilt by `code/data/cdd_build.py` |
| CLCD | Liu et al., IEEE JSTARS 2022 | Hugging Face ericyu/CLCD_Cropped_256 (revision be19071d) | Rebuilt by `code/data/nd_build.py` |
| GVLM | Zhang et al., ISPRS JPRS 2023 | Hugging Face ericyu/GVLM_Cropped_256 (revision 0de0559e) | Rebuilt by `code/data/nd_build.py` |

Each item keeps its own licence or terms of use; obtain the datasets from their official sources.
