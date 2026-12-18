#!/usr/bin/env bash
set -u; exec > >(tee -a /mnt/c/Users/Jupyter/Desktop/elsevier_multimodalSingleStep/route3_20261009/Exp_CD_20261120/analysis/collapse_warning/priors.log) 2>&1
source "$HOME/miniforge3/etc/profile.d/conda.sh" && conda activate btc_env && python -u /mnt/c/Users/Jupyter/Desktop/elsevier_multimodalSingleStep/route3_20261009/Exp_CD_20261120/analysis/collapse_warning/priors.py "$HOME/work/semicd_btc" /mnt/c/Users/Jupyter/Desktop/elsevier_multimodalSingleStep/route3_20261009/Exp_CD_20261120/analysis/collapse_warning/priors.json && echo DONE
