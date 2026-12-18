#!/usr/bin/env bash
set -u; B=/mnt/c/Users/Jupyter/Desktop/elsevier_multimodalSingleStep/route3_20261009/Exp_CD_20261120/analysis/gain_law; exec > >(tee -a $B/prior_check.log) 2>&1
source "$HOME/miniforge3/etc/profile.d/conda.sh" && conda activate btc_env && python -u $B/prior_check.py "$HOME/work/semicd_btc" $B/splits_semicdvl /mnt/c/Users/Jupyter/Desktop/elsevier_multimodalSingleStep/route3_20261009/Exp_CD_20261120/cdd/splits $B/prior_check.json && echo FINISHED
