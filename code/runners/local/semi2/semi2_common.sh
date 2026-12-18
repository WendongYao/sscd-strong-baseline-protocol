# Shared setup for the step-2 scripts (sourced). Defines paths, activates the environment, copies semi_train.py into the BTC repo.
BASE=/mnt/c/Users/Jupyter/Desktop/elsevier_multimodalSingleStep/route3_20261009/Exp_CD_20261120/semi2
LOG=$BASE/logs; mkdir -p "$LOG"
export PATH=/usr/lib/wsl/lib:$PATH
source "$HOME/miniforge3/etc/profile.d/conda.sh" || { echo "FAIL conda-profile"; exit 1; }
conda activate btc_env || { echo "FAIL activate"; exit 1; }
W=$HOME/work; OUT=$W/semicd_btc; STATE=$W/semi2_state; mkdir -p "$STATE"
cd "$W/BTC-change-detection" || { echo "FAIL cd"; exit 1; }
cp "$BASE/semi_train.py" ./semi_train.py || { echo "FAIL copy"; exit 1; }
# mkcfg <dataset> <iterations> -> writes configs/exp/semi2_<dataset>_<iterations>.yaml, sets CFG EP IPE KSTATE
mkcfg(){
  local DS=$1 ITERS=$2
  local N; N=$(ls "$OUT/$DS/train/A" | wc -l)
  local IPE_CEIL=$(( (N + 31) / 32 )); IPE=$(( N / 32 ))
  EP=$(( (ITERS + IPE_CEIL - 1) / IPE_CEIL ))          # same epoch rule as step 1 (500 / 261 / 134 / 68 for 6000 iterations)
  KSTATE=$(( 600 / IPE )); [ "$KSTATE" -lt 1 ] && KSTATE=1
  CFG=configs/exp/semi2_${DS}_${ITERS}.yaml
  sed -E "s#^(\s*dataset:\s*).*#\1\"$DS\"\n  use_hf: False\n  data_path: \"$OUT\"#" configs/exp/BTC-T.yaml > "$CFG"
  sed -i -E "s/^(\s*epochs:\s*)[0-9]+/\1$EP/; s/^(vis_path:\s*)True/\1False/" "$CFG"
}
