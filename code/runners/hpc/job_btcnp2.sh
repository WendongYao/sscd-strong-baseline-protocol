#!/bin/bash -l
#SBATCH -J btcnp
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 12:00:00
#SBATCH -o logs/slurm_%x_%A_%a.out
# job_btcnp2.sh = job_btcnp.sh with the data-copy fix of PLAN_CN.md 2026-12-10 12:30; otherwise unchanged.
# PLAN_CN.md 2026-12-10 11:50 (step 2): BTC + semi_train.py, ResNet-50 without pretrained weights. $1 = smoke (two 1-epoch runs,
# supervised and FixMatch, on whu_semi20; NOT results) or rep (array index = line of btcnp_queue.txt). Data, BTC code, config,
# state and log all live on the node's local disk (12-09: Remote I/O errors on /scratch); the log is copied back every 60 s
# and the result line is written to logs/btcnp_res_<TAG>.csv at the end. Training is the Colab queue's, unchanged.
set -u
S=$HOME/scratch/sv; U=$S/upload; B=$S/btc
export PATH=$S/btcenv/bin:$PATH HF_HOME=$S/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline MPLBACKEND=Agg
nvidia-smi --query-gpu=name,memory.total --format=csv; which python
python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0))" || exit 1
L=${TMPDIR:-/tmp}/btcnp_${SLURM_JOB_ID}; mkdir -p $L/data/full $L/state; trap 'rm -rf $L' EXIT; df -h $L | tail -1
cpr(){ for k in 1 2 3; do cp -rL "$1" "$2" && return 0; echo "copy $1 failed (try $k)"; rm -rf "$2"; sleep 30; done; return 1; }
cpr $B/BTC-change-detection $L/btc || exit 1
echo "c79a52623e9697faf2de40c5071b68a0454054b8dfd77104c40ffe57c7c2a754  $L/btc/semi_train.py" | sha256sum -c || exit 1
run1(){ # $1 TAG $2 DATASET $3 SEED $4 LENGTH $5 LAMBDA_U $6 TAU $7 CUTMIX $8 SOURCE $9 result csv
  local TAG=$1 DS=$2 SRC=$8 D POOL CFG EP IPE K LOG RC
  case $SRC in levir) D=$S/levir_btc; POOL=levir;; whu) D=$S/semicd_btc; POOL=whu;; *) echo "bad source $SRC"; return 1;; esac
  [ -d $L/data/full/$POOL/train ] || { mkdir -p $L/data/full/$POOL; cpr $D/full/$POOL/train $L/data/full/$POOL/train || return 1; }
  # 12-10 12:30 fix: copy every subfolder of the dataset that is not there yet (for full/<pool> the pool train folder is already
  # there, and the old line then skipped test/), and stop if train or test is empty
  mkdir -p $L/data/$DS; for sub in $(ls $D/$DS/); do [ -e $L/data/$DS/$sub ] || cpr $D/$DS/$sub $L/data/$DS/$sub || return 1; done
  [ "$(ls $L/data/$DS/train/A 2>/dev/null | wc -l)" -gt 0 ] && [ "$(ls $L/data/$DS/test/A 2>/dev/null | wc -l)" -gt 0 ] || { echo "$DS: empty train or test"; return 1; }
  echo "data $DS: train $(ls $L/data/$DS/train/A | wc -l), test $(ls $L/data/$DS/test/A | wc -l); pool full/$POOL/train $(ls $L/data/full/$POOL/train/A | wc -l)"
  read CFG EP IPE K <<< "$(cd $L/btc && python $U/btcnp_cfg.py $L/btc $DS $4 $L/data)" || return 1
  [ -n "$K" ] || { echo "config failed"; return 1; }
  LOG=$L/$TAG.log; touch $LOG; ( while sleep 60; do cp $LOG $S/logs/btcnp_$TAG.log 2>/dev/null; done ) & local CP=$!
  echo "---- $(date -u) $TAG on $(hostname): $DS, seed $3, $EP epochs x $IPE iterations, lambda_u $5, tau $6, cutmix $7, semi_train.py, r50np, $CFG" | tee -a $LOG
  grep -E '^\s*(pretrained|model_name|epochs|dataset|data_path):|^config_tag' $L/btc/$CFG | tee -a $LOG
  (cd $L/btc && python -u semi_train.py --config $CFG --seed $3 --tag $TAG --unl_root $L/data/full/$POOL/train \
     --lambda_u $5 --tau $6 --cutmix_p $7 --state_dir $L/state/$TAG --state_every $K --log_every 10 --results_csv $L/res_$TAG.csv) >> $LOG 2>&1; RC=$?
  kill $CP 2>/dev/null
  echo "$TAG exit $RC $(date -u)" | tee -a $LOG
  for k in 1 2 3; do cp $LOG $S/logs/btcnp_$TAG.log && break; sleep 30; done
  grep -q "^$TAG," $L/res_$TAG.csv 2>/dev/null || { echo "$TAG: no result line"; return 1; }
  for k in 1 2 3; do cp $L/res_$TAG.csv $9 && break; sleep 30; done
  [ "$RC" = 0 ]
}
if [ "${1:-}" = smoke ]; then
  run1 btcnp_smoke_sup whu_semi20 42 E1 0   0.99 0.5 whu $S/logs/btcnp_smoke_sup.csv || exit 1
  run1 btcnp_smoke_fm  whu_semi20 42 E1 1.0 0.99 0.5 whu $S/logs/btcnp_smoke_fm.csv || exit 1
  echo "smoke done (not results)"
else
  LINE=$(grep -v '^#' $U/btcnp_queue.txt | grep . | sed -n "${SLURM_ARRAY_TASK_ID}p"); [ -n "$LINE" ] || exit 1
  set -- $LINE
  if [ -f $S/logs/btcnp_res_$1.csv ]; then echo "$1 already done"; exit 0; fi
  run1 "$@" $S/logs/btcnp_res_$1.csv || exit 1
fi
