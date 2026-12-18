#!/bin/bash -l
# PLAN_CN.md 2026-12-10 11:50 (step 2). Runs on the login node (nohup): BTC environment (same package versions as the Colab
# queues, Python 3.11), BTC commit db41090f, semi_train.py (sha256 checked), Hugging Face cache for microsoft/resnet-50 (the
# compute nodes run offline), data checks on the LEVIR and WHU builds already on Sonic, a config dry-run, then submits the smoke
# job (two 1-epoch runs, not results) and, if it succeeds, the 15 runs of btcnp_queue.txt as one job array (A100 only).
set -u
S=$HOME/scratch/sv; U=$S/upload; B=$S/btc; mkdir -p $B $S/logs $S/hf; cd $S
st(){ echo "$1 $(date -u '+%F %T')" > $S/btcnp_setup.status; }
fail(){ echo "FAIL: $1"; st "FAIL $1"; exit 1; }
st RUNNING; echo "==== $(date -u) btcnp setup on $(hostname)"
SHA=c79a52623e9697faf2de40c5071b68a0454054b8dfd77104c40ffe57c7c2a754
echo "$SHA  $U/semi_train.py" | sha256sum -c || fail semi-train-sha
n=$(grep -v '^#' $U/btcnp_queue.txt | grep -c .); echo "queue: $n runs"; [ "$n" = 15 ] || fail queue-count
[ -f $S/btcnp_array_job.txt ] && fail "already-submitted-$(cat $S/btcnp_array_job.txt)"
# 1. environment
module load anaconda3/2023.09-0-gcc-11.5.0-mxpgp2g || fail module
source "$(conda info --base)/etc/profile.d/conda.sh" || fail conda-sh
[ -x $S/btcenv/bin/python ] || conda create -y -q -p $S/btcenv python=3.11 || fail create
E=$S/btcenv/bin
PKGS="torch==2.7.0+cu118 torchvision==0.22.0+cu118 lightning==2.6.6 torchmetrics==1.7.2 albumentations==2.0.8 albucore==0.0.24 \
transformers==4.48.3 tokenizers==0.21.4 safetensors==0.8.0 timm==1.0.31 jsonargparse==4.53.0 numpy==2.2.6 datasets==3.6.0 \
huggingface_hub==0.36.2 opencv-python-headless==5.1.0.95 pillow==12.3.0 pandas==2.3.3 scipy==1.15.3 einops==0.8.2 yacs==0.1.8 \
h5py==3.16.0 matplotlib==3.10.9 wandb==0.31.0 pyyaml==6.0.3 attrs"
if [ ! -f $S/btcenv/.ok ]; then
  $E/pip install -q --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cu118 $PKGS || fail pip
  touch $S/btcenv/.ok
fi
$E/pip freeze > $S/logs/btcnp_env_freeze.txt
$E/python -c 'import sys, torch, lightning, albumentations, torchmetrics, transformers; print("python", sys.version.split()[0], "| torch", torch.__version__, "| lightning", lightning.__version__, "| albumentations", albumentations.__version__, "| torchmetrics", torchmetrics.__version__, "| transformers", transformers.__version__)' || fail imports
# 2. code
[ -d $B/BTC-change-detection/.git ] || git clone -q https://github.com/blaz-r/BTC-change-detection.git $B/BTC-change-detection || fail clone
git -C $B/BTC-change-detection checkout -q db41090f2f26b84b2bd803b517756a10f0805b2f || fail checkout
git -C $B/BTC-change-detection rev-parse HEAD
cp $U/semi_train.py $B/BTC-change-detection/semi_train.py && echo "$SHA  $B/BTC-change-detection/semi_train.py" | sha256sum -c || fail copy-semi-train
[ "$(grep -cE '^\s*pretrained:\s*True' $B/BTC-change-detection/configs/exp/BTC-T.yaml)" = 1 ] || fail btc-config
# 3. Hugging Face cache (compute nodes run with HF_HUB_OFFLINE=1)
HF_HOME=$S/hf $E/python -c "from huggingface_hub import snapshot_download; print(snapshot_download('microsoft/resnet-50'))" || fail hf-cache
# 4. data already on Sonic (LEVIR: levir_build.py, manifest = local; WHU: whu_build.py, manifest = local)
chk(){ local c; c=$(ls $1/A 2>/dev/null | wc -l); echo "$1: $c"; [ -z "${2:-}" ] || [ "$c" = "$2" ] || fail "count-$1"; }
chk $S/levir_btc/levir_semi20/train 1424; chk $S/levir_btc/levir_semi20/test 2048; chk $S/levir_btc/full/levir/train 7120
chk $S/semicd_btc/whu_semi20/train 1189; chk $S/semicd_btc/whu_semi20/test; chk $S/semicd_btc/full/whu/train 5947; chk $S/semicd_btc/full/whu/test
# 5. config dry-run on the real BTC-T.yaml (written to a scratch copy, then removed)
T=$(mktemp -d); cp -r $B/BTC-change-detection/configs $T/ && mkdir -p $T/x
for a in "levir_btc levir_semi20 I6000" "semicd_btc whu_semi20 I6000" "semicd_btc full/whu E100"; do
  set -- $a; r=$($E/python $U/btcnp_cfg.py $T $2 $3 $S/$1) || fail "cfg-$2"; echo "config $2 $3 -> $r"
done
rm -rf $T
# 6. submit: smoke, then the 15 runs if the smoke succeeds
J1=$(sbatch --parsable -p csgpu --constraint=a100 -t 01:30:00 $U/job_btcnp.sh smoke) || fail submit-smoke
echo "smoke job $J1"; echo $J1 > $S/btcnp_smoke_job.txt
J2=$(sbatch --parsable --dependency=afterok:$J1 --array=1-15 -p csgpu --constraint=a100 -t 12:00:00 $U/job_btcnp.sh rep) || fail submit-array
echo "array job $J2"; echo $J2 > $S/btcnp_array_job.txt
squeue -u $USER
st "DONE smoke=$J1 array=$J2"; echo "==== $(date -u) btcnp setup done"
