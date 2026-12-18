#!/bin/bash -l
# Sonic setup for the official SemiCD-VL WHU-CD 5% reproduction (PLAN_CN.md 2026-12-06 23:10). Run on the login node with nohup.
# Same code (commit 7379e5d8), same environment versions as on the local machine, WHU rebuilt from the official archive
# with the same whu_build.py and checked against the same manifest hash; released pseudo-labels uploaded and md5-checked.
# Ends by submitting a 1-epoch smoke job (dev partition) and, dependent on its success, the 3 repeats as a job array.
set -u
S=$HOME/scratch/sv; U=$S/upload; mkdir -p $S/logs; cd $S
st(){ echo "$1 $(date -u '+%F %T')" > $S/setup.status; }
fail(){ echo "FAIL: $1"; st "FAIL $1"; exit 1; }
st RUNNING; echo "==== $(date -u) setup on $(hostname)"
module load anaconda3/2023.09-0-gcc-11.5.0-mxpgp2g || fail module
source "$(conda info --base)/etc/profile.d/conda.sh" || fail conda-sh
# 1. code
if [ ! -d repo/.git ]; then git clone -q https://github.com/likyoo/SemiCD-VL.git repo || fail clone; fi
git -C repo checkout -q 7379e5d8 || fail checkout; git -C repo log -1 --format='commit %H'
# 2. environment (versions as semicdvl/env_install.sh on the local machine)
[ -d $S/env ] || conda create -y -q -p $S/env python=3.7 || fail create
conda activate $S/env || fail activate; python -V
if ! pip show torch mmcv-full mmsegmentation >/dev/null 2>&1; then
  pip install -q --no-cache-dir torch==1.10.1+cu113 torchvision==0.11.2+cu113 -f https://download.pytorch.org/whl/torch_stable.html || fail torch
  pip install -q --no-cache-dir mmcv-full==1.4.4 -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.10.0/index.html || fail mmcv
  pip install -q --no-cache-dir -r repo/requirements.txt || fail requirements
fi
python -c "import cv2" 2>&1 | grep -q libGL && { pip uninstall -y -q opencv-python; pip install -q --no-cache-dir opencv-python-headless==4.6.0.66 || fail cv2; }
pip install -q --no-cache-dir gdown || fail gdown
pip freeze > $S/logs/env_freeze.txt
python -c "import torch, torchvision, mmcv, mmseg, cv2; print('torch', torch.__version__, 'mmcv', mmcv.__version__, 'mmseg', mmseg.__version__, 'cv2', cv2.__version__)" || fail imports
# 3. ImageNet weights, same file as locally
mkdir -p repo/pretrained
[ -s repo/pretrained/resnet50.pth ] || gdown -q 1mqUrqFvTQ0k5QEotk4oiOFyP6B9dVZXS -O repo/pretrained/resnet50.pth || fail resnet50
echo "d0e6a7d12773915d5fa0b389ffd6319a  repo/pretrained/resnet50.pth" | md5sum -c || fail resnet50-md5
# 4. WHU-CD-256 rebuilt and checked against the local manifest
if [ ! -f $S/whu.ok ]; then
  python $U/whu_build.py $S/whu_raw $S/semicd_btc || fail whu-build
  python $U/whu_manifest.py $S/whu_raw $S/semicd_btc $S/whu_manifest.csv | tee $S/logs/whu_manifest.txt || fail whu-manifest
  grep -q "29ba9cfb22d831040dc858f95f4482ba506f04a9425c9a7ae94e31f63c5752c6" $S/logs/whu_manifest.txt || fail whu-manifest-mismatch
  touch $S/whu.ok
fi
mkdir -p repo/data; ln -sfn $S/whu_raw/whu256 repo/data/WHU-CD-256
n=$(ls repo/data/WHU-CD-256/A | wc -l); echo "WHU-CD-256: $n patches"; [ "$n" = 7434 ] || fail whu-count
# 5. released pseudo-labels (uploaded from the local copy), md5 as recorded locally
cd $U; grep whu pl_md5.txt | sed "s#\./gen_[a-z_]*/##" | md5sum -c || { md5sum *.zip; fail pseudo-md5; }; cd $S/repo
python - <<P || fail unzip
import zipfile, os
for sub, z in (("gen_cd_label", "whu-cd_instance_mask-iou_0.0_direct_abs_ignore_0.8.zip"), ("gen_seg_label", "whu-cd_direct_abs_ignore_0.8.zip")):
    os.makedirs(sub, exist_ok=True)
    if not os.path.isdir(os.path.join(sub, z[:-4])):
        zipfile.ZipFile(os.path.join("$U", z)).extractall(sub); print("unpacked", sub, z)
P
# 6. official config for exp 48 (WHU-CD), 5% split
python - <<'P' > $S/c48.txt || fail cfg
from experiments import save_experiment_cfgs
cfgs, files = save_experiment_cfgs(48)
print(files[[c["split"] for c in cfgs].index("5%")])
P
C=$(cat $S/c48.txt); echo "config $C"; grep -E "^(epochs|batch_size|lr|conf_thresh|split|data_root|vl_label_root|vl_change_label_root|crop_size):" "$C"
sed -E "s/^epochs: .*/epochs: 1/" "$C" > configs/generated/smoke_whu5.yaml
# 7. submit: smoke (1 epoch) then the 3 repeats if the smoke succeeds
cd $S
J1=$(sbatch --parsable -p dev -t 00:55:00 $U/job_whu.sh smoke 2>/dev/null) || J1=$(sbatch --parsable -p csgpu --constraint="a100|v100" -t 02:00:00 $U/job_whu.sh smoke) || fail submit-smoke
echo "smoke job $J1"; echo $J1 > $S/smoke_job.txt
J2=$(sbatch --parsable --dependency=afterok:$J1 --array=1-3 -p csgpu --constraint="a100|v100" $U/job_whu.sh rep) || fail submit-array
echo "array job $J2"; echo $J2 > $S/array_job.txt
st "DONE smoke=$J1 array=$J2"; echo "==== $(date -u) setup done"
