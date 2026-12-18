#!/bin/bash -l
# Sonic setup for the official UniMatch reproduction (PLAN_CN.md 2026-12-06 23:40): LEVIR-CD 5% and WHU-CD 5%, 3 repeats each,
# exactly as the local unimatch_official.sh (commit 0324f3dd, only data_root changed), in the same environment as SemiCD-VL.
# Waits for the SemiCD-VL setup (environment, WHU data, ImageNet weights) to finish first.
set -u
S=$HOME/scratch/sv; U=$S/upload; cd $S
st(){ echo "$1 $(date -u '+%F %T')" > $S/um_setup.status; }
fail(){ echo "FAIL: $1"; st "FAIL $1"; exit 1; }
st WAITING; while ! grep -q "^DONE" $S/setup.status 2>/dev/null; do grep -q "^FAIL" $S/setup.status 2>/dev/null && fail "semicdvl-setup-failed"; sleep 60; done
st RUNNING; echo "==== $(date -u) UniMatch setup on $(hostname)"
module load anaconda3/2023.09-0-gcc-11.5.0-mxpgp2g || fail module
source "$(conda info --base)/etc/profile.d/conda.sh" || fail conda-sh
# LEVIR-CD-256 rebuilt with the same build script as on Colab / locally (Hugging Face mirror of LEVIR-CD), in a separate small venv
if [ ! -f $S/levir.ok ]; then
  [ -x $S/buildenv/bin/python ] || { python3 -m venv $S/buildenv && $S/buildenv/bin/pip install -q huggingface_hub numpy pillow; } || fail buildenv
  $S/buildenv/bin/python $U/levir_build.py $S/semicd_raw $S/levir_btc || fail levir-build
  $S/buildenv/bin/python $U/levir_manifest.py $S/semicd_raw/levir256 | tee $S/logs/levir_manifest_sonic.txt || fail levir-manifest
  touch $S/levir.ok
fi
n=$(ls $S/semicd_raw/levir256/A | wc -l); echo "LEVIR-CD-256: $n patches"; [ "$n" = 10192 ] || fail levir-count
conda activate $S/env || fail activate
[ -d UniMatch/.git ] || git clone -q https://github.com/LiheYoung/UniMatch.git || fail clone
git -C UniMatch checkout -q 0324f3dd4a22128105a5eb135d2586c0bb3cc647 || fail checkout; git -C UniMatch log -1 --format='commit %H'
cd UniMatch/more-scenarios/remote-sensing || fail cd2
mkdir -p pretrained; ln -sfn $S/repo/pretrained/resnet50.pth pretrained/resnet50.pth; md5sum -b pretrained/resnet50.pth
sed "s#^data_root:.*#data_root: $S/semicd_raw/levir256#" configs/levir.yaml > configs/sonic_levir.yaml
sed "s#^data_root:.*#data_root: $S/whu_raw/whu256#" configs/whu.yaml > configs/sonic_whu.yaml
sed -E "s/^epochs: .*/epochs: 1/" configs/sonic_levir.yaml > configs/smoke_levir.yaml
grep -E "^(data_root|epochs|batch_size|lr|crop_size|conf_thresh):" configs/sonic_levir.yaml configs/sonic_whu.yaml
for d in levir whu; do diff <(sort splits/$d/5%/labeled.txt) <(sort $S/repo/splits/$d/5%/labeled.txt) > /dev/null && echo "$d 5% labelled list identical to SemiCD-VL's" || echo "WARNING: $d 5% labelled list differs from SemiCD-VL's"; done
cd $S
J1=$(sbatch --parsable -p dev -t 00:55:00 $U/job_um.sh smoke 2>/dev/null) || J1=$(sbatch --parsable -p csgpu --constraint="a100|v100" -t 02:00:00 $U/job_um.sh smoke) || fail submit-smoke
echo "smoke job $J1"; echo $J1 > $S/um_smoke_job.txt
J2=$(sbatch --parsable --dependency=afterok:$J1 --array=1-6 -p csgpu --constraint="a100|v100" $U/job_um.sh rep) || fail submit-array
echo "array job $J2"; echo $J2 > $S/um_array_job.txt
st "DONE smoke=$J1 array=$J2"; echo "==== $(date -u) UniMatch setup done"
