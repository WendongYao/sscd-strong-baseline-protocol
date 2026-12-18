#!/usr/bin/env bash
# Separate conda environment "semicdvl" for the official SemiCD-VL code (its pinned stack: Python 3.7.13, torch 1.10.1+cu113,
# mmcv-full 1.4.4, mmsegmentation 0.24.0, from ~/work/SemiCD-VL/requirements.txt), plus the ImageNet ResNet-50 weights the
# code expects (pretrained/resnet50.pth, Google Drive file of the UniMatch release). User agreed (2026-11-29 16:57).
# Does not touch btc_env. Safe to run again (finished steps are skipped).
set -u
B=/mnt/c/Users/Jupyter/Desktop/elsevier_multimodalSingleStep/route3_20261009/Exp_CD_20261120/semicdvl
LOG=$B/logs; exec > >(tee -a "$LOG/env.log") 2>&1
echo "==== $(date) semicdvl env install"; echo "RUNNING $(date '+%F %T')" > "$LOG/env.status"
fail(){ echo "FAIL: $1"; echo "FAIL $1 $(date '+%F %T')" > "$LOG/env.status"; exit 1; }
export PATH=/usr/lib/wsl/lib:$PATH
source "$HOME/miniforge3/etc/profile.d/conda.sh" || fail conda-profile
R=$HOME/work/SemiCD-VL; [ -f "$R/requirements.txt" ] || fail no-repo
conda env list | grep -qE '^semicdvl\s' || conda create -y -n semicdvl python=3.7 || fail create   # conda-forge has no 3.7.13 (11-29 16:59); 3.7.x latest there
conda activate semicdvl || fail activate
python -V
cd "$R" || fail cd
if ! pip show torch mmcv-full mmsegmentation einops >/dev/null 2>&1; then   # packages present (an import test would fail on cv2 before the fix below)
  pip install --no-cache-dir --timeout 300 --retries 10 torch==1.10.1+cu113 torchvision==0.11.2+cu113 -f https://download.pytorch.org/whl/torch_stable.html || fail torch
  pip install --no-cache-dir --timeout 300 --retries 10 mmcv-full==1.4.4 -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.10.0/index.html || fail mmcv
  pip install --no-cache-dir --timeout 300 --retries 10 -r requirements.txt || fail requirements
fi
# opencv-python needs libGL.so.1, which WSL does not have (11-30 11:50 "ImportError: libGL.so.1"); use the headless build of
# the same version inside this env (no system packages are installed).
if python -c "import cv2" 2>&1 | grep -q libGL; then
  pip uninstall -y opencv-python || fail cv2-uninstall
  pip install --no-cache-dir --timeout 300 --retries 10 opencv-python-headless==4.6.0.66 || fail cv2-headless
fi
python -c "import cv2; print('cv2', cv2.__version__)" || fail cv2
pip install --no-cache-dir --timeout 300 --retries 10 gdown || fail gdown
mkdir -p pretrained
if [ ! -s pretrained/resnet50.pth ]; then
  gdown 1mqUrqFvTQ0k5QEotk4oiOFyP6B9dVZXS -O pretrained/resnet50.pth || fail "resnet50-download (if Google Drive refuses, download it in the browser from https://drive.google.com/file/d/1mqUrqFvTQ0k5QEotk4oiOFyP6B9dVZXS and put it in $B as resnet50.pth)"
fi
[ -s pretrained/resnet50.pth ] || { [ -s "$B/resnet50.pth" ] && cp "$B/resnet50.pth" pretrained/resnet50.pth; }
ls -la pretrained; md5sum pretrained/resnet50.pth
python - <<'P' || fail check
import torch, torchvision, mmcv, mmseg, numpy
print("torch", torch.__version__, "torchvision", torchvision.__version__, "mmcv", mmcv.__version__, "mmseg", mmseg.__version__, "numpy", numpy.__version__)
print("cuda", torch.cuda.is_available(), torch.version.cuda, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
x = torch.randn(256, 256, device="cuda"); print("matmul ok", float((x @ x).sum()) == float((x @ x).sum()))
from mmcv.ops import nms  # compiled ops present
sd = torch.load("pretrained/resnet50.pth", map_location="cpu"); print("resnet50.pth tensors", len(sd), list(sd)[:3])
import model.builder  # the repo's own model code imports (mmseg registry)
print("repo imports ok")
P
pip freeze > "$LOG/env_freeze.txt"
echo "DONE $(date '+%F %T')" > "$LOG/env.status"; echo "==== $(date) done"
