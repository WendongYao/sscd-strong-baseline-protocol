#!/usr/bin/env bash
# Official UniMatch remote-sensing change-detection code (github.com/LiheYoung/UniMatch, commit 0324f3dd, more-scenarios/
# remote-sensing), run as released (DeepLabV3+ ResNet-50, configs levir.yaml / whu.yaml, 80 epochs, batch 8, 1 GPU):
# LEVIR-CD 5% and WHU-CD 5%, 3 independent repeats each (no seed in the code) (PLAN_CN.md 2026-11-30 19:30). Only
# data_root is set (our patch stores). The code evaluates on the TEST list after every epoch; the per-epoch changed IoU
# is parsed from the log, last and best epoch recorded. Smoke check first (1 epoch, not a result). Same conda env as
# SemiCD-VL. Waits until the SemiCD-VL reproduction is DONE. An interrupted run resumes from its latest.pth (code default).
set -u
B=/mnt/c/Users/Jupyter/Desktop/elsevier_multimodalSingleStep/route3_20261009/Exp_CD_20261120/semicdvl
LOG=$B/logs; RES=$LOG/unimatch_official_results.csv
exec 8>/tmp/unimatch_official.lock; flock -n 8 || { echo "unimatch_official.sh is already running"; exit 0; }
exec > >(tee -a "$LOG/unimatch_official.log") 2>&1
fail(){ echo "FAIL: $1"; echo "FAIL $1 $(date '+%F %T')" > "$LOG/unimatch_official.status"; exit 1; }
echo "==== $(date) official UniMatch start"
while pgrep -f "_train.py --config|_diag[0-9]*.py --config|diffmatch_fixmatch.py|unimatch.py --config" > /dev/null || ! grep -q "^DONE" "$LOG/repro.status" 2>/dev/null; do
  echo "WAITING $(date '+%F %T') (another training is running or the SemiCD-VL reproduction is not done)" > "$LOG/unimatch_official.status"; sleep 300
done
echo "RUNNING $(date '+%F %T')" > "$LOG/unimatch_official.status"
export PATH=/usr/lib/wsl/lib:$PATH
export MPLBACKEND=Agg   # 12-05: the official code saves debug images with matplotlib; the default Tk backend aborted the run (SIGABRT, "main thread is not in main loop")
source "$HOME/miniforge3/etc/profile.d/conda.sh" && conda activate semicdvl || fail env
cd "$HOME/work" || fail cd
[ -d UniMatch/.git ] || git clone -q https://github.com/LiheYoung/UniMatch.git || fail clone
git -C UniMatch checkout -q 0324f3dd4a22128105a5eb135d2586c0bb3cc647 || fail checkout; git -C UniMatch log -1 --format='commit %H'
cd UniMatch/more-scenarios/remote-sensing || fail cd2
mkdir -p pretrained; ln -sfn "$HOME/work/SemiCD-VL/pretrained/resnet50.pth" pretrained/resnet50.pth; ls -laL pretrained/resnet50.pth || fail weights
sed "s#^data_root:.*#data_root: $HOME/work/semicd_raw/levir256#" configs/levir.yaml > configs/local_levir.yaml
sed "s#^data_root:.*#data_root: $HOME/work/whu_raw/whu256#" configs/whu.yaml > configs/local_whu.yaml
for d in levir whu; do diff <(sort splits/$d/5%/labeled.txt) <(sort "$HOME/work/SemiCD-VL/splits/$d/5%/labeled.txt") > /dev/null && echo "$d 5% labelled list identical to SemiCD-VL's" || echo "WARNING: $d 5% labelled list differs from SemiCD-VL's"; done
one(){ # $1 tag $2 dataset $3 config $4 save_path
  if [ -f "$RES" ] && grep -q "^$1," "$RES"; then echo "skip $1 (done)"; return 0; fi
  echo "---- $(date '+%F %T') $1: $3 -> $4"; echo "RUNNING $1 $(date '+%F %T')" > "$LOG/unimatch_official.status"
  mkdir -p "$4"; local PORT=$(( 20000 + RANDOM % 20000 )); local T0=$(date +%s)
  python -m torch.distributed.launch --nproc_per_node=1 --master_addr=localhost --master_port=$PORT unimatch.py \
    --config="$3" --labeled-id-path splits/$2/5%/labeled.txt --unlabeled-id-path splits/$2/5%/unlabeled.txt \
    --save-path "$4" --port $PORT >> "$4/run.log" 2>&1 || { [ "$(grep -c '\*\*\*\*\* Evaluation \*\*\*\*\* >>>> Changed IoU:' "$4/run.log")" = "$(grep -E '^epochs:' "$3" | awk '{print $2}')" ] && echo "$1: exit crash after all evaluations; run kept (12-05 rule)" || { cp "$4/run.log" "$LOG/$1.fail.log"; grep -a -v "^  File\|^    " "$4/run.log" | tail -40; fail "$1"; }; }
  cp "$4/run.log" "$LOG/$1.log"
  python - "$1" "$4/run.log" "$(( $(date +%s) - T0 ))" "$RES" <<'P'
import re, sys, os
tag, f, secs, res = sys.argv[1:5]
iou = [float(m.group(1)) for m in re.finditer(r"\*\*\*\*\* Evaluation \*\*\*\*\* >>>> Changed IoU: ([0-9.]+)", open(f, errors="ignore").read())]
new = not os.path.exists(res)
with open(res, "a") as fo:
    if new: fo.write("tag,last_iou,best_iou,best_epoch,n_evals,seconds\n")
    fo.write(f"{tag},{iou[-1]},{max(iou)},{iou.index(max(iou))},{len(iou)},{secs}\n")
print("RESULT", tag, "last", iou[-1], "best", max(iou), "at epoch", iou.index(max(iou)), "of", len(iou))
P
}
if [ ! -f "$LOG/unimatch_official_smoke.ok" ]; then
  sed -E "s/^epochs: .*/epochs: 1/" configs/local_levir.yaml > configs/smoke_levir.yaml
  SR=$RES; RES=$LOG/unimatch_official_smoke.csv; one um_official_smoke levir configs/smoke_levir.yaml exp/smoke; RES=$SR
  touch "$LOG/unimatch_official_smoke.ok"
fi
for d in levir whu; do for k in 1 2 3; do one um_official_${d}5_rep$k $d configs/local_$d.yaml exp/$d/rep$k; done; done
echo "==== $(date) done"; cat "$RES"; echo "DONE $(date '+%F %T')" > "$LOG/unimatch_official.status"
