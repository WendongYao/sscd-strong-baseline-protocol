#!/usr/bin/env bash
# Official SemiCD-VL code, run as released (PLAN_CN.md 2026-11-30 18:50): LEVIR-CD 5% (exp 47, run 0) and WHU-CD 5%
# (exp 48, run 0), 3 independent repeats each (the code sets no random seed). Data = our patch stores (verified to be
# patch-aligned with the released pseudo-labels, 11-29 16:58), linked as ./data/LEVIR-CD-256 and ./data/WHU-CD-256;
# released pseudo-labels unpacked into the repo. The code evaluates on the TEST list after every epoch; per epoch the
# changed-class IoU is parsed from its debug.log, and both the last-epoch and the best-epoch value are recorded.
# Smoke check first (1 epoch, LEVIR, not a result). Waits until the CDD queue and the BTC+VL queue are DONE and no other training runs.
set -u
B=/mnt/c/Users/Jupyter/Desktop/elsevier_multimodalSingleStep/route3_20261009/Exp_CD_20261120/semicdvl
LOG=$B/logs; RES=$LOG/repro_results.csv
exec 8>/tmp/semicdvl_repro.lock; flock -n 8 || { echo "repro.sh is already running"; exit 0; }
exec > >(tee -a "$LOG/repro.log") 2>&1
fail(){ echo "FAIL: $1"; echo "FAIL $1 $(date '+%F %T')" > "$LOG/repro.status"; exit 1; }
echo "==== $(date) SemiCD-VL repro start"
while pgrep -f "_train.py --config|_diag[0-9]*.py --config|diffmatch_fixmatch.py|unimatch.py --config" > /dev/null || ! grep -q "^DONE" "$B/../cdd/logs/main.status" 2>/dev/null || ! grep -q "^DONE" "$B/btc_vl/logs/run.status" 2>/dev/null || ! grep -q "^DONE" "$B/../extra/logs/extra.status" 2>/dev/null; do   # 12-03: also wait for the supplementary runs
  echo "WAITING $(date '+%F %T') (another training is running or the CDD queue is not done)" > "$LOG/repro.status"; sleep 300
done
echo "RUNNING $(date '+%F %T')" > "$LOG/repro.status"
export PATH=/usr/lib/wsl/lib:$PATH
export MPLBACKEND=Agg   # 12-05: the official code saves debug images with matplotlib; the default Tk backend aborted the run (SIGABRT, "main thread is not in main loop")
source "$HOME/miniforge3/etc/profile.d/conda.sh" && conda activate semicdvl || fail env
R=$HOME/work/SemiCD-VL; cd "$R" || fail cd
git log -1 --format='commit %H'
mkdir -p data
ln -sfn "$HOME/work/semicd_raw/levir256" data/LEVIR-CD-256; ln -sfn "$HOME/work/whu_raw/whu256" data/WHU-CD-256
for d in LEVIR-CD-256:10192 WHU-CD-256:7434; do n=$(ls "data/${d%%:*}/A" | wc -l); echo "${d%%:*}: $n patches"; [ "$n" = "${d##*:}" ] || fail "data-${d%%:*}"; done
python - <<P || fail unzip
import zipfile, os
B = "$B/pseudo_labels"
for sub in ("gen_cd_label", "gen_seg_label"):
    for z in sorted(os.listdir(os.path.join(B, sub))):
        dst = os.path.join(sub, z[:-4])
        if not os.path.isdir(dst):
            zipfile.ZipFile(os.path.join(B, sub, z)).extractall(sub); print("unpacked", dst)
P
CFG=$(python - <<'P'
from experiments import save_experiment_cfgs
out = []
for e in (47, 48):
    cfgs, files = save_experiment_cfgs(e)
    i = [c["split"] for c in cfgs].index("5%"); out.append(files[i])
print(" ".join(out))
P
) || fail cfg
read C47 C48 <<< "$CFG"; echo "configs: $C47 | $C48"; grep -E "^(epochs|batch_size|lr|conf_thresh|split|data_root|vl_label_root|vl_change_label_root):" "$C47"
one(){ # $1 tag $2 config
  if [ -f "$RES" ] && grep -q "^$1," "$RES"; then echo "skip $1 (done)"; return 0; fi
  echo "---- $(date '+%F %T') $1: $2"; echo "RUNNING $1 $(date '+%F %T')" > "$LOG/repro.status"
  local T0=$(date +%s) E D; E=$(grep -E "^epochs:" "$2" | awk '{print $2}')
  # 12-05: a run can abort at process exit (NCCL cleanup: "CUDA error: driver shutting down") after all epochs were trained
  # and evaluated. Such a run is kept when its log holds exactly E evaluations; a log left by such a run is also recovered
  # on restart instead of training again.
  full(){ [ -f "$LOG/$1.out" ] && [ "$(python "$B/parse_log.py" "$LOG/$1.out" | python -c 'import json,sys; print(json.load(sys.stdin)["n_evals"])')" = "$E" ]; }
  if full "$1"; then echo "recovering $1 from its complete log (no retraining)"
  else sleep 60; while pgrep -f "diffmatch_fixmatch.py|_train.py --config|unimatch.py --config" > /dev/null; do echo "$(date '+%F %T') waiting for the previous process to release the GPU"; sleep 30; done   # 12-06: whu5_rep1 hit CUDA OOM at its first iteration right after levir5_rep3 aborted at exit
    bash scripts/train.sh diffmatch_fixmatch "$2" 1 > "$LOG/$1.out" 2>&1 || { full "$1" && echo "$1: exit crash after all $E evaluations; run kept" || { tail -30 "$LOG/$1.out"; fail "$1"; }; }; fi
  D=$(grep -a -o "'save_path': '[^']*'" "$LOG/$1.out" | head -1 | sed -E "s/'save_path': '(.*)'/\1/"); [ -d "$D" ] || fail "$1-no-exp-dir"
  cp "$D/debug.log" "$LOG/$1.debug.log" || fail "$1-log"
  local J; J=$(python "$B/parse_log.py" "$D/debug.log")
  python - "$1" "$D" "$(( $(date +%s) - T0 ))" "$J" "$RES" <<'P'
import sys, json, os
tag, d, secs, j, res = sys.argv[1:6]; r = json.loads(j)
new = not os.path.exists(res)
with open(res, "a") as f:
    if new: f.write("tag,last_iou,best_iou,best_epoch,n_evals,seconds,exp_dir\n")
    f.write(f"{tag},{r['last']},{r['best']},{r['best_epoch']},{r['n_evals']},{secs},{d}\n")
print("RESULT", tag, "last", r["last"], "best", r["best"], "at epoch", r["best_epoch"], "of", r["n_evals"])
P
}
if [ ! -f "$LOG/repro_smoke.ok" ]; then
  S=configs/generated/smoke_levir5.yaml; sed -E "s/^epochs: .*/epochs: 1/" "$C47" > "$S"; grep "^epochs" "$S"
  SRES=$RES; RES=$LOG/repro_smoke.csv; one semicdvl_smoke_levir5 "$S"; RES=$SRES; touch "$LOG/repro_smoke.ok"
fi
for k in 1 2 3; do one semicdvl_levir5_rep$k "$C47"; done
for k in 1 2 3; do one semicdvl_whu5_rep$k "$C48"; done
echo "==== $(date) done"; cat "$RES"; echo "DONE $(date '+%F %T')" > "$LOG/repro.status"
