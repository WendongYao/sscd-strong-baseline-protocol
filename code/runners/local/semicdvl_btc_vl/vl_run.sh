#!/usr/bin/env bash
# BTC (ResNet-50, signed difference) + FixMatch-style + SemiCD-VL VLM pseudo-labels, LEVIR-CD 5% and WHU-CD 5%, TEST split,
# seeds 42/43/44, last epoch, run once (PLAN_CN.md 2026-11-30 19:30). Compared with the existing FixMatch-style runs of the
# same seeds on this machine (r50/logs/semi_results.csv, whu/logs/main_results.csv). Smoke check first (3 epochs on the
# validation splits, not results). Waits until the CDD queue is DONE and no other training runs. Resumable.
set -u
B=/mnt/c/Users/Jupyter/Desktop/elsevier_multimodalSingleStep/route3_20261009/Exp_CD_20261120/semicdvl/btc_vl
LOG=$B/logs; mkdir -p "$LOG"; RES=$LOG/results.csv; SMK=$LOG/smoke_results.csv
exec 8>/tmp/btc_vl.lock; flock -n 8 || { echo "vl_run.sh is already running"; exit 0; }
exec > >(tee -a "$LOG/run.log") 2>&1
fail(){ echo "FAIL: $1"; echo "FAIL $1 $(date '+%F %T')" > "$LOG/run.status"; exit 1; }
echo "==== $(date) BTC+VL start"
while pgrep -f "_train.py --config|_diag[0-9]*.py --config|diffmatch_fixmatch.py|unimatch.py --config" > /dev/null || ! grep -q "^DONE" "$B/../../cdd/logs/main.status" 2>/dev/null || ! grep -q "^DONE" "$B/../../cdd/logs/full.status" 2>/dev/null; do   # 12-02: also wait for the local CDD upper bound
  echo "WAITING $(date '+%F %T') (another training is running or the CDD queue is not done)" > "$LOG/run.status"; sleep 300
done
echo "RUNNING $(date '+%F %T')" > "$LOG/run.status"
export PATH=/usr/lib/wsl/lib:$PATH
source "$HOME/miniforge3/etc/profile.d/conda.sh" && conda activate btc_env || fail env
W=$HOME/work; OUT=$W/semicd_btc; STATE=$W/semi2_state; VLD=$W/vl_labels; mkdir -p "$STATE" "$VLD"
cd "$W/BTC-change-detection" || fail cd
cp "$B/../../semi2/semi_train.py" ./semi_train.py || fail copy-semi; cp "$B/vl_train.py" ./vl_train.py || fail copy-vl
sha256sum semi_train.py vl_train.py
python - <<P || fail unzip
import zipfile, os
z = {"levir": "levir-cd_instance_mask-iou_0.0_direct_abs_ignore_0.8.zip", "whu": "whu-cd_instance_mask-iou_0.0_direct_abs_ignore_0.8.zip"}
for k, f in z.items():
    d = os.path.join("$VLD", k)
    if os.path.isdir(d) and len(os.listdir(d)) > 1000: continue
    zf = zipfile.ZipFile(os.path.join("$B/../pseudo_labels/gen_cd_label", f)); os.makedirs(d, exist_ok=True)
    for i in zf.infolist():
        if not i.is_dir(): open(os.path.join(d, os.path.basename(i.filename)), "wb").write(zf.read(i))
    print(k, len(os.listdir(d)))
P
mkcfg(){ # $1 dataset $2 epochs -> config path (ResNet-50, signed difference)
  local C=configs/exp/vl_r50_$1_$2.yaml
  sed -E "s#^(\s*dataset:\s*).*#\1\"$1\"\n  use_hf: False\n  data_path: \"$OUT\"#" configs/exp/BTC-T.yaml > "$C"
  sed -i -E "s/^(\s*epochs:\s*)[0-9]+/\1$2/; s/^(vis_path:\s*)True/\1False/; s/^config_tag:\s*BTC-T/config_tag: BTC-R50/; s#^(\s*model_name:\s*).*#\1microsoft/resnet-50#" "$C"
  grep -q "microsoft/resnet-50" "$C" && grep -q "config_tag: BTC-R50" "$C" || return 1; echo "$C"
}
run(){ # $1 csv $2 tag $3 dataset $4 epochs $5 seed $6 vl-folder $7 unl_root
  local CFG KS N
  if [ -f "$1" ] && grep -q "^$2," "$1"; then echo "skip $2 (done)"; return 0; fi
  CFG=$(mkcfg "$3" "$4") || fail "cfg-$2"; N=$(ls "$OUT/$3/train/A" | wc -l); KS=$(( 600 / (N / 32) )); [ "$KS" -ge 1 ] || KS=1
  echo "---- $(date '+%F %T') $2: $3, seed $5, $4 epochs, vl_train.py (FixMatch tau 0.99 + VLM aux), VL $6"
  echo "RUNNING $2 $(date '+%F %T')" > "$LOG/run.status"
  VL_ROOT="$VLD/$6" python vl_train.py --config "$CFG" --seed "$5" --tag "$2" --unl_root "$7" \
    --lambda_u 1.0 --tau 0.99 --cutmix_p 0.5 --state_dir "$STATE/$2" --state_every "$KS" --log_every 25 --results_csv "$1" || fail "$2"
  grep -q "^$2," "$1" || fail "$2-no-result-line"
}
if [ ! -f "$LOG/smoke.ok" ]; then
  run "$SMK" vlsmoke_levir levir_semi5_pilot 3 42 levir "$OUT/full/levir/train"
  run "$SMK" vlsmoke_whu whu_semi5_pilot 3 42 whu "$OUT/full/whu/train"
  echo "==== smoke done (not results)"; cat "$SMK"; touch "$LOG/smoke.ok"
fi
for SEED in 42 43 44; do run "$RES" r50vl_fm_r5_s$SEED levir_semi5 500 $SEED levir "$OUT/full/levir/train"; done
for SEED in 42 43 44; do run "$RES" whu_r50vl_fm_r5_s$SEED whu_semi5 600 $SEED whu "$OUT/full/whu/train"; done
echo "==== $(date) BTC+VL done"; cat "$RES"; echo "DONE $(date '+%F %T')" > "$LOG/run.status"
