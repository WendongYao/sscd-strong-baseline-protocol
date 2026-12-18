#!/usr/bin/env bash
# CutMix-CD (PLAN_CN.md 2026-12-14 12:30). Arm 2 first (port onto BTC, LEVIR / WHU 5%, seeds 42/43/44), then arm 1
# (official code unchanged, LEVIR 5%, 3 repeats, test of best.pth and latest.pth). Smoke checks first (validation
# split, not results). Waits for any other training first. Resumable: finished runs are skipped; an interrupted port
# run continues from its saved state; an interrupted official repeat is started again from scratch (and logged).
set -u
B=/mnt/c/Users/Jupyter/Desktop/elsevier_multimodalSingleStep/route3_20261009/Exp_CD_20261120/cutmix
LOG=$B/logs; mkdir -p "$LOG"; RES=$LOG/port_results.csv; SMK=$LOG/smoke_results.csv; OFF=$LOG/official_results.csv
exec > >(tee -a "$LOG/main.log") 2>&1
fail(){ echo "FAIL: $1"; echo "FAIL $1 $(date '+%F %T')" > "$LOG/main.status"; exit 1; }
exec 8>/tmp/cutmix_run.lock; flock -n 8 || { echo "cutmix_run.sh is already running; not starting a second one"; exit 0; }
echo "==== $(date) CutMix-CD start"
while pgrep -f "_train.py --config|_diag.py --config|_diag3.py --config|_diag5.py --config|train_LEVIR.py" > /dev/null; do
  echo "WAITING $(date '+%F %T') (another training is running)" > "$LOG/main.status"; sleep 300
done
echo "RUNNING $(date '+%F %T')" > "$LOG/main.status"
export PATH=/usr/lib/wsl/lib:$PATH
source "$HOME/miniforge3/etc/profile.d/conda.sh" || fail conda-profile
conda activate btc_env || fail activate
W=$HOME/work; OUT=$W/semicd_btc; STATE=$W/cutmix_state; mkdir -p "$STATE"
OFFREPO=$W/CutMixCD; OFFWORK=$W/cutmix_official; mkdir -p "$OFFWORK"

# ---- official code + weights (delivered into cutmix\code by the user's consent; checked here)
if [ ! -f "$OFFREPO/.ok" ]; then
  [ -f "$B/code/CutMixCD_097cd102.tar.gz" ] || fail no-official-code
  ( cd "$B/code" && sha256sum -c SHA256SUMS ) || fail code-sha
  rm -rf "$OFFREPO"; mkdir -p "$OFFREPO"; tar -xzf "$B/code/CutMixCD_097cd102.tar.gz" -C "$OFFREPO" || fail untar
  mkdir -p "$OFFREPO/models/backbones/pretrained"
  cat "$B"/code/3x3resnet50-imagenet.pth.part* > "$OFFREPO/models/backbones/pretrained/3x3resnet50-imagenet.pth" || fail join-weights
  echo "7f68044ca92821f8a705be3e6d8d90058771f20fd0bcb698262d2dbbd681a048  $OFFREPO/models/backbones/pretrained/3x3resnet50-imagenet.pth" | sha256sum -c || fail weights-sha
  touch "$OFFREPO/.ok"
fi
if python -c "import torchnet" 2>/dev/null; then echo "torchnet: installed"; OFFPP=""; else echo "torchnet: missing -> stand-in shim (AverageValueMeter only)"; OFFPP="$B/shim"; fi

# ---- port setup (same configs as the production R50 runs)
cd "$W/BTC-change-detection" || fail cd
cp "$B/../semi2/semi_train.py" ./semi_train.py || fail copy-semi
cp "$B/cutmixcd_btc.py" ./cutmixcd_btc.py || fail copy-port
sha256sum semi_train.py cutmixcd_btc.py
sha256sum semi_train.py | grep -q '^c79a52623e9697fa' || fail semi-sha
mkcfg(){ # $1 dataset $2 epochs
  local C=configs/exp/cm_r50_$1_$2.yaml
  sed -E "s#^(\s*dataset:\s*).*#\1\"$1\"\n  use_hf: False\n  data_path: \"$OUT\"#" configs/exp/BTC-T.yaml > "$C"
  sed -i -E "s/^(\s*epochs:\s*)[0-9]+/\1$2/; s/^(vis_path:\s*)True/\1False/; s/^config_tag:\s*BTC-T/config_tag: BTC-R50/; s#^(\s*model_name:\s*).*#\1microsoft/resnet-50#" "$C"
  grep -q "microsoft/resnet-50" "$C" && grep -q "config_tag: BTC-R50" "$C" && grep -q "simple_diff.SubDiff" "$C" || return 1
  echo "$C"
}
port(){ # $1 csv $2 tag $3 dataset $4 epochs $5 seed $6 pool $7 warm
  local R=$1 TAG=$2 CFG N IPE KS
  if [ -f "$R" ] && grep -q "^$TAG," "$R"; then echo "skip $TAG (done)"; return 0; fi
  CFG=$(mkcfg "$3" "$4") || fail "cfg-$TAG"
  N=$(ls "$OUT/$3/train/A" | wc -l); IPE=$(( N / 32 )); KS=$(( 600 / IPE ))
  echo "---- $(date '+%F %T') $TAG: $3 ($N labelled, $IPE it/epoch), $4 epochs, warm $7, seed $5, unl $6"
  echo "RUNNING $TAG $(date '+%F %T')" > "$LOG/main.status"
  CUTMIX_WARM_EPOCHS=$7 python cutmixcd_btc.py --config "$CFG" --seed "$5" --tag "$TAG" --unl_root "$OUT/full/$6/train" \
    --lambda_u 1.0 --tau 0.97 --cutmix_p 0.0 --state_dir "$STATE/$TAG" --state_every "$KS" --log_every 25 \
    --results_csv "$R" || return 1
  grep -q "^$TAG," "$R" || return 1
}
official(){ # $1 rep ; $2 extra args ; $3 csv-tag
  local WD=$OFFWORK LG=$1
  ( cd "$OFFREPO" && PYTHONPATH="$OFFPP" TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 python train_LEVIR.py --ratio 0.05 --data_root "$OUT/full/levir" \
      --train_split_path "$OFFWORK/levir5_split.pkl" --work_dirs "$WD" --log "$LG" $2 ) > "$LOG/official_$LG.log" 2>&1
}
# ---- smoke (validation split, not results)
if [ ! -f "$LOG/smoke.ok" ]; then
  port "$SMK" cm_smoke_levir levir_semi5_pilot 3 42 levir 1 || fail smoke-port
  python "$B/make_split.py" "$OUT/full/levir/train" "$OUT/levir_semi5/train/A" "$OFFWORK/levir5_split.pkl" || fail split
  rm -rf "$OFFWORK/smoke"
  official smoke "--num_epochs 2 --epoch_start_unsup 1" || { tail -30 "$LOG/official_smoke.log"; fail smoke-official; }
  ls "$OFFWORK/smoke"; tail -5 "$OFFWORK/smoke/train.log"
  echo "==== smoke done (not results)"; touch "$LOG/smoke.ok"
fi
[ -f "$OFFWORK/levir5_split.pkl" ] || python "$B/make_split.py" "$OUT/full/levir/train" "$OUT/levir_semi5/train/A" "$OFFWORK/levir5_split.pkl" || fail split
# ---- arm 2: port (TEST split)
for SEED in 42 43 44; do port "$RES" cm_btc_r50_levir_r5_s$SEED levir_semi5 500 $SEED levir 50 || fail "port-levir-$SEED"; done
for SEED in 42 43 44; do port "$RES" cm_btc_r50_whu_r5_s$SEED whu_semi5 600 $SEED whu 50 || fail "port-whu-$SEED"; done
# ---- arm 1: official code, LEVIR 5%, 3 repeats (TEST split: best.pth and latest.pth)
[ -f "$OFF" ] || echo "rep,which,epoch,precision,recall,f1,iou,oa" > "$OFF"
for REP in 1 2 3; do
  if grep -q "^rep$REP,latest," "$OFF"; then echo "skip official rep$REP (done)"; continue; fi
  if [ -d "$OFFWORK/rep$REP" ]; then echo "official rep$REP was interrupted earlier: starting it again from scratch"; mv "$OFFWORK/rep$REP" "$OFFWORK/rep${REP}_interrupted_$(date +%m%d%H%M)"; fi
  echo "---- $(date '+%F %T') official rep$REP (train_LEVIR.py, code defaults, --ratio 0.05)"
  echo "RUNNING official rep$REP $(date '+%F %T')" > "$LOG/main.status"
  official rep$REP "" || { tail -30 "$LOG/official_rep$REP.log"; fail "official-rep$REP"; }
  for WH in best latest; do
    ( cd "$OFFREPO" && PYTHONPATH="$OFFPP" TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 python inference_LEVIR.py --data_root "$OUT/full/levir" --work_dirs "$OFFWORK" \
        --log "rep${REP}_test_$WH" --weight_path "$OFFWORK/rep$REP/$WH.pth" ) > "$LOG/official_rep${REP}_test_$WH.log" 2>&1 || fail "official-test-rep$REP-$WH"
    python - "$OFFWORK/rep$REP/$WH.pth" "$OFFWORK/rep${REP}_test_$WH/test.log" "rep$REP" "$WH" >> "$OFF" <<'PY' || fail "parse-rep$REP-$WH"
import ast, re, sys, torch
ep = torch.load(sys.argv[1], map_location="cpu", weights_only=False)["epoch"]
line = [l for l in open(sys.argv[2]) if l.startswith("Test:")][-1]
d = dict(re.findall(r"(\w+) - ([0-9.eE+-]+)", line)) or ast.literal_eval(line.split("\t", 1)[1])
print(",".join([sys.argv[3], sys.argv[4], str(ep)] + [str(d[k]) for k in ("precision", "recall", "f1", "iou", "oa")]))
PY
  done
done
echo "==== $(date) CutMix-CD done"; cat "$RES" "$OFF"
echo "DONE $(date '+%F %T')" > "$LOG/main.status"
