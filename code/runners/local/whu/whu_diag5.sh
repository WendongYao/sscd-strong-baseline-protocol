#!/usr/bin/env bash
# WHU-CD 5%: collapse analysis, round 5 (PLAN_CN.md 2026-11-28 12:30): separate "signed vs absolute difference" from
# "supervised-baseline strength". VALIDATION split only (whu_semi5_pilot); 600 epochs x 9; tau 0.95; seed 42 unless noted.
# Code: unimatch_diag5.py (imports unimatch_diag3.py / unimatch_diag.py unchanged). Order:
#   smoke (2-3 epochs per new path, not results)
#   h1 R50 signed supervised (weights saved at 11 epochs) | h2 R50 |f1-f2| supervised | h3 Swin-T supervised (teacher)
#   probes P1/P2 on h2, h3, h1 (final + checkpoint matched to h2's validation IoU)
#   k1 / k2 fixed teacher (h3): R50 signed / R50 |f1-f2| student, UniMatch-style full
#   c1 / c2 R50 |f1-f2| UniMatch-style without feature perturbation, seeds 42 / 43 (last cell of the 2x2 table)
#   then the LEVIR upper bound (../r50np_full/levir_np_full.sh, PLAN 2026-11-28 12:30, test split).
# SMOKE_ONLY=1: only the smoke part (this one and the upper bound's), then stop.
# Resumable: finished runs and probes are skipped; an interrupted run continues from its last saved state.
set -u
STAGE=diag5
BASE=/mnt/c/Users/Jupyter/Desktop/elsevier_multimodalSingleStep/route3_20261009/Exp_CD_20261120/whu
LOG=$BASE/logs; mkdir -p "$LOG"; RES=$LOG/${STAGE}_results.csv; SMK=$LOG/${STAGE}_smoke_results.csv
exec > >(tee -a "$LOG/$STAGE.log") 2>&1
fail(){ echo "FAIL: $1"; echo "FAIL $1 $(date '+%F %T')" > "$LOG/$STAGE.status"; exit 1; }
if pgrep -f "_train.py --config|_diag.py --config|_diag3.py --config|_diag5.py --config" > /dev/null; then echo "a training process is already running; not starting a second one"; exit 0; fi
echo "==== $(date) WHU $STAGE start (SMOKE_ONLY=${SMOKE_ONLY:-0})"
echo "RUNNING $(date '+%F %T')" > "$LOG/$STAGE.status"
export PATH=/usr/lib/wsl/lib:$PATH
source "$HOME/miniforge3/etc/profile.d/conda.sh" || fail conda-profile
conda activate btc_env || fail activate
W=$HOME/work; OUT=$W/semicd_btc; STATE=$W/semi2_state; mkdir -p "$STATE"
cd "$W/BTC-change-detection" || fail cd
cp "$BASE/../semi2/semi_train.py" ./semi_train.py || fail copy-semi-train
cp "$BASE/../unimatch/unimatch_train.py" ./unimatch_train.py || fail copy-unimatch
cp "$BASE/unimatch_diag.py" ./unimatch_diag.py || fail copy-diag
cp "$BASE/unimatch_diag3.py" ./unimatch_diag3.py || fail copy-diag3
cp "$BASE/unimatch_diag5.py" ./unimatch_diag5.py || fail copy-diag5
sha256sum semi_train.py unimatch_train.py unimatch_diag.py unimatch_diag3.py unimatch_diag5.py
[ -f "$OUT/.whu_ok" ] || fail no-whu-data
N=$(ls "$OUT/whu_semi5/train/A" | wc -l); IPE=$(( (N + 31) / 32 )); EP=$(( (6000 + IPE - 1) / IPE )); KSTATE=$(( 600 / IPE ))
echo "WHU 5%: $N labelled pairs, $IPE iterations per epoch, $EP epochs ($(( EP * IPE )) iterations); unlabelled pool full/whu/train $(ls "$OUT/full/whu/train/A" | wc -l)"
EP=600   # same epoch count as the final WHU runs (9 iterations per epoch -> 5,400 iterations; PLAN 11-25 16:40)
CK=$W/diag5_ckpt; CKS=$W/diag5_ckpt_smoke; mkdir -p "$CK" "$CKS"
df -h "$W" | tail -1
mkcfg(){ # $1 backbone(r50|r50abs|t) $2 dataset $3 epochs -> prints config path
  local C=configs/exp/whu_$1_$2_$3.yaml
  sed -E "s#^(\s*dataset:\s*).*#\1\"$2\"\n  use_hf: False\n  data_path: \"$OUT\"#" configs/exp/BTC-T.yaml > "$C"
  sed -i -E "s/^(\s*epochs:\s*)[0-9]+/\1$3/; s/^(vis_path:\s*)True/\1False/" "$C"
  if [ "$1" = r50abs ]; then   # ResNet-50 + BTC's built-in |f1 - f2| difference module instead of f1 - f2
    sed -i -E "s/^config_tag:\s*BTC-T/config_tag: BTC-R50ABS/; s#^(\s*model_name:\s*).*#\1microsoft/resnet-50#; s#models\.modules\.simple_diff\.SubDiff\b#models.modules.simple_diff.SubAbsDiff#" "$C"
    grep -q "microsoft/resnet-50" "$C" && grep -q "config_tag: BTC-R50ABS" "$C" && grep -q "simple_diff.SubAbsDiff" "$C" && ! grep -q "simple_diff.SubDiff\b" "$C" || return 1
  elif [ "$1" = r50 ]; then
    sed -i -E "s/^config_tag:\s*BTC-T/config_tag: BTC-R50/; s#^(\s*model_name:\s*).*#\1microsoft/resnet-50#" "$C"
    grep -q "microsoft/resnet-50" "$C" && grep -q "config_tag: BTC-R50" "$C" || return 1
  else
    grep -q "config_tag: BTC-T" "$C" && grep -q "swin-tiny" "$C" || return 1
  fi
  echo "$C"
}
dr5(){ # $1 csv $2 tag $3 backbone $4 dataset $5 epochs $6 seed $7 parts(full|nofp) $8 lambda_u ; uses MEASF, MEAS, SAVE, SAVEDIR, TCFG, TCKPT
  local R=$1 TAG=$2 CFG
  if [ -f "$R" ] && grep -q "^$TAG," "$R"; then echo "skip $TAG (done)"; return 0; fi
  CFG=$(mkcfg "$3" "$4" "$5") || fail "cfg-$TAG"
  echo "---- $(date '+%F %T') $TAG: $3 $4, seed $6, $5 epochs, unimatch_diag5.py parts $7, lambda_u $8, tau 0.95, cutmix 0.5, save [${SAVE:-}], teacher [${TCKPT:-}]"
  echo "RUNNING $TAG $(date '+%F %T')" > "$LOG/$STAGE.status"
  DIAG_METHOD=um DIAG_UM_PARTS=$7 DIAG_MEAS_OUT="$MEASF" DIAG_MEAS_EPOCHS="${MEAS:-25,100,200,300,400,500,600}" \
  DIAG5_SAVE_EPOCHS="${SAVE:-}" DIAG5_SAVE_DIR="${SAVEDIR:-$CK}" DIAG5_TEACHER_CFG="${TCFG:-}" DIAG5_TEACHER_CKPT="${TCKPT:-}" \
  python unimatch_diag5.py --config "$CFG" --seed "$6" --tag "$TAG" --unl_root "$OUT/full/whu/train" \
    --lambda_u $8 --tau 0.95 --cutmix_p 0.5 --state_dir "$STATE/$TAG" --state_every "$KSTATE" --log_every 25 \
    --results_csv "$R" || return 1
  grep -q "^$TAG," "$R" || return 1
}
prb(){ # $1 probe tag $2 backbone $3 dataset $4 epochs(config only) $5 ckpts $6 targets $7 match-iou $8 expected ; uses POUT, K, PSEEDS
  local CFG
  if [ -f "$POUT" ] && grep -q "\"type\": \"probe_done\", \"probe\": \"$1\"" "$POUT"; then echo "skip probe $1 (done)"; return 0; fi
  CFG=$(mkcfg "$2" "$3" "$4") || fail "cfg-$1"
  echo "---- $(date '+%F %T') probe $1: $2, ckpts [$5], targets [$6], match [$7], expect [$8], K ${K:-50}, seeds ${PSEEDS:-0,1,2}"
  echo "RUNNING probe $1 $(date '+%F %T')" > "$LOG/$STAGE.status"
  DIAG5_MODE=probe DIAG5_CKPTS="$5" DIAG5_PROBE_TARGETS="$6" DIAG5_MATCH_IOU="$7" DIAG5_EXPECT="$8" DIAG5_PROBE_OUT="$POUT" \
  DIAG5_K="${K:-50}" DIAG5_SEEDS="${PSEEDS:-0,1,2}" DIAG_MEAS_OUT=/dev/null \
  python unimatch_diag5.py --config "$CFG" --seed 42 --tag "$1" || return 1
  grep -q "\"type\": \"probe_done\", \"probe\": \"$1\"" "$POUT" || return 1
}
iou(){ awk -F, -v t="$2" '$1==t{printf "%.4f", $12*100}' "$1"; }   # validation IoU x100 of a finished run

# ------------------------------------------------------------------ smoke (not results)
if [ ! -f "$LOG/diag5_smoke.ok" ]; then
  MEASF=$LOG/diag5_smoke_measure.jsonl; POUT=$LOG/diag5_smoke_probe.jsonl; SAVEDIR=$CKS
  MEAS=2,3 SAVE=2,3 dr5 "$SMK" whu_d5smoke_r50_sup r50 whu_semi5_pilot 3 42 full 0.0 || fail smoke-h1
  MEAS=3 SAVE=3 dr5 "$SMK" whu_d5smoke_t_sup t whu_semi5_pilot 3 42 full 0.0 || fail smoke-h3
  K=5 PSEEDS=0 prb whu_d5psmoke_r50 r50 whu_semi5_pilot 3 "e2=$CKS/whu_d5smoke_r50_sup_e2.pt,e3=$CKS/whu_d5smoke_r50_sup_e3.pt" "e3,match" 50 "e3=$(iou "$SMK" whu_d5smoke_r50_sup)" || fail smoke-probe
  K=2 PSEEDS=0 prb whu_d5psmoke_t t whu_semi5_pilot 3 "e3=$CKS/whu_d5smoke_t_sup_e3.pt" "e3" "" "e3=$(iou "$SMK" whu_d5smoke_t_sup)" || fail smoke-probe-t
  TC=$(mkcfg t whu_semi5_pilot 3) || fail smoke-tcfg
  MEAS=2 TCFG=$PWD/$TC TCKPT=$CKS/whu_d5smoke_t_sup_e3.pt dr5 "$SMK" whu_d5smoke_r50_tch r50 whu_semi5_pilot 2 42 full 1.0 || fail smoke-k1
  MEAS=2 TCFG=$PWD/$TC TCKPT=$CKS/whu_d5smoke_t_sup_e3.pt dr5 "$SMK" whu_d5smoke_r50abs_tch r50abs whu_semi5_pilot 2 42 full 1.0 || fail smoke-k2
  MEAS=2 dr5 "$SMK" whu_d5smoke_r50abs_nofp r50abs whu_semi5_pilot 2 42 nofp 1.0 || fail smoke-c1
  echo "==== smoke runs done (not results)"; cat "$SMK"; ls -la "$CKS"; du -sh "$CKS"
  grep -c '"type": "bins"' "$MEASF"; grep -c '"type": "trial"' "$POUT"
  SMOKE_ONLY=1 bash "$BASE/../r50np_full/levir_np_full.sh" || fail smoke-upper-bound
  touch "$LOG/diag5_smoke.ok"
fi
if [ "${SMOKE_ONLY:-0}" = 1 ]; then echo "==== $(date) SMOKE DONE"; echo "SMOKE_DONE $(date '+%F %T')" > "$LOG/$STAGE.status"; exit 0; fi

# ------------------------------------------------------------------ main (validation split)
MEASF=$LOG/diag5_measure.jsonl; POUT=$LOG/diag5_probe.jsonl; SAVEDIR=$CK
H1E="25,50,75,100,125,150,200,300,400,500,600"
SAVE=$H1E dr5 "$RES" whu_d5_r50_sup_s42 r50 whu_semi5_pilot $EP 42 full 0.0 || fail h1
SAVE=600 dr5 "$RES" whu_d5_r50abs_sup_s42 r50abs whu_semi5_pilot $EP 42 full 0.0 || fail h2
SAVE=600 dr5 "$RES" whu_d5_t_sup_s42 t whu_semi5_pilot $EP 42 full 0.0 || fail h3
I1=$(iou "$RES" whu_d5_r50_sup_s42); I2=$(iou "$RES" whu_d5_r50abs_sup_s42); I3=$(iou "$RES" whu_d5_t_sup_s42)
echo "validation IoU: h1 $I1, h2 $I2, h3 $I3"
prb whu_d5p_abs r50abs whu_semi5_pilot $EP "e600=$CK/whu_d5_r50abs_sup_s42_e600.pt" "e600" "" "e600=$I2" || fail probe-abs
prb whu_d5p_t t whu_semi5_pilot $EP "e600=$CK/whu_d5_t_sup_s42_e600.pt" "e600" "" "e600=$I3" || fail probe-t
L=""; for e in ${H1E//,/ }; do L="$L,e$e=$CK/whu_d5_r50_sup_s42_e$e.pt"; done
prb whu_d5p_r50 r50 whu_semi5_pilot $EP "${L#,}" "e600,match" "$I2" "e600=$I1" || fail probe-r50
TC=$(mkcfg t whu_semi5_pilot $EP) || fail tcfg
TCFG=$PWD/$TC TCKPT=$CK/whu_d5_t_sup_s42_e600.pt dr5 "$RES" whu_d5_r50_tch_s42 r50 whu_semi5_pilot $EP 42 full 1.0 || fail k1
TCFG=$PWD/$TC TCKPT=$CK/whu_d5_t_sup_s42_e600.pt dr5 "$RES" whu_d5_r50abs_tch_s42 r50abs whu_semi5_pilot $EP 42 full 1.0 || fail k2
dr5 "$RES" whu_d5_r50abs_nofp_s42 r50abs whu_semi5_pilot $EP 42 nofp 1.0 || fail c1
dr5 "$RES" whu_d5_r50abs_nofp_s43 r50abs whu_semi5_pilot $EP 43 nofp 1.0 || fail c2
echo "==== $(date) WHU $STAGE done"; cat "$RES"
echo "DONE $(date '+%F %T')" > "$LOG/$STAGE.status"
bash "$BASE/../r50np_full/levir_np_full.sh"
