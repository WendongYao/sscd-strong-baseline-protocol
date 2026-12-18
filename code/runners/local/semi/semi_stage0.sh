#!/usr/bin/env bash
# Hypothesis B, stage 0: get SemiCD's LEVIR-CD256 with label-ratio splits, convert to the BTC directory format,
# anchor-check with the authors' BTC-B checkpoint, then pilot the training length on the 5% split using the VALIDATION set only.
set -u
BASE=/mnt/c/Users/Jupyter/Desktop/elsevier_multimodalSingleStep/route3_20261009/Exp_CD_20261120/semi
LOG=$BASE/logs; mkdir -p "$LOG"
exec > >(tee -a "$LOG/stage0.log") 2>&1
echo RUNNING > "$LOG/stage0.status"
fail(){ echo "FAIL: $1"; echo "FAIL $1" > "$LOG/stage0.status"; exit 1; }
step(){ echo; echo "==== $(date +%T) STEP $1"; echo "RUNNING $1" > "$LOG/stage0.status"; }
echo "==== $(date) stage 0 start"
export PATH=/usr/lib/wsl/lib:$PATH
source "$HOME/miniforge3/etc/profile.d/conda.sh" || fail conda-profile
conda activate btc_env || fail activate
W=$HOME/work; RAW=$W/semicd_raw; OUT=$W/semicd_btc; BTC=$W/BTC-change-detection
mkdir -p "$RAW" "$OUT"

step download
# SemiCD's Dropbox copies of LEVIR-CD256 / WHU-CD-256 are "temporarily disabled", so rebuild LEVIR-CD256 from the original
# LEVIR-CD (Hugging Face mirror) with the patch naming of SemiCD's own preparation script (dataset_preparation/levir_cd_256.m:
# 4x4 non-overlapping 256-px patches, row-major, suffix _1 ... _16), and take the label-ratio lists from the SemiCD-VL repository.
cd "$RAW"
python - "$RAW" <<'PY' || fail hf-download
import sys, os, zipfile
from huggingface_hub import hf_hub_download
raw = sys.argv[1]
for name in ("train.zip", "val.zip", "test.zip"):
    d = os.path.join(raw, "levir_orig", name[:-4])
    if os.path.exists(d + ".ok"): continue
    p = hf_hub_download(repo_id="satellite-image-deep-learning/LEVIR-CD", filename=name, repo_type="dataset", local_dir=os.path.join(raw, "hf"))
    print("downloaded", name, round(os.path.getsize(p) / 1e6), "MB", flush=True)
    zipfile.ZipFile(p).extractall(d); open(d + ".ok", "w").close()
PY
echo "-- original tree:"; find "$RAW/levir_orig" -maxdepth 3 -not -name '*.png' | head -30
mkdir -p "$RAW/lists/levir"
for f in train.txt val.txt test.txt "5%25/labeled.txt" "10%25/labeled.txt" "20%25/labeled.txt" "40%25/labeled.txt"; do
  o="$RAW/lists/levir/$(echo "$f" | sed 's#%25/labeled#_labeled#')"
  [ -s "$o" ] || { curl -fsSL -o "$o" "https://raw.githubusercontent.com/likyoo/SemiCD-VL/main/splits/levir/$f" || wget -q -O "$o" "https://raw.githubusercontent.com/likyoo/SemiCD-VL/main/splits/levir/$f"; } || fail "list-$f"
done
wc -l "$RAW"/lists/levir/*.txt

step convert
python - "$RAW" "$OUT" <<'PY' || fail convert
import os, sys, glob, numpy as np
from PIL import Image
raw, out = sys.argv[1], sys.argv[2]
p256 = os.path.join(raw, "levir256"); 
for sub in ("A", "B", "label"): os.makedirs(os.path.join(p256, sub), exist_ok=True)
done_flag = os.path.join(raw, "levir256.ok")
if not os.path.exists(done_flag):
    n = 0
    for split in ("train", "val", "test"):
        base = None
        for dp, dn, fn in os.walk(os.path.join(raw, "levir_orig", split)):
            if {"A", "B", "label"} <= set(dn): base = dp; break
        assert base, f"no A/B/label under {split}"
        files = sorted(os.listdir(os.path.join(base, "A")))
        print(split, "originals:", len(files), files[:2], flush=True)
        for f in files:
            stem = os.path.splitext(f)[0]
            for sub in ("A", "B", "label"):
                im = np.array(Image.open(os.path.join(base, sub, f)))
                assert im.shape[0] == 1024 and im.shape[1] == 1024, (f, im.shape)
                c = 1
                for j in range(4):
                    for k in range(4):
                        Image.fromarray(im[j*256:(j+1)*256, k*256:(k+1)*256]).save(os.path.join(p256, sub, f"{stem}_{c}.png"))
                        c += 1
            n += 1
    open(done_flag, "w").close(); print("cropped originals:", n)
print("patches:", {s: len(os.listdir(os.path.join(p256, s))) for s in ("A", "B", "label")})
lab = np.array(Image.open(glob.glob(os.path.join(p256, "label", "*.png"))[0])); img = np.array(Image.open(glob.glob(os.path.join(p256, "A", "*.png"))[0]))
print("label dtype/shape/unique:", lab.dtype, lab.shape, np.unique(lab)[:5], "| image shape:", img.shape)
assert lab.ndim == 2 and set(np.unique(lab).tolist()) <= {0, 255}, "labels are not single-channel 0/255"
def names(fn): return [l.strip() for l in open(os.path.join(raw, "lists", "levir", fn)) if l.strip()]
have = set(os.listdir(os.path.join(p256, "A")))
def build(name, splits):
    for split, files in splits.items():
        miss = [f for f in files if f not in have]
        assert not miss, f"{name}/{split}: {len(miss)} listed files missing, e.g. {miss[:3]}"
        for sub in ("A", "B", "label"):
            d = os.path.join(out, name, split, sub); os.makedirs(d, exist_ok=True)
            for f in files:
                dst = os.path.join(d, f)
                if not os.path.lexists(dst): os.symlink(os.path.join(p256, sub, f), dst)
    print("built", name, {k: len(v) for k, v in splits.items()})
val, test, train_all = names("val.txt"), names("test.txt"), names("train.txt")
for r in (5, 10, 20, 40):
    sup = names(f"{r}_labeled.txt"); assert set(sup) <= set(train_all)
    build(f"levir_semi{r}", {"train": sup, "val": val, "test": test})
    if r == 5: build("levir_semi5_pilot", {"train": sup, "val": val, "test": val})   # pilot: the end-of-run "test" is the validation set
build(os.path.join("full", "levir"), {"train": train_all, "val": val, "test": test})
PY

step anchor-eval
cd "$BTC"
mkcfg(){ # $1 src yaml, $2 dst yaml, $3 dataset name, $4 data_path, $5 epochs (or -), $6 val_freq (or -)
  sed -E "s#^(\s*dataset:\s*).*#\1\"$3\"\n  use_hf: False\n  data_path: \"$4\"#" "$1" > "$2"
  [ "$5" != "-" ] && sed -i -E "s/^(\s*epochs:\s*)[0-9]+/\1$5/" "$2"
  [ "$6" != "-" ] && sed -i -E "s/^(\s*val_freq:\s*)[0-9]+/\1$6/" "$2"
  grep -n -A3 "dataset:" "$2" | head -6; grep -n "epochs:\|val_freq:" "$2"
}
if [ -d "$OUT/full/levir" ]; then
  mkcfg configs/exp/BTC-B.yaml configs/exp/semi_anchor_B.yaml levir "$OUT/full" - -
  touch "$LOG/.anchor_start"
  python train.py --config configs/exp/semi_anchor_B.yaml --eval_only --ckpt_path blaz-r/BTC-B_levir --tag semianchor || fail anchor-eval
  echo "ANCHOR (authors' BTC-B on the SemiCD copy of the LEVIR test set; HF copy gave F1 0.9165, cIoU 0.8458):"
  find results -name res.csv -newer "$LOG/.anchor_start" -exec sh -c 'echo "{}"; cat "{}"' \;
else
  echo "no train.txt in the SemiCD lists; anchor skipped"
fi

step pilot-5pct-validation
N=$(ls "$OUT/levir_semi5_pilot/train/A" | wc -l); IPE=$(( (N + 31) / 32 )); echo "5% split: $N training pairs, $IPE iterations per epoch"
( while true; do nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader >> "$LOG/gpu_log.txt"; sleep 120; done ) &
MON=$!
for ITERS in 3000 6000; do
  EP=$(( (ITERS + IPE - 1) / IPE )); VF=$(( EP / 10 ))
  echo "---- pilot: $ITERS iterations = $EP epochs, validate every $VF epochs"
  mkcfg configs/exp/BTC-T.yaml configs/exp/semi_pilot_$ITERS.yaml levir_semi5_pilot "$OUT" $EP $VF
  touch "$LOG/.pilot_$ITERS"; T0=$(date +%s)
  python train.py --config configs/exp/semi_pilot_$ITERS.yaml --seed 42 --tag pilot$ITERS || { kill $MON; fail "pilot-$ITERS"; }
  echo "PILOT $ITERS seconds $(( $(date +%s) - T0 )) -- result on the VALIDATION set (test folder points to val):"
  find results -name res.csv -newer "$LOG/.pilot_$ITERS" -exec sh -c 'echo "{}"; cat "{}"' \; | tee -a "$LOG/pilot_results.txt"
done
kill $MON
echo "==== $(date) stage 0 done"
echo DONE > "$LOG/stage0.status"
