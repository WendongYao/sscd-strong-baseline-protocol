#!/usr/bin/env bash
# PLAN_CN.md 2026-12-11 13:40: download CLCD and GVLM (the Hugging Face copies BTC uses, ericyu/CLCD_Cropped_256 at revision
# be19071d, ericyu/GVLM_Cropped_256 at revision 0de0559e; 6 parquet files, 234.9 MB in all) into WSL ~/work/raw_newds and check
# each file's sha256 against the Hub's LFS ids. Run only after the user agreed to the download. No training.
set -u
B=/mnt/c/Users/Jupyter/Desktop/elsevier_multimodalSingleStep/route3_20261009/Exp_CD_20261120/newds
LOG=$B/logs; mkdir -p "$LOG"; exec > >(tee -a "$LOG/download.log") 2>&1
fail(){ echo "FAIL: $1"; echo "FAIL $1 $(date '+%F %T')" > "$LOG/download.status"; exit 1; }
echo "==== $(date) CLCD / GVLM download"; echo "RUNNING $(date '+%F %T')" > "$LOG/download.status"
source "$HOME/miniforge3/etc/profile.d/conda.sh" && conda activate btc_env || fail conda
D=$HOME/work/raw_newds; mkdir -p "$D/CLCD/data" "$D/GVLM/data"
# 12-11 13:35: WSL could not reach huggingface.co (Errno 101, network unreachable). The same 6 files, fetched from the same
# revisions in the cloud workspace and checked there against the Hub's sha256, were placed in newds\raw as <=20 MB parts;
# here they are joined into ~/work/raw_newds and the sha256 check below decides. The Hub download runs only for missing files.
for f in "$B"/raw/*.part00; do
  [ -e "$f" ] || continue
  n=$(basename "$f" .part00); ds=${n%%__*}; fn=${n#*__}
  [ -s "$D/$ds/data/$fn" ] || cat "$B/raw/$n".part* > "$D/$ds/data/$fn" || fail "join-$n"
done
python - <<'P' || fail hub-download
import os
from huggingface_hub import hf_hub_download
D = os.path.expanduser("~/work/raw_newds")
for repo, rev, sub, files in [
    ("ericyu/CLCD_Cropped_256", "be19071d5be3919f995dd903c7ff90ec6872c9d8", "CLCD",
     ["train-00000-of-00001-f4e6400d631fa619", "val-00000-of-00001-3ad7e27abb77f8c4", "test-00000-of-00001-16b08e795600127a"]),
    ("ericyu/GVLM_Cropped_256", "0de0559e25ceb7317b2ef8874550b0ccb198e7ad", "GVLM",
     ["train-00000-of-00001-31fe793aed235936", "val-00000-of-00001-e4fb961f3cac33cb", "test-00000-of-00001-d85816a249d623f1"])]:
    for f in files:
        if os.path.getsize(os.path.join(D, sub, "data", f + ".parquet")) if os.path.exists(os.path.join(D, sub, "data", f + ".parquet")) else 0:
            print("already there", sub, f, flush=True); continue
        p = hf_hub_download(repo_id=repo, repo_type="dataset", revision=rev, filename=f"data/{f}.parquet", local_dir=os.path.join(D, sub))
        print("got", p, os.path.getsize(p), flush=True)
P
cd "$D" && sha256sum -c - <<'S' || fail sha256
327fbcd19e0e54536316a9a815d336e103a8758ae62dd24b2544dce71cf5f114  CLCD/data/train-00000-of-00001-f4e6400d631fa619.parquet
402fcc1793f1d0f00ba047c109843c641aed7e99d4bf9d38a6f516a76e9a5f6f  CLCD/data/val-00000-of-00001-3ad7e27abb77f8c4.parquet
0f859bd7fea302ae03d28fd94894ee6c15ee0049131b207543dc6b9f8748cfda  CLCD/data/test-00000-of-00001-16b08e795600127a.parquet
90658182643eeaa9b597f0da692cade50de86460d0afc55249895e77d493ff58  GVLM/data/train-00000-of-00001-31fe793aed235936.parquet
f6927e45d7be34f34f47bda81106aa5e9ee1d7339e0e0b27cf8259886dd8af0f  GVLM/data/val-00000-of-00001-e4fb961f3cac33cb.parquet
48c2cb747c7e716903db3fa35af5374dfd7a081de77a36f124ae32802f6ce7a3  GVLM/data/test-00000-of-00001-d85816a249d623f1.parquet
S
du -sh CLCD GVLM
echo "DONE $(date '+%F %T')" > "$LOG/download.status"; echo "==== $(date) download done"
