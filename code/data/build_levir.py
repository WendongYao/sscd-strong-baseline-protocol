"""Rebuild LEVIR-CD256 with the SemiCD patch naming and the SemiCD-VL label-ratio lists, in BTC's folder format.
Same procedure as semi_stage0.sh on the local machine (2026-11-20). Usage: build_data.py <raw_dir> <out_dir>"""
import glob, os, sys, urllib.request, zipfile
import numpy as np
from PIL import Image
from huggingface_hub import hf_hub_download

raw, out = sys.argv[1], sys.argv[2]
os.makedirs(raw, exist_ok=True); os.makedirs(out, exist_ok=True)
if os.path.exists(os.path.join(out, ".ok")):
    print("data already built"); sys.exit(0)
for name in ("train.zip", "val.zip", "test.zip"):
    d = os.path.join(raw, "levir_orig", name[:-4])
    if os.path.exists(d + ".ok"): continue
    p = hf_hub_download(repo_id="satellite-image-deep-learning/LEVIR-CD", filename=name, repo_type="dataset", local_dir=os.path.join(raw, "hf"))
    print("downloaded", name, round(os.path.getsize(p) / 1e6), "MB", flush=True)
    zipfile.ZipFile(p).extractall(d); open(d + ".ok", "w").close()
LD = os.path.join(raw, "lists", "levir"); os.makedirs(LD, exist_ok=True)
for f in ("train.txt", "val.txt", "test.txt", "5%25/labeled.txt", "10%25/labeled.txt", "20%25/labeled.txt", "40%25/labeled.txt"):
    o = os.path.join(LD, f.replace("%25/labeled", "_labeled"))
    if not (os.path.exists(o) and os.path.getsize(o) > 0):
        urllib.request.urlretrieve("https://raw.githubusercontent.com/likyoo/SemiCD-VL/main/splits/levir/" + f, o)
p256 = os.path.join(raw, "levir256")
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
counts = {s: len(os.listdir(os.path.join(p256, s))) for s in ("A", "B", "label")}
print("patches:", counts)
lab = np.array(Image.open(glob.glob(os.path.join(p256, "label", "*.png"))[0])); img = np.array(Image.open(glob.glob(os.path.join(p256, "A", "*.png"))[0]))
print("label dtype/shape/unique:", lab.dtype, lab.shape, np.unique(lab)[:5], "| image shape:", img.shape)
assert lab.ndim == 2 and set(np.unique(lab).tolist()) <= {0, 255}, "labels are not single-channel 0/255"
def names(fn): return [l.strip() for l in open(os.path.join(LD, fn)) if l.strip()]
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
    if r == 5: build("levir_semi5_pilot", {"train": sup, "val": val, "test": val})   # "test" folder = validation split
build(os.path.join("full", "levir"), {"train": train_all, "val": val, "test": test})
exp = {"patches": 10192, "train": 7120, "val": 1024, "test": 2048, "5": 356, "10": 712, "20": 1424, "40": 2848}
got = {"patches": counts["A"], "train": len(train_all), "val": len(val), "test": len(test), **{str(r): len(names(f"{r}_labeled.txt")) for r in (5, 10, 20, 40)}}
print("counts:", got); assert got == exp, ("counts differ from the local build", got, exp)
open(os.path.join(out, ".ok"), "w").close()
