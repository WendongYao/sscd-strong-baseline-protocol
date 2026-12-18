"""Rebuild WHU-CD-256 (SemiCD naming) from the official WHU building change detection archive, in BTC's folder format.

Usage: whu_build.py <raw_dir> <out_dir>
1. From https://gpcv.whu.edu.cn/data/Building%20change%20detection%20dataset_add.zip (5.84 GB) only the six needed members
   are fetched with HTTP range requests (2012 and 2016 whole images, train and test areas; change label, train and test).
2. Train and test areas share the top edge and the test area starts 21,242 px right of the train area (from the .tfw
   files), so they are joined left-right into the full 32,507 x 15,354 image.
3. Non-overlapping 256-px patches, 126 columns x 59 rows = 7,434, named whucd_00001.png ... row-major from the top-left
   (the order SemiCD used cannot be checked; its split lists contain exactly 7,434 names whucd_00001 ... whucd_07434).
4. Split lists from the SemiCD-VL repository (splits/whu); symlinked BTC folders whu_semi{5,10,20,40}, whu_semi5_pilot
   (test folder = validation split) and full/whu.
"""
import os
import struct
import sys
import urllib.request
import zlib

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
URL = "https://gpcv.whu.edu.cn/data/Building%20change%20detection%20dataset_add.zip"
SIZE = 5838920506
P = "Building change detection dataset_add/1. The two-period image data/"
MEMBERS = {
    "2012_train.tif": P + "2012/whole_image/train/image/2012_train.tif",
    "2012_test.tif": P + "2012/whole_image/test/image/2012_test.tif",
    "2016_train.tif": P + "2016/whole_image/train/image/2016_train.tif",
    "2016_test.tif": P + "2016/whole_image/test/image/2016_test.tif",
    "label_train.tif": P + "change_label/train/change_label.tif",
    "label_test.tif": P + "change_label/test/change_label.tif",
}
OFFSET_X = 21242  # (1564408.5 - 1560160.1) / 0.2
W_FULL, H_FULL, PS, NCOL, NROW = 32507, 15354, 256, 126, 59


def rng(a, b, tries=8):
    import time
    for k in range(tries):
        try:
            req = urllib.request.Request(URL, headers={"Range": f"bytes={a}-{b}", "User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as r:
                assert r.status == 206, r.status
                data = r.read()
            assert len(data) == b - a + 1, (len(data), b - a + 1)
            return data
        except Exception as e:  # network hiccups: retry the same range
            print(f"  range {a}-{b} failed ({e}); retry {k + 1}/{tries}", flush=True)
            time.sleep(min(60, 5 * 2 ** k))
    raise RuntimeError(f"range {a}-{b} failed {tries} times")


def central_directory():
    t = rng(SIZE - 65600, SIZE - 1)
    i = t.rfind(b"PK\x06\x06")
    assert i >= 0, "no zip64 end record"
    cdsz, cdoff = struct.unpack_from("<QQ", t, i + 40)
    cd = rng(cdoff, cdoff + cdsz - 1)
    ent, i = {}, 0
    while i + 46 <= len(cd) and cd[i:i + 4] == b"PK\x01\x02":
        meth, = struct.unpack_from("<H", cd, i + 10)
        cs, us, nl, el, cl = struct.unpack_from("<IIHHH", cd, i + 20)
        lho, = struct.unpack_from("<I", cd, i + 42)
        name = cd[i + 46:i + 46 + nl].decode("utf-8", "replace")
        p, end = i + 46 + nl, i + 46 + nl + el
        while p < end:
            hid, sz = struct.unpack_from("<HH", cd, p)
            if hid == 1:
                q = p + 4
                if us == 0xFFFFFFFF:
                    us, = struct.unpack_from("<Q", cd, q); q += 8
                if cs == 0xFFFFFFFF:
                    cs, = struct.unpack_from("<Q", cd, q); q += 8
                if lho == 0xFFFFFFFF:
                    lho, = struct.unpack_from("<Q", cd, q); q += 8
            p += 4 + sz
        ent[name] = (meth, cs, us, lho)
        i += 46 + nl + el + cl
    return ent


def fetch_member(entry, out_path):
    meth, cs, us, lho = entry
    if os.path.exists(out_path) and os.path.getsize(out_path) == us:
        print("have", out_path, flush=True); return
    h = rng(lho, lho + 29)
    fnl, fel = struct.unpack_from("<HH", h, 26)
    start = lho + 30 + fnl + fel
    part = out_path + ".part"
    have = os.path.getsize(part) if os.path.exists(part) else 0
    chunk = 64 * 2**20
    with open(part, "ab") as f:
        while have < cs:
            b = rng(start + have, start + min(cs, have + chunk) - 1)
            f.write(b); have += len(b)
            print(f"  {os.path.basename(out_path)}: {have / 2**20:.0f} / {cs / 2**20:.0f} MB", flush=True)
    if meth == 0:
        os.replace(part, out_path)
    else:
        assert meth == 8, meth
        d = zlib.decompressobj(-15)
        with open(part, "rb") as fi, open(out_path + ".tmp", "wb") as fo:
            while True:
                b = fi.read(chunk)
                if not b:
                    break
                fo.write(d.decompress(b))
            fo.write(d.flush())
        os.replace(out_path + ".tmp", out_path)
        os.remove(part)
    assert os.path.getsize(out_path) == us, (out_path, os.path.getsize(out_path), us)
    print("fetched", out_path, us, flush=True)


def load(path, gray=False):
    im = Image.open(path)
    print(os.path.basename(path), im.mode, im.size, flush=True)
    a = np.array(im.convert("L") if gray else im.convert("RGB"))
    return a


def main():
    raw, out = sys.argv[1], sys.argv[2]
    os.makedirs(raw, exist_ok=True); os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, ".whu_ok")):
        print("WHU already built"); return
    ent = central_directory()
    for local, member in MEMBERS.items():
        fetch_member(ent[member], os.path.join(raw, local))

    p256 = os.path.join(raw, "whu256")
    for sub in ("A", "B", "label"):
        os.makedirs(os.path.join(p256, sub), exist_ok=True)
    flag = os.path.join(raw, "whu256.ok")
    if not os.path.exists(flag):
        full = {}
        for key, gray in (("2012", False), ("2016", False), ("label", True)):
            tr = load(os.path.join(raw, f"{key}_train.tif"), gray)
            te = load(os.path.join(raw, f"{key}_test.tif"), gray)
            assert tr.shape[0] == te.shape[0] == H_FULL, (key, tr.shape, te.shape)
            # the train area is one pixel wider than the offset (21,243 vs 21,242): its last column lies over the
            # test area's first column. Keep the test area's column so that the full width is 32,507.
            assert tr.shape[1] >= OFFSET_X and OFFSET_X + te.shape[1] == W_FULL, (key, tr.shape, te.shape)
            if tr.shape[1] > OFFSET_X:
                ov = tr[:, OFFSET_X:].astype(np.int16) - te[:, :tr.shape[1] - OFFSET_X].astype(np.int16)
                print(f"{key}: overlap {tr.shape[1] - OFFSET_X} column(s), mean |train - test| = {np.abs(ov).mean():.3f}, "
                      f"identical fraction = {(ov == 0).mean():.4f}", flush=True)
            full[key] = np.concatenate([tr[:, :OFFSET_X], te], axis=1)
            assert full[key].shape[:2] == (H_FULL, W_FULL)
            del tr, te
        lab = full["label"]
        print("label values:", np.unique(lab)[:10], flush=True)
        full["label"] = np.where(lab > 0, 255, 0).astype(np.uint8)
        k = 0
        for r in range(NROW):
            for c in range(NCOL):
                k += 1
                ys, xs = r * PS, c * PS
                name = f"whucd_{k:05d}.png"
                for sub, key in (("A", "2012"), ("B", "2016"), ("label", "label")):
                    Image.fromarray(full[key][ys:ys + PS, xs:xs + PS]).save(os.path.join(p256, sub, name))
        assert k == 7434
        open(flag, "w").close()
        print("cropped 7434 patches", flush=True)

    LD = os.path.join(raw, "lists", "whu"); os.makedirs(LD, exist_ok=True)
    for f in ("train.txt", "val.txt", "test.txt", "5%25/labeled.txt", "10%25/labeled.txt", "20%25/labeled.txt", "40%25/labeled.txt"):
        o = os.path.join(LD, f.replace("%25/labeled", "_labeled"))
        if not (os.path.exists(o) and os.path.getsize(o) > 0):
            urllib.request.urlretrieve("https://raw.githubusercontent.com/likyoo/SemiCD-VL/main/splits/whu/" + f, o)

    def names(fn):
        return [l.strip() for l in open(os.path.join(LD, fn)) if l.strip()]

    have = set(os.listdir(os.path.join(p256, "A")))

    def build(name, splits):
        for split, files in splits.items():
            miss = [f for f in files if f not in have]
            assert not miss, (name, split, len(miss), miss[:3])
            for sub in ("A", "B", "label"):
                d = os.path.join(out, name, split, sub); os.makedirs(d, exist_ok=True)
                for f in files:
                    dst = os.path.join(d, f)
                    if not os.path.lexists(dst):
                        os.symlink(os.path.join(p256, sub, f), dst)
        print("built", name, {k: len(v) for k, v in splits.items()}, flush=True)

    val, test, train_all = names("val.txt"), names("test.txt"), names("train.txt")
    assert len(set(val) | set(test) | set(train_all)) == 7434
    for r in (5, 10, 20, 40):
        sup = names(f"{r}_labeled.txt"); assert set(sup) <= set(train_all)
        build(f"whu_semi{r}", {"train": sup, "val": val, "test": test})
        if r == 5:
            build("whu_semi5_pilot", {"train": sup, "val": val, "test": val})
    build(os.path.join("full", "whu"), {"train": train_all, "val": val, "test": test})

    def change_frac(files):
        return float(np.mean([np.array(Image.open(os.path.join(p256, "label", f))).mean() / 255 for f in files]))
    print({k: round(change_frac(v), 4) for k, v in (("train", train_all), ("val", val), ("test", test))}, "<- changed-pixel fraction", flush=True)
    print("counts:", {k: len(names(f"{k}.txt")) for k in ("train", "val", "test")},
          {r: len(names(f"{r}_labeled.txt")) for r in (5, 10, 20, 40)}, flush=True)
    open(os.path.join(out, ".whu_ok"), "w").close()


if __name__ == "__main__":
    main()
