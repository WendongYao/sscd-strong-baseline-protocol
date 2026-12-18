"""WHU collapse analysis, round 3 (PLAN_CN.md 2026-11-27 04:40): why does Swin-T not drift where ResNet-50 does?
Training is exactly unimatch_diag.py (DIAG_METHOD / DIAG_UM_PARTS; lambda_u 0 gives supervised-only training).
Added: measurements only, at fixed epochs, on a fixed set of 256 unlabelled training pairs (deterministic, no
augmentation; their labels never enter any loss). The network is run without gradient in train mode (as when
pseudo-labels are made); all BatchNorm buffers and the torch random-number states are restored afterwards.

Per measurement (one JSON line in $DIAG_MEAS_OUT):
  calibration : ece (15 bins, change probability vs truth, all pixels); acc_pos_frac / acc_pos_prec = fraction and
                precision of pixels with p >= tau (pseudo-positives that would be accepted); acc_neg_frac / acc_neg_npv;
                p_true / p_back = mean p on true-change / no-change pixels
  feature drop: the same feature map through Dropout2d(p=0.5) (the UniMatch perturbation) and the head:
                d_back = mean(p_fp - p) on true no-change pixels; d_true = same on true change pixels;
                flip_np = share of pixels with p < 0.5 that get p_fp >= 0.5; flip_pn = share with p >= 0.5 that drop
                below 0.5; pos_fp = share of pixels with p_fp >= 0.5 (vs pos = share with p >= 0.5)
"""
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import unimatch_diag as D  # sets S.SemiFramework / S.UnlabeledPairs according to DIAG_METHOD
import semi_train as S
import unimatch_train as U

MEAS_EPOCHS = {int(e) for e in os.environ.get("DIAG_MEAS_EPOCHS", "25,100,200,300,400,500,600").split(",")}
MEAS_OUT = os.environ.get("DIAG_MEAS_OUT", "diag3_measure.jsonl")
N_MEAS, BS = 256, 32


def _ece(p, y, bins=15):
    edges = torch.linspace(0, 1, bins + 1, device=p.device)
    e = torch.zeros((), device=p.device)
    for i in range(bins):
        m = (p >= edges[i]) & (p < edges[i + 1]) if i < bins - 1 else (p >= edges[i]) & (p <= edges[i + 1])
        if m.any():
            e += m.float().mean() * (p[m].mean() - y[m].mean()).abs()
    return float(e)


Base = S.SemiFramework


class Measured(Base):
    def _meas_set(self):
        if getattr(self, "_mset", None) is None:
            c = self.config
            root = Path(c.data.data_path) / "full" / "whu" / "train"
            lab = {p.name for p in (Path(c.data.data_path) / c.data.dataset / "train" / "A").glob("*.png")}
            ds = D.UnlabeledPairsL(root, lab, c)  # only for its file list and its normalisation (no augmentation used)
            files = list(ds.files)
            random.Random(0).shuffle(files)
            files = files[:N_MEAS]
            A, B, Y = [], [], []
            for f in files:
                a = np.array(Image.open(root / "A" / f).convert("RGB"))
                b = np.array(Image.open(root / "B" / f).convert("RGB"))
                y = np.array(Image.open(root / "label" / f))
                y = y[..., 0] if y.ndim == 3 else y
                A.append(ds.fin(image=a)["image"]); B.append(ds.fin(image=b)["image"])
                Y.append(torch.from_numpy((y > 127).astype(np.float32))[None])
            self._mset = (torch.stack(A), torch.stack(B), torch.stack(Y), files[:3])
            S.log(f"DIAG3: measurement set {len(files)} unlabelled pairs from {root}, first {files[:3]}")
        return self._mset

    def _measure(self):
        A, B, Y, _ = self._meas_set()
        bufs = {k: v.detach().clone() for k, v in self.state_dict().items() if "running_" in k or "num_batches_tracked" in k}
        was_training = self.training
        rng_cpu = torch.get_rng_state()
        rng_cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        self.train()
        ps, pfs, ys = [], [], []
        g = torch.Generator(device="cpu").manual_seed(1234)
        with torch.no_grad():
            for i in range(0, A.shape[0], BS):
                a, b, y = A[i:i + BS].to(self.device), B[i:i + BS].to(self.device), Y[i:i + BS].to(self.device)
                f = self._feats({"imageA": a, "imageB": b})
                p = torch.sigmoid(self._head(f).float())
                torch.manual_seed(int(torch.randint(0, 2**31 - 1, (1,), generator=g)))
                pf = torch.sigmoid(self._head(U._map(f, lambda t: F.dropout2d(t, U.FP_P, training=True))).float())
                ps.append(p.flatten()); pfs.append(pf.flatten()); ys.append(y.flatten())
        self.load_state_dict({**self.state_dict(), **bufs})
        self.train(was_training)
        torch.set_rng_state(rng_cpu)
        if rng_cuda is not None:
            torch.cuda.set_rng_state_all(rng_cuda)
        p, pf, y = torch.cat(ps), torch.cat(pfs), torch.cat(ys)
        tau = float(self.semi["tau"])
        tp, bg = y > 0.5, y < 0.5
        acc_pos, acc_neg = p >= tau, p <= 1 - tau
        neg, pos = p < 0.5, p >= 0.5
        r = {
            "tag": self.config.tag, "epoch": self.epochs_done, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "true_frac": float(tp.float().mean()), "ece": _ece(p, y),
            "acc_pos_frac": float(acc_pos.float().mean()),
            "acc_pos_prec": float((acc_pos & tp).sum() / acc_pos.sum().clamp(min=1)),
            "acc_neg_frac": float(acc_neg.float().mean()),
            "acc_neg_npv": float((acc_neg & bg).sum() / acc_neg.sum().clamp(min=1)),
            "p_true": float(p[tp].mean()) if tp.any() else None, "p_back": float(p[bg].mean()),
            "pos": float(pos.float().mean()), "pos_fp": float((pf >= 0.5).float().mean()),
            "d_back": float((pf - p)[bg].mean()), "d_true": float((pf - p)[tp].mean()) if tp.any() else None,
            "flip_np": float(((pf >= 0.5) & neg).sum() / neg.sum().clamp(min=1)),
            "flip_pn": float(((pf < 0.5) & pos).sum() / pos.sum().clamp(min=1)),
        }
        with open(MEAS_OUT, "a") as fo:
            fo.write(json.dumps(r) + "\n")
        S.log("DIAG3 " + " ".join(f"{k}={v:.4f}" for k, v in r.items() if isinstance(v, float)))

    def on_train_epoch_end(self):
        super().on_train_epoch_end()
        if self.epochs_done in MEAS_EPOCHS:
            self._measure()


S.SemiFramework = Measured

if __name__ == "__main__":
    S.main()
