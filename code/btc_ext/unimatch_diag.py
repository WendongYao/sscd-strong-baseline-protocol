"""WHU collapse analysis (PLAN_CN.md 2026-11-26 10:40): diagnosis variants of the FixMatch-style and UniMatch-style
training. Runs through semi_train.py (unchanged); training is identical to semi_train.py / unimatch_train.py except
for the switches below. Switches come from environment variables (semi_train's parser is not changed):

  DIAG_METHOD   = um | fm
  DIAG_UM_PARTS = full   : as unimatch_train.py, unlabelled loss = 0.5 fp + 0.25 s1 + 0.25 s2
                  nofp   : no feature-perturbation branch,      loss = 0.5 s1 + 0.5 s2
                  single : only the first strong view,          loss = 0.5 fp + 0.5 s1

Pseudo-label quality (measurement only): the unlabelled pairs' own change labels are loaded and go through the same
geometric transform as the weak view. They never enter any loss. Per epoch the log shows, over the confident (kept)
weak-view pixels: pl_prec = precision of pseudo-positive pixels, pl_rec = recall of true change pixels, keep_acc =
pixel accuracy; true_pos = true change fraction of the unlabelled batches.
"""
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import semi_train as S
import unimatch_train as U

METHOD = os.environ.get("DIAG_METHOD", "um")
PARTS = os.environ.get("DIAG_UM_PARTS", "full")
assert METHOD in ("um", "fm") and PARTS in ("full", "nofp", "single"), (METHOD, PARTS)


class UnlabeledPairsL(U.UnlabeledPairs2):
    """Weak view + two strong views (as UnlabeledPairs2) + the weak-view-transformed change label (measurement only)."""

    def __getitem__(self, i):
        f = self.files[i]
        a = np.array(Image.open(self.root / "A" / f).convert("RGB"))
        b = np.array(Image.open(self.root / "B" / f).convert("RGB"))
        y = np.array(Image.open(self.root / "label" / f))
        if y.ndim == 3:
            y = y[..., 0]
        y = (y > 127).astype(np.uint8)
        g = self.geo(image=a, imageB=b, mask=y)
        wa, wb = g["image"], g["imageB"]
        out = {"wA": self.fin(image=wa)["image"], "wB": self.fin(image=wb)["image"],
               "y": torch.from_numpy(np.ascontiguousarray(g["mask"]).astype(np.float32))[None]}
        for k in ("", "2"):
            out[f"s{k}A"] = self.fin(image=self.strong(image=wa)["image"])["image"]
            out[f"s{k}B"] = self.fin(image=self.strong(image=wb)["image"])["image"]
        return out


def _plstats(self, pl, keep, y):
    k = keep > 0
    y = y.to(pl.dtype)
    assert y.shape == pl.shape, (y.shape, pl.shape)
    tp = ((pl == 1) & (y == 1) & k).sum().float()
    fp = ((pl == 1) & (y == 0) & k).sum().float()
    fn = ((pl == 0) & (y == 1) & k).sum().float()
    acc = ((pl == y) & k).sum().float() / k.sum().clamp(min=1)
    self._add(pl_prec=tp / (tp + fp).clamp(min=1), pl_rec=tp / (tp + fn).clamp(min=1), keep_acc=acc, true_pos=y.mean())


class FMDiag(S.SemiFramework):
    """semi_train.SemiFramework.training_step, plus pseudo-label quality logging."""

    def training_step(self, batch, *args, **kwargs):
        opt = self.optimizers()
        opt.zero_grad()
        x = self.forward(batch)
        assert not isinstance(x, tuple)
        loss_s, _ = self.criterion(x, batch["label"])
        self.manual_backward(loss_s)
        self._add(loss_s=loss_s.detach())
        total = loss_s.detach()
        lam = self.semi["lambda_u"]
        if lam > 0:
            u = self._next_unl()
            with torch.no_grad():
                p_w = torch.sigmoid(self.forward({"imageA": u["wA"], "imageB": u["wB"]}).float())
                pl = (p_w > 0.5).float()
                conf = torch.maximum(p_w, 1 - p_w)
            _plstats(self, pl, (conf >= self.semi["tau"]).float(), u["y"])
            sA, sB = u["sA"], u["sB"]
            if self.semi["cutmix_p"] > 0:
                m = S.cutmix_mask(sA.shape[0], sA.shape[-2], sA.shape[-1], self.semi["cutmix_p"], sA.device)
                sA = torch.where(m, sA.roll(1, 0), sA)
                sB = torch.where(m, sB.roll(1, 0), sB)
                pl = torch.where(m, pl.roll(1, 0), pl)
                conf = torch.where(m, conf.roll(1, 0), conf)
            keep = (conf >= self.semi["tau"]).float()
            x_s = self.forward({"imageA": sA, "imageB": sB}).float()
            loss_u = (F.binary_cross_entropy_with_logits(x_s, pl, reduction="none") * keep).sum() / keep.numel()
            self.manual_backward(lam * loss_u)
            self._add(loss_u=loss_u.detach(), keep=keep.mean(), pl_pos=pl.mean())
            total = total + lam * loss_u.detach()
        opt.step()
        self.log("loss", total, prog_bar=True, logger=True)


class UMDiag(U.UniMatchFramework):
    """unimatch_train.UniMatchFramework.training_step with the DIAG_UM_PARTS switch and pseudo-label quality logging."""

    def on_train_start(self):
        if not getattr(self, "_diag_logged", False):
            S.log(f"DIAG: method um, parts {PARTS}; pseudo-label quality is logged (labels never enter a loss)")
            self._diag_logged = True
        super().on_train_start()

    def training_step(self, batch, *args, **kwargs):
        opt = self.optimizers()
        opt.zero_grad()
        x = self.forward(batch)
        assert not isinstance(x, tuple)
        loss_s, _ = self.criterion(x, batch["label"])
        self.manual_backward(loss_s)
        self._add(loss_s=loss_s.detach())
        total = loss_s.detach()
        lam = self.semi["lambda_u"]
        if lam > 0:
            u = self._next_unl()
            tau = self.semi["tau"]
            w_fp = {"full": 0.5, "nofp": 0.0, "single": 0.5}[PARTS]
            views = (("sA", "sB"),) if PARTS == "single" else (("sA", "sB"), ("s2A", "s2B"))
            w_s = {"full": 0.25, "nofp": 0.5, "single": 0.5}[PARTS]
            f = self._feats({"imageA": u["wA"], "imageB": u["wB"]})
            with torch.no_grad():
                p_w = torch.sigmoid(self._head(U._map(f, lambda t: t.detach())).float())
                pl = (p_w > 0.5).float()
                conf = torch.maximum(p_w, 1 - p_w)
            keep_w = (conf >= tau).float()
            _plstats(self, pl, keep_w, u["y"])
            l_fp = torch.zeros((), device=pl.device)
            if w_fp > 0:
                x_fp = self._head(U._map(f, lambda t: F.dropout2d(t, U.FP_P, training=True)))
                l_fp = self._masked_bce(x_fp, pl, keep_w)
                self.manual_backward(lam * w_fp * l_fp)
                del x_fp
            del f
            ls = []
            for kA, kB in views:
                sA, sB, pli, confi = u[kA], u[kB], pl, conf
                if self.semi["cutmix_p"] > 0:
                    m = S.cutmix_mask(sA.shape[0], sA.shape[-2], sA.shape[-1], self.semi["cutmix_p"], sA.device)
                    sA = torch.where(m, sA.roll(1, 0), sA)
                    sB = torch.where(m, sB.roll(1, 0), sB)
                    pli = torch.where(m, pl.roll(1, 0), pl)
                    confi = torch.where(m, conf.roll(1, 0), conf)
                keep = (confi >= tau).float()
                xs = self.forward({"imageA": sA, "imageB": sB})
                l = self._masked_bce(xs, pli, keep)
                self.manual_backward(lam * w_s * l)
                ls.append(l.detach())
                del xs
            self._add(loss_fp=l_fp.detach(), loss_s1=ls[0], keep=keep_w.mean(), pl_pos=pl.mean())
            total = total + lam * (w_fp * l_fp.detach() + w_s * sum(ls))
        opt.step()
        self.log("loss", total, prog_bar=True, logger=True)


S.SemiFramework = UMDiag if METHOD == "um" else FMDiag
S.UnlabeledPairs = UnlabeledPairsL

if __name__ == "__main__":
    S.main()
