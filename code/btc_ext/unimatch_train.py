"""Hypothesis B, step 2d: UniMatch-style semi-supervised training on top of BTC.

Runs through semi_train.py (unchanged, imported) and only replaces the training step and the unlabelled dataset:

  * dual strong views: two independent strong augmentations of each unlabelled pair (colour jitter / grayscale / blur,
    drawn independently for the two dates), each with its own CutMix box (partner = next sample in the batch);
  * feature perturbation: the difference features of the weak view (output of BTC's difference module, i.e. the
    decoder input) go through channel dropout (Dropout2d, p = 0.5) and are decoded again;
  * pseudo-label = weak-view prediction (train mode, no gradient), confidence max(p, 1 - p) >= tau;
  * loss = supervised dice (as in BTC) + lambda_u * (0.5 * L_fp + 0.25 * L_s1 + 0.25 * L_s2), each L a confidence-masked
    binary cross-entropy averaged over all pixels. UniMatch additionally divides the whole loss by 2; with AdamW this
    overall scale has almost no effect and is left out so that the supervised term is weighted exactly as in the
    supervised and FixMatch runs.
  * The supervised path (lambda_u = 0), pause / resume, testing and the results file are those of semi_train.py.
"""
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import semi_train as S

FP_P = 0.5  # UniMatch default


def _map(x, fn):
    if isinstance(x, dict):
        return {k: _map(v, fn) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_map(v, fn) for v in x)
    if torch.is_tensor(x):
        return fn(x)
    return x


class UnlabeledPairs2(S.UnlabeledPairs):
    """Weak view + two independent strong views of each pair."""

    def __getitem__(self, i):
        f = self.files[i]
        a = np.array(Image.open(self.root / "A" / f).convert("RGB"))
        b = np.array(Image.open(self.root / "B" / f).convert("RGB"))
        g = self.geo(image=a, imageB=b)
        wa, wb = g["image"], g["imageB"]
        out = {"wA": self.fin(image=wa)["image"], "wB": self.fin(image=wb)["image"]}
        for k in ("", "2"):
            out[f"s{k}A"] = self.fin(image=self.strong(image=wa)["image"])["image"]
            out[f"s{k}B"] = self.fin(image=self.strong(image=wb)["image"])["image"]
        return out


class UniMatchFramework(S.SemiFramework):
    def _feats(self, batch):
        x = torch.cat([batch["imageA"], batch["imageB"]], dim=0)
        if self.in_proc:
            x = self.in_proc(x)
        x = self.enc(x)
        if self.pre_diff:
            x = self.pre_diff(x)
        if self.diff:
            x = self.diff(x)
        return x

    def _head(self, x):
        x = self.dec(x)
        if self.out_proc:
            x = self.out_proc(x)
        assert not isinstance(x, tuple), "auxiliary head is not supported"
        return x

    def on_train_start(self):
        if not getattr(self, "_um_logged", False):
            S.log(f"UniMatch mode: weak + 2 strong views + feature perturbation (Dropout2d p={FP_P}); "
                  f"unlabelled loss = lambda_u * (0.5 fp + 0.25 s1 + 0.25 s2), tau={self.semi['tau']}")
            self._um_logged = True
        super().on_train_start()

    def _masked_bce(self, logits, pl, keep):
        return (F.binary_cross_entropy_with_logits(logits.float(), pl, reduction="none") * keep).sum() / keep.numel()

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
            # weak view: features with gradient (for the perturbed branch), pseudo-label without gradient
            f = self._feats({"imageA": u["wA"], "imageB": u["wB"]})
            with torch.no_grad():
                p_w = torch.sigmoid(self._head(_map(f, lambda t: t.detach())).float())
                pl = (p_w > 0.5).float()
                conf = torch.maximum(p_w, 1 - p_w)
            keep_w = (conf >= tau).float()
            x_fp = self._head(_map(f, lambda t: F.dropout2d(t, FP_P, training=True)))
            l_fp = self._masked_bce(x_fp, pl, keep_w)
            self.manual_backward(lam * 0.5 * l_fp)
            del f, x_fp

            ls = []
            for kA, kB in (("sA", "sB"), ("s2A", "s2B")):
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
                self.manual_backward(lam * 0.25 * l)
                ls.append(l.detach())
                del xs

            self._add(loss_fp=l_fp.detach(), loss_s1=ls[0], loss_s2=ls[1], keep=keep_w.mean(), pl_pos=pl.mean())
            total = total + lam * (0.5 * l_fp.detach() + 0.25 * ls[0] + 0.25 * ls[1])

        opt.step()
        self.log("loss", total, prog_bar=True, logger=True)


# semi_train.main looks these names up in its own module at call time
S.SemiFramework = UniMatchFramework
S.UnlabeledPairs = UnlabeledPairs2

if __name__ == "__main__":
    S.main()
