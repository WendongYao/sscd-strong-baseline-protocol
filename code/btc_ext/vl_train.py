"""BTC + FixMatch-style + SemiCD-VL's VLM change pseudo-labels ("plan A", PLAN_CN.md 2026-11-30 19:30).

Runs through semi_train.py (FixMatch-style, unchanged, imported) and adds only SemiCD-VL's core idea:
  * an auxiliary 1x1 head (vl_head) on the decoder's fused features (output of UperNet's fpn_bottleneck, i.e. the input of
    the main classifier; SemiCD-VL puts its conv_seg_for_vl at the same place of its own head), upsampled to the output size;
  * it is trained on the released offline VLM change pseudo-labels (0 = no change, 1 = change, 255 = ignore) of the
    unlabelled pairs, on the weak view and on the strong (CutMix) view, with a binary cross-entropy averaged over all
    pixels (SemiCD-VL's 'mean_all'), ignore pixels excluded;
  * weight: w(t) / 3 per term, w(t) = 0.1 * (1 - t), t = training progress 0 -> 1 (SemiCD-VL: lambda 0.1 -> 0 linearly,
    each VLM term lambda / 6 against (L_x + L_s) / 2, i.e. lambda / 3 relative to one main term).
  * the weak view is forwarded WITH gradient (needed for the weak-view VLM term); its pseudo-label is detached as before.
Not ported (documented deviations): VLM term on labelled pairs; SemiCD-VL's single-temporal segmentation heads and its
contrastive distance loss. The main head, losses, schedule, data and test are exactly semi_train.py's.
Environment: VL_ROOT = folder with the unpacked pseudo-labels (<name>.png per patch).
"""
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

import semi_train as S

VL_ROOT = os.environ["VL_ROOT"]
VL_W0 = 0.1


class UnlabeledPairsVL(S.UnlabeledPairs):
    def __getitem__(self, i):
        f = self.files[i]
        a = np.array(Image.open(self.root / "A" / f).convert("RGB"))
        b = np.array(Image.open(self.root / "B" / f).convert("RGB"))
        v = np.array(Image.open(os.path.join(VL_ROOT, f)))
        v = v[..., 0] if v.ndim == 3 else v
        g = self.geo(image=a, imageB=b, mask=v)
        wa, wb = g["image"], g["imageB"]
        sa = self.strong(image=wa)["image"]; sb = self.strong(image=wb)["image"]
        return {"wA": self.fin(image=wa)["image"], "wB": self.fin(image=wb)["image"],
                "sA": self.fin(image=sa)["image"], "sB": self.fin(image=sb)["image"],
                "vl": torch.from_numpy(np.ascontiguousarray(g["mask"]).astype(np.int64))[None]}


class VLFramework(S.SemiFramework):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert hasattr(self.dec, "fpn_bottleneck") and hasattr(self.dec, "classifier"), "expects BTC's UperNet head"
        ch = self.dec.classifier.in_channels
        self.dec.vl_head = nn.Conv2d(ch, self.dec.classifier.out_channels, kernel_size=1)  # inside dec: same param group
        self._vl_feat = None
        self.dec.fpn_bottleneck.register_forward_hook(lambda m, i, o: setattr(self, "_vl_feat", o))
        S.log(f"VL: auxiliary head {ch} -> {self.dec.classifier.out_channels} on fpn_bottleneck; VL_ROOT {VL_ROOT}")

    def _vl_logits(self):
        x = self.dec.vl_head(self._vl_feat)
        return F.interpolate(x, size=self.dec.out_size, mode="bilinear", align_corners=False)

    @staticmethod
    def _vl_loss(logits, vl):
        valid = (vl != 255).float(); tgt = (vl == 1).float()
        return (F.binary_cross_entropy_with_logits(logits.float(), tgt, reduction="none") * valid).sum() / valid.numel()

    def training_step(self, batch, batch_idx=0, *args, **kwargs):
        opt = self.optimizers(); opt.zero_grad()
        x = self.forward(batch)
        assert not isinstance(x, tuple)
        loss_s, _ = self.criterion(x, batch["label"])
        self.manual_backward(loss_s)
        self._add(loss_s=loss_s.detach()); total = loss_s.detach()
        lam = self.semi["lambda_u"]
        if lam > 0:
            u = self._next_unl(); vl = u["vl"]
            nb = max(1, int(self.trainer.num_training_batches)); T = int(self.config.train.epochs)
            prog = min(1.0, (self.epochs_done + batch_idx / nb) / T); wvl = VL_W0 * (1 - prog) / 3.0
            x_w = self.forward({"imageA": u["wA"], "imageB": u["wB"]})          # with gradient (VLM term on the weak view)
            l_vl_w = self._vl_loss(self._vl_logits(), vl)
            p_w = torch.sigmoid(x_w.detach().float()); pl = (p_w > 0.5).float(); conf = torch.maximum(p_w, 1 - p_w)
            self.manual_backward(wvl * l_vl_w)
            sA, sB, vls = u["sA"], u["sB"], vl
            if self.semi["cutmix_p"] > 0:
                m = S.cutmix_mask(sA.shape[0], sA.shape[-2], sA.shape[-1], self.semi["cutmix_p"], sA.device)
                sA = torch.where(m, sA.roll(1, 0), sA); sB = torch.where(m, sB.roll(1, 0), sB)
                pl = torch.where(m, pl.roll(1, 0), pl); conf = torch.where(m, conf.roll(1, 0), conf); vls = torch.where(m, vl.roll(1, 0), vl)
            keep = (conf >= self.semi["tau"]).float()
            x_s = self.forward({"imageA": sA, "imageB": sB}).float()
            l_vl_s = self._vl_loss(self._vl_logits(), vls)
            loss_u = (F.binary_cross_entropy_with_logits(x_s, pl, reduction="none") * keep).sum() / keep.numel()
            self.manual_backward(lam * loss_u + wvl * l_vl_s)
            self._add(loss_u=loss_u.detach(), keep=keep.mean(), pl_pos=pl.mean(), vl_w=l_vl_w.detach(), vl_s=l_vl_s.detach(), vl_weight=torch.tensor(wvl))
            total = total + lam * loss_u.detach() + wvl * (l_vl_w.detach() + l_vl_s.detach())
        opt.step()
        self.log("loss", total, prog_bar=True, logger=True)


S.SemiFramework = VLFramework
S.UnlabeledPairs = UnlabeledPairsVL

if __name__ == "__main__":
    S.main()
