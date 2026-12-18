"""CutMix-CD (Shu et al., IEEE TGRS 2025, doi 10.1109/TGRS.2024.3520630; official code github.com/SQD1/CutMixCD,
commit 097cd102) ported onto BTC (PLAN_CN.md 2026-12-14 12:30).

Runs through semi_train.py (unchanged, imported), like unimatch_train.py, and only replaces the training step, the
unlabelled dataset and the network used at test time. What is ported from the official train_LEVIR.py:
  * phase 1: supervised only for the first WARM epochs over the labelled set (official --epoch_start_unsup 50);
    phase 2: at its start teacher := student (the official code loads the best-on-validation supervised model; this
    project never selects on validation, so the student at the end of phase 1 is used), then the teacher follows
    the student by EMA (alpha 0.99, over every float32 tensor of the state dict incl. BN statistics, as
    utils/optim_weight_ema.py), updated after every optimiser step;
  * two independent unlabelled batches u0, u1 per step; the teacher sees the weak view (BTC's geometric transforms),
    the student the strong view = weak view + ColorJitter(0.4, 0.4, 0.4, 0.1) drawn independently for each date
    (official aug_strong_colour); the teacher runs in train mode, as in the official code;
  * change-aware box mask (official generate_salience_mask): the teacher's change probability for u1 is resized to
    64 x 64 (bilinear, no antialias, as torchvision 0.8), blurred (GaussianBlur kernel 5, sigma in [0.1, 2.0]); at its
    arg-max a 64 x 64 box (image coordinates) is set to 0, the rest is 1; student input = u0 * m + u1 * (1 - m) for
    each date, teacher target = p0 * m + p1 * (1 - m);
  * consistency ('var'): sum over the two classes of (p_student - p_teacher)^2, averaged over pixels, times the share
    of pixels whose teacher confidence max(p, 1 - p) >= 0.97 (official conf_per_pixel False), times lambda_u (= the
    official cons_weight 1.0);
  * feature constraint loss: the official Alg_loss (unchanged maths) on the student's fused decoder features of the
    mixed pair (output of BTC UperNet's fpn_bottleneck; the official code uses its encoder's PSP output, which BTC
    does not have);
  * the binary sigmoid output is turned into two-class probabilities [1 - p, p] wherever the official code uses a
    softmax; supervised loss, optimiser, schedule and batch sizes are BTC's, as in the other ports;
  * test: the EMA teacher after the last epoch (the official code evaluates the teacher).
"""
import copy
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import albumentations as A
from torchvision.transforms import GaussianBlur, Resize

import semi_train as S

EMA_ALPHA = 0.99
CONF = 0.97
MASK = (64, 64)
WARM = int(os.environ.get("CUTMIX_WARM_EPOCHS", "50"))
NAMES = ("in_proc", "enc", "pre_diff", "diff", "dec", "out_proc")


class UnlabeledPairsCM(S.UnlabeledPairs):
    """Weak view = BTC's geometric transforms; strong view = weak view + official colour jitter (per date)."""

    def __init__(self, root, exclude_names, config):
        super().__init__(root, exclude_names, config)
        self.strong = A.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1, p=1.0)


def alg_loss(weak_prob_ul, strong_feat_ul, threshold):
    """Official Alg_loss (train_LEVIR.py), unchanged."""
    feat_size = strong_feat_ul.size()[-2:]
    weak_prob_ul = F.interpolate(weak_prob_ul, size=feat_size, mode="nearest")
    mask_unit = weak_prob_ul.ge(threshold).float()
    weight = (mask_unit.sum(dim=-1).sum(dim=-1) + 1e-5).unsqueeze(dim=-1)
    mask_unit = mask_unit.unsqueeze(dim=2)
    feat_ul = strong_feat_ul.unsqueeze(dim=1)
    class_centers = (mask_unit * feat_ul).sum(-1).sum(-1) / weight
    class_centers = F.normalize(class_centers, dim=-1)
    loss_contras = -(class_centers[:, 0, :] - class_centers[:, 1, :]) ** 2
    loss_contras = loss_contras.mean()
    dist_pos = torch.bmm(class_centers.permute(1, 0, 2), class_centers.permute(1, 0, 2).permute(0, 2, 1))
    mask_pos = 1 - (dist_pos == 0).float()
    loss_pos = ((0.5 - dist_pos / 2) * mask_pos).mean()
    loss_pos += loss_contras
    return loss_pos


class CutMixCDFramework(S.SemiFramework):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert hasattr(self.dec, "fpn_bottleneck"), "expects BTC's UperNet head"
        used = [n for n in NAMES if n in ("enc", "dec") or getattr(self, n, None)]
        self.tea = nn.ModuleDict({n: copy.deepcopy(getattr(self, n)) for n in used})
        for p in self.tea.parameters():
            p.requires_grad_(False)
        self.register_buffer("cm_switched", torch.zeros(()))
        self._feat = None
        self.dec.fpn_bottleneck.register_forward_hook(lambda m, i, o: setattr(self, "_feat", o))

    def _tea_fwd(self, a, b):
        x = torch.cat([a, b], dim=0)
        for n in NAMES:
            if n in self.tea:
                x = self.tea[n](x)
        return x

    @torch.no_grad()
    def _copy_to_teacher(self):
        for n in self.tea:
            self.tea[n].load_state_dict(getattr(self, n).state_dict())

    @torch.no_grad()
    def _ema(self):
        for n in self.tea:
            src = getattr(self, n).state_dict()
            for k, t in self.tea[n].state_dict().items():
                if t.dtype == torch.float32:
                    t.mul_(EMA_ALPHA).add_(src[k].detach().float() * (1.0 - EMA_ALPHA))

    @staticmethod
    def _salience_mask(p):
        B, _, H, W = p.shape
        small = Resize(list(MASK), antialias=False)(p[:, 0])
        small = GaussianBlur((5, 5), (0.1, 2.0))(small)
        m = torch.ones(B, 1, H, W, device=p.device)
        for i in range(B):
            idx = int(torch.argmax(small[i]))
            r = (idx // MASK[1]) / MASK[0] * H
            c = (idx % MASK[1]) / MASK[1] * W
            t, l = int(r - MASK[0] / 2), int(c - MASK[1] / 2)
            b, rr = int(r + MASK[0] / 2), int(c + MASK[1] / 2)
            t, l, b, rr = max(t, 0), max(l, 0), min(b, H), min(rr, W)
            m[i, :, t:b, l:rr] = 0
        return m

    def on_train_start(self):
        if not getattr(self, "_cm_logged", False):
            S.log(f"CutMix-CD mode: supervised only for {WARM} epochs, then EMA teacher (alpha {EMA_ALPHA}), change-aware "
                  f"64x64 box mix of two unlabelled batches, 'var' consistency x confident share (>= {CONF}) x lambda_u, "
                  f"Alg_loss on fpn_bottleneck features; test with the teacher")
            self._cm_logged = True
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
        phase2 = lam > 0 and self.epochs_done >= WARM
        if phase2:
            if float(self.cm_switched) == 0.0:
                self._copy_to_teacher()
                self.cm_switched.fill_(1.0)
                S.log(f"phase 2 starts after epoch {self.epochs_done}: teacher := student")
            self.tea.train()
            u0, u1 = self._next_unl(), self._next_unl()
            with torch.no_grad():
                p0 = torch.sigmoid(self._tea_fwd(u0["wA"], u0["wB"]).float())
                p1 = torch.sigmoid(self._tea_fwd(u1["wA"], u1["wB"]).float())
                m = self._salience_mask(p1)
                pt = p0 * m + p1 * (1 - m)
                rate = (torch.maximum(pt, 1 - pt) >= CONF).float().mean()
            sA = u0["sA"] * m + u1["sA"] * (1 - m)
            sB = u0["sB"] * m + u1["sB"] * (1 - m)
            self._feat = None
            ps = torch.sigmoid(self.forward({"imageA": sA, "imageB": sB}).float())
            feat = self._feat
            assert feat is not None and ps.shape == pt.shape, (None if feat is None else feat.shape, ps.shape, pt.shape)
            cons = (2.0 * (ps - pt) ** 2).mean() * rate
            l_feat = alg_loss(torch.cat([1 - pt, pt], dim=1), feat.float(), CONF)
            loss_u = lam * cons + l_feat
            self.manual_backward(loss_u)
            self._add(loss_cons=cons.detach(), loss_feat=l_feat.detach(), conf_rate=rate, pl_pos=(pt > 0.5).float().mean())
            total = total + loss_u.detach()

        opt.step()
        if phase2:
            self._ema()
        self.log("loss", total, prog_bar=True, logger=True)

    def predict_step(self, batch, *args, **kwargs):
        if float(self.cm_switched) > 0.0:
            return torch.sigmoid(self._tea_fwd(batch["imageA"], batch["imageB"]))
        return super().predict_step(batch, *args, **kwargs)


# semi_train.main looks these names up in its own module at call time
S.SemiFramework = CutMixCDFramework
S.UnlabeledPairs = UnlabeledPairsCM

if __name__ == "__main__":
    S.main()
