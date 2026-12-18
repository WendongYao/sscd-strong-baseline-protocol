"""WHU collapse analysis, round 5 (PLAN_CN.md 2026-11-28 12:30): separate "signed vs absolute difference" from
"supervised-baseline strength". VALIDATION split only. Training code is unimatch_diag3.py (unchanged, imported:
unimatch_diag.py training + round-3 measurements); this file only adds, via environment variables:

  DIAG5_SAVE_EPOCHS / DIAG5_SAVE_DIR : save the model weights (state_dict) after these epochs (for the probes below).
  DIAG5_TEACHER_CFG / DIAG5_TEACHER_CKPT : "fixed teacher". Pseudo-labels and confidences come from a frozen model
      (eval mode, no gradient, its own normalisation) instead of the student's weak view. Everything else is the
      UniMatch-style "full" step of unimatch_diag.py (0.5 fp + 0.25 s1 + 0.25 s2, tau, CutMix, same weights).
      The student's own weak-view prediction is still made (train mode, no gradient, as in normal training) and
      only logged (self_pos, self_pback).
  extra measurement (every DIAG_MEAS_EPOCHS, same 256 fixed pairs as round 3): background pixels split into five
      equal-count bins by the per-pixel L2 norm of the highest-resolution difference feature; per bin the mean
      change probability, the share >= 0.5, and the same after Dropout2d(0.5). One JSON line {"type": "bins"}.

  DIAG5_MODE=probe : no training. For checkpoints DIAG5_CKPTS ("name=path,..."): validation IoU of each (BTC's own
      test routine on the validation split), then for targets DIAG5_PROBE_TARGETS ("name" or "match" = checkpoint
      whose validation IoU is closest to DIAG5_MATCH_IOU):
        P1 susceptibility: pseudo-labels of 256 other fixed unlabelled pairs made once by the checkpoint (train mode,
           no gradient, tau 0.95); then DIAG5_K AdamW steps (lr 1e-4, weight decay 0, batch 32) on the
           feature-perturbation loss alone (as in training: masked BCE of the Dropout2d(0.5) branch, sum / numel),
           16-bit mixed precision with loss scaling as in training, restricted to term both | pos | neg, decoded separately (as our implementation) or jointly with the
           clean features (official UniMatch); per probe seed. Change of p_back / p_true / fp_rate / recall / IoU
           on the 256 measurement pairs (train mode with BatchNorm buffers restored, and eval mode).
        P2 direction: eval-mode metrics with the two dates swapped; train-mode effect of Dropout2d(0.5) vs a random
           sign flip of half of the difference channels.
      Labels of unlabelled pairs are used only for measurement.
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

import unimatch_diag3 as D3  # imports unimatch_diag (training variants) and sets S.SemiFramework = D3.Measured
import unimatch_diag as D
import semi_train as S
import unimatch_train as U

SAVE_EPOCHS = {int(e) for e in os.environ.get("DIAG5_SAVE_EPOCHS", "").split(",") if e.strip()}
SAVE_DIR = os.environ.get("DIAG5_SAVE_DIR", "")
TEACHER_CFG = os.environ.get("DIAG5_TEACHER_CFG", "")
TEACHER_CKPT = os.environ.get("DIAG5_TEACHER_CKPT", "")
MODE = os.environ.get("DIAG5_MODE", "train")
assert MODE in ("train", "probe"), MODE
assert bool(TEACHER_CFG) == bool(TEACHER_CKPT), "teacher needs both config and weights"
if TEACHER_CFG:
    assert D.METHOD == "um" and D.PARTS == "full", "the fixed teacher is only defined for the UniMatch-style full step"
BS = 32
TAU = 0.95


def _level0(f):
    """Highest-resolution 4-D tensor of the difference-module output."""
    if torch.is_tensor(f):
        return f
    vals = list(f.values()) if isinstance(f, dict) else list(f)
    vals = [v for v in vals if torch.is_tensor(v) and v.dim() == 4]
    return max(vals, key=lambda t: t.shape[-1] * t.shape[-2])


def _bufs(m):
    return {k: v.detach().clone() for k, v in m.state_dict().items() if "running_" in k or "num_batches_tracked" in k}


def _restore(m, bufs):
    m.load_state_dict({**m.state_dict(), **bufs})


class UnlabeledPairsT(D.UnlabeledPairsL):
    """As unimatch_diag.UnlabeledPairsL; with a teacher, also the weak view in the teacher's normalisation."""

    def __init__(self, root, exclude_names, config):
        super().__init__(root, exclude_names, config)
        self.tfin = None
        if TEACHER_CFG:
            tc = S.get_parser().parse_args(["--config", TEACHER_CFG])
            btc = S.build_transforms(tc, pretrain=False, test=False, has_mask=False).transforms.transforms
            assert isinstance(btc[-2], S.A.Normalize) and isinstance(btc[-1], S.ToTensorV2), [type(t).__name__ for t in btc]
            self.tfin = S.A.Compose([btc[-2], btc[-1]])
            S.log(f"DIAG5: teacher normalisation {btc[-2]} | student {self.fin.transforms[0]}")

    def __getitem__(self, i):
        if self.tfin is None:
            return super().__getitem__(i)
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
               "tA": self.tfin(image=wa)["image"], "tB": self.tfin(image=wb)["image"],
               "y": torch.from_numpy(np.ascontiguousarray(g["mask"]).astype(np.float32))[None]}
        for k in ("", "2"):
            out[f"s{k}A"] = self.fin(image=self.strong(image=wa)["image"])["image"]
            out[f"s{k}B"] = self.fin(image=self.strong(image=wb)["image"])["image"]
        return out


class Diag5(D3.Measured):
    # ---- weights for the probes
    def on_train_epoch_end(self):
        super().on_train_epoch_end()
        if SAVE_DIR and self.epochs_done in SAVE_EPOCHS:
            d = Path(SAVE_DIR)
            d.mkdir(parents=True, exist_ok=True)
            p = d / f"{self.config.tag}_e{self.epochs_done}.pt"
            tmp = d / f"{self.config.tag}_e{self.epochs_done}.tmp"
            torch.save({k: v.detach().cpu() for k, v in self.state_dict().items()}, tmp)
            os.replace(tmp, p)
            S.log(f"DIAG5: weights saved after epoch {self.epochs_done}: {p}")

    # ---- fixed teacher
    def _get_teacher(self):
        T = self.__dict__.get("_teacher_m")
        if T is None:
            tc = S.get_parser().parse_args(["--config", TEACHER_CFG])
            T = S.FinetuneFramework(S.MetricCollection({"cIoU": S.BinaryJaccardIndex()}),
                                    config_namespace=tc, config=tc.as_dict(), logger=None)
            T.load_state_dict(torch.load(TEACHER_CKPT, map_location="cpu"), strict=True)
            for p in T.parameters():
                p.requires_grad_(False)
            T = T.to(self.device).eval()
            self.__dict__["_teacher_m"] = T  # not registered as a sub-module: not trained, not saved
            S.log(f"DIAG5: fixed teacher {TEACHER_CFG} + {TEACHER_CKPT} ({sum(p.numel() for p in T.parameters())} parameters)")
        T.eval()
        return T

    def training_step(self, batch, *args, **kwargs):
        if not TEACHER_CKPT:
            return super().training_step(batch, *args, **kwargs)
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
            f = self._feats({"imageA": u["wA"], "imageB": u["wB"]})
            with torch.no_grad():
                p_self = torch.sigmoid(self._head(U._map(f, lambda t: t.detach())).float())
                xt = self._get_teacher().forward({"imageA": u["tA"], "imageB": u["tB"]})
                assert not isinstance(xt, tuple)
                p_w = torch.sigmoid(xt.float())
                pl = (p_w > 0.5).float()
                conf = torch.maximum(p_w, 1 - p_w)
            keep_w = (conf >= tau).float()
            D._plstats(self, pl, keep_w, u["y"])
            bg = (u["y"] < 0.5).to(p_self.dtype)
            self._add(self_pos=(p_self >= 0.5).float().mean(), self_pback=(p_self * bg).sum() / bg.sum().clamp(min=1))
            x_fp = self._head(U._map(f, lambda t: F.dropout2d(t, U.FP_P, training=True)))
            l_fp = self._masked_bce(x_fp, pl, keep_w)
            self.manual_backward(lam * 0.5 * l_fp)
            del x_fp, f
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
            self._add(loss_fp=l_fp.detach(), loss_s1=ls[0], keep=keep_w.mean(), pl_pos=pl.mean())
            total = total + lam * (0.5 * l_fp.detach() + 0.25 * sum(ls))
        opt.step()
        self.log("loss", total, prog_bar=True, logger=True)

    # ---- extra measurement: background probability by difference-feature magnitude
    def _measure(self):
        super()._measure()
        self._measure_bins()

    def _measure_bins(self):
        A, B, Y, _ = self._meas_set()
        bufs = _bufs(self)
        was_training = self.training
        rng_cpu = torch.get_rng_state()
        rng_cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        self.train()
        ns, ps, pfs, ys = [], [], [], []
        g = torch.Generator(device="cpu").manual_seed(1234)
        with torch.no_grad():
            for i in range(0, A.shape[0], BS):
                a, b, y = A[i:i + BS].to(self.device), B[i:i + BS].to(self.device), Y[i:i + BS].to(self.device)
                f = self._feats({"imageA": a, "imageB": b})
                lv = _level0(f).float()
                n = F.interpolate(lv.norm(dim=1, keepdim=True), size=y.shape[-2:], mode="bilinear", align_corners=False)
                p = torch.sigmoid(self._head(f).float())
                torch.manual_seed(int(torch.randint(0, 2**31 - 1, (1,), generator=g)))
                pf = torch.sigmoid(self._head(U._map(f, lambda t: F.dropout2d(t, U.FP_P, training=True))).float())
                ns.append(n.flatten()); ps.append(p.flatten()); pfs.append(pf.flatten()); ys.append(y.flatten())
                if i == 0 and not getattr(self, "_bins_logged", False):
                    S.log(f"DIAG5: bins use difference level {tuple(lv.shape)} -> {tuple(n.shape)}, prediction {tuple(p.shape)}")
                    self._bins_logged = True
        _restore(self, bufs)
        self.train(was_training)
        torch.set_rng_state(rng_cpu)
        if rng_cuda is not None:
            torch.cuda.set_rng_state_all(rng_cuda)
        n, p, pf, y = torch.cat(ns), torch.cat(ps), torch.cat(pfs), torch.cat(ys)
        bg, tp = y < 0.5, y > 0.5
        nb, pb, pfb = n[bg], p[bg], pf[bg]
        sub = nb[torch.randperm(nb.numel(), generator=torch.Generator().manual_seed(7))[:1_000_000].to(nb.device)]
        edges = torch.quantile(sub, torch.tensor([0.2, 0.4, 0.6, 0.8], device=sub.device))
        k = torch.bucketize(nb, edges)
        bins = []
        for j in range(5):
            m = k == j
            if not bool(m.any()):
                bins.append({"n_med": None, "p": None, "pos": None, "p_fp": None, "pos_fp": None})
                continue
            bins.append({"n_med": float(nb[m].median()), "p": float(pb[m].mean()), "pos": float((pb[m] >= 0.5).float().mean()),
                         "p_fp": float(pfb[m].mean()), "pos_fp": float((pfb[m] >= 0.5).float().mean())})
        r = {"type": "bins", "tag": self.config.tag, "epoch": self.epochs_done, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
             "n_med_true": float(n[tp].median()) if tp.any() else None, "n_med_back": float(nb.median()), "bins": bins}
        with open(D3.MEAS_OUT, "a") as fo:
            fo.write(json.dumps(r) + "\n")
        S.log("DIAG5 bins " + " | ".join("-" if b["p"] is None else f"{b['p']:.4f}/{b['pos']:.4f}" for b in bins))


S.SemiFramework = Diag5
S.UnlabeledPairs = UnlabeledPairsT


# ======================================================================== probe mode
def _build(config):
    mc = S.MetricCollection({"F1": S.BinaryF1Score(), "Recall": S.BinaryRecall(), "Precision": S.BinaryPrecision(),
                             "cIoU": S.BinaryJaccardIndex()})
    semi = {"lambda_u": 1.0, "tau": TAU, "cutmix_p": 0.5, "state_dir": None, "state_every": 0, "log_every": 1,
            "crash_after": 0, "resumed": False, "epochs_done": 0, "elapsed": 0.0}
    return U.UniMatchFramework(mc, dict(semi), config_namespace=config, config=config.as_dict(), logger=None)


def _pairs(fw, lo, hi):
    """Fixed unlabelled pairs lo..hi of the round-3 ordering (0..256 = round-3 measurement set), no augmentation."""
    c = fw.config
    root = Path(c.data.data_path) / "full" / "whu" / "train"
    lab = {p.name for p in (Path(c.data.data_path) / c.data.dataset / "train" / "A").glob("*.png")}
    ds = D.UnlabeledPairsL(root, lab, c)
    files = list(ds.files)
    random.Random(0).shuffle(files)
    files = files[lo:hi]
    A, B, Y = [], [], []
    for f in files:
        a = np.array(Image.open(root / "A" / f).convert("RGB"))
        b = np.array(Image.open(root / "B" / f).convert("RGB"))
        y = np.array(Image.open(root / "label" / f))
        y = y[..., 0] if y.ndim == 3 else y
        A.append(ds.fin(image=a)["image"]); B.append(ds.fin(image=b)["image"])
        Y.append(torch.from_numpy((y > 127).astype(np.float32))[None])
    return torch.stack(A), torch.stack(B), torch.stack(Y), files[:3]


def _probs(fw, A, B, mode, fn=None, seed=None):
    """Change probabilities for all pairs; mode train (BatchNorm batch statistics, buffers restored) or eval."""
    bufs = _bufs(fw)
    was = fw.training
    fw.train(mode == "train")
    out = []
    with torch.no_grad():
        for i in range(0, A.shape[0], BS):
            f = fw._feats({"imageA": A[i:i + BS].to(fw.device), "imageB": B[i:i + BS].to(fw.device)})
            if fn is not None:
                torch.manual_seed(seed + i)
                f = U._map(f, fn)
            out.append(torch.sigmoid(fw._head(f).float()).flatten())
    _restore(fw, bufs)
    fw.train(was)
    return torch.cat(out)


def _stats(p, y):
    bg, tp = y < 0.5, y > 0.5
    pos = p >= 0.5
    inter = (pos & tp).sum().float()
    union = (pos | tp).sum().float()
    return {"p_back": float(p[bg].mean()), "p_true": float(p[tp].mean()), "fp_rate": float(pos[bg].float().mean()),
            "recall": float(pos[tp].float().mean()), "iou": float(inter / union.clamp(min=1)), "pos": float(pos.float().mean())}


def _both(fw, M):
    y = M[2].flatten().to(fw.device)
    return {"train": _stats(_probs(fw, M[0], M[1], "train"), y), "eval": _stats(_probs(fw, M[0], M[1], "eval"), y)}


def _fp_head(fw, f, joint):
    drop = lambda t: F.dropout2d(t, U.FP_P, training=True)
    if not joint:
        return fw._head(U._map(f, drop))
    n = _level0(f).shape[0]
    return fw._head(U._map(f, lambda t: torch.cat([t, drop(t)], dim=0)))[n:]


def _trial(fw, sd0, P, PL, CF, M, term, joint, seed, K, rec):
    fw.load_state_dict(sd0)
    fw.train()
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    opt = torch.optim.AdamW([p for p in fw.parameters() if p.requires_grad], lr=1e-4, weight_decay=0.0)
    scaler = torch.cuda.amp.GradScaler()  # 16-bit mixed precision with loss scaling, as in training (memory)
    N = P[0].shape[0]
    order = torch.randperm(N, generator=torch.Generator().manual_seed(seed))
    traj = []
    for k in range(1, K + 1):
        j = order[torch.arange((k - 1) * BS, k * BS) % N]
        a, b = P[0][j].to(fw.device), P[1][j].to(fw.device)
        pl, cf = PL[j].to(fw.device), CF[j].to(fw.device)
        keep = (cf >= TAU).float()
        if term == "pos":
            keep = keep * pl
        elif term == "neg":
            keep = keep * (1 - pl)
        fw.train()
        with torch.autocast("cuda", dtype=torch.float16):
            f = fw._feats({"imageA": a, "imageB": b})
            x_fp = _fp_head(fw, f, joint)
        loss = (F.binary_cross_entropy_with_logits(x_fp.float(), pl, reduction="none") * keep).sum() / keep.numel()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        del f, x_fp
        if k in rec:
            traj.append({"step": k, "loss": float(loss.detach()), **_both(fw, M)})
    fw.load_state_dict(sd0)
    return traj


def _direction(fw, M):
    y = M[2].flatten().to(fw.device)
    r = {"normal_eval": _stats(_probs(fw, M[0], M[1], "eval"), y), "swap_eval": _stats(_probs(fw, M[1], M[0], "eval"), y)}
    p = _probs(fw, M[0], M[1], "train")
    drop = lambda t: F.dropout2d(t, U.FP_P, training=True)
    flip = lambda t: t * torch.where(torch.rand(t.shape[0], t.shape[1], 1, 1, device=t.device) < 0.5, -1.0, 1.0).to(t.dtype)
    bg, tp, neg, pos = y < 0.5, y > 0.5, p < 0.5, p >= 0.5
    for name, fn in (("drop", drop), ("signflip", flip)):
        q = _probs(fw, M[0], M[1], "train", fn=fn, seed=4321)
        r[name] = {"d_back": float((q - p)[bg].mean()), "d_true": float((q - p)[tp].mean()),
                   "flip_np": float(((q >= 0.5) & neg).sum() / neg.sum().clamp(min=1)),
                   "flip_pn": float(((q < 0.5) & pos).sum() / pos.sum().clamp(min=1)), "pos": float((q >= 0.5).float().mean())}
    return r


def probe_main():
    config = S.get_parser().parse_args()
    S.seed_everything(int(config.seed))
    dev = torch.device("cuda")
    ck = [kv.split("=", 1) for kv in os.environ["DIAG5_CKPTS"].split(",") if kv]
    ckd = dict(ck)
    targets = [t for t in os.environ.get("DIAG5_PROBE_TARGETS", "").split(",") if t]
    match_iou = float(os.environ["DIAG5_MATCH_IOU"]) if os.environ.get("DIAG5_MATCH_IOU") else None
    expect = dict(kv.split("=", 1) for kv in os.environ.get("DIAG5_EXPECT", "").split(",") if kv)
    K = int(os.environ.get("DIAG5_K", "50"))
    seeds = [int(s) for s in os.environ.get("DIAG5_SEEDS", "0,1,2").split(",")]
    rec = {int(r) for r in "10,25,50".split(",") if int(r) <= K} | {K}
    out = os.environ["DIAG5_PROBE_OUT"]

    def emit(r):
        r = {"type": r.pop("type"), "probe": config.tag, **r, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        with open(out, "a") as fo:
            fo.write(json.dumps(r) + "\n")
        S.log("DIAG5 PROBE " + json.dumps(r)[:600])

    S.log(f"DIAG5 probe {config.tag}: {len(ck)} checkpoints, targets {targets}, match {match_iou}, K {K}, seeds {seeds}")
    dm = S.CDDataModule(config, data_path=config.data.data_path, pretrain=False, use_hf=config.data.use_hf,
                        load_in_mem=config.data.load_in_mem)
    vals = {}
    for name, path in ck:
        fw = _build(config)
        fw.load_state_dict(torch.load(path, map_location="cpu"), strict=True)
        fw.generate_and_verify_res_path(Path(config.res_path) / "diag5_probe" / config.tag / name)
        fw.dump_config()
        r = S.Trainer(logger=False, enable_checkpointing=False, accelerator="auto", devices=[0],
                      enable_progress_bar=False).test(model=fw, datamodule=dm, verbose=False)[0]
        vals[name] = float(r["cIoU"]) * 100
        emit({"type": "val", "ckpt": name, "path": path, **{k: float(v) for k, v in r.items()}})
        if name in expect and abs(vals[name] - float(expect[name])) > 0.5:
            emit({"type": "mismatch", "ckpt": name, "val_ciou": vals[name], "expected": float(expect[name])})
            raise SystemExit(f"validation IoU of {name} ({vals[name]:.2f}) differs from the run's own result ({expect[name]})")
        del fw
        torch.cuda.empty_cache()
    chosen = []
    for t in targets:
        if t == "match":
            name = min(vals, key=lambda n: abs(vals[n] - match_iou))
            emit({"type": "match", "ckpt": name, "val_ciou": vals[name], "target_ciou": match_iou})
        else:
            name = t
        chosen.append((t, name))
    for t, name in chosen:
        fw = _build(config)
        sd0 = torch.load(ckd[name], map_location="cpu")
        fw.load_state_dict(sd0, strict=True)
        fw = fw.to(dev)
        M = _pairs(fw, 0, 256)
        Mref = D3.Measured._meas_set(fw)
        assert Mref[3] == M[3] and torch.equal(Mref[0], M[0]), "measurement set differs from round 3"
        P = _pairs(fw, 256, 512)
        assert not set(P[3]) & set(M[3])
        emit({"type": "base", "target": t, "ckpt": name, "val_ciou": vals[name], "first_meas": M[3], "first_probe": P[3], **_both(fw, M)})
        # pseudo-labels of the probe pairs, made once by the checkpoint (train mode, no gradient, buffers restored)
        pp = _probs(fw, P[0], P[1], "train").view(P[2].shape)
        PL, CF = (pp > 0.5).float().cpu(), torch.maximum(pp, 1 - pp).cpu()
        keep = CF >= TAU
        yP = P[2] > 0.5
        emit({"type": "pseudo", "target": t, "ckpt": name, "keep": float(keep.float().mean()), "pl_pos": float(PL.mean()),
              "pl_prec": float(((PL > 0.5) & yP & keep).sum() / ((PL > 0.5) & keep).sum().clamp(min=1))})
        for term, joint in (("both", False), ("both", True), ("pos", False), ("neg", False)):
            for sd in seeds:
                traj = _trial(fw, sd0, P, PL, CF, M, term, joint, sd, K, rec)
                emit({"type": "trial", "target": t, "ckpt": name, "term": term, "joint": joint, "seed": sd, "traj": traj})
        fw.load_state_dict(sd0)
        emit({"type": "direction", "target": t, "ckpt": name, **_direction(fw, M)})
        del fw
        torch.cuda.empty_cache()
    with open(out, "a") as fo:
        fo.write(json.dumps({"type": "probe_done", "probe": config.tag, "time": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
    S.log(f"DIAG5 probe {config.tag} done")


if __name__ == "__main__":
    if MODE == "probe":
        probe_main()
    else:
        S.main()
