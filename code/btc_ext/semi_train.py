"""Hypothesis B, step 2: FixMatch-style semi-supervised training on top of BTC.

This file sits next to BTC's own train.py and reuses BTC's modules unchanged (encoder, difference, decoder, loss,
labelled data pipeline, optimiser and scheduler construction, test metrics). What it adds:

  * an unlabelled stream: the training images that are not in the labelled split (their label files are never opened);
  * a weak view (the same geometric transforms BTC applies to labelled data) and a strong view (weak view + colour
    jitter / grayscale / blur drawn independently for the two dates, + CutMix between samples of the batch);
  * the weak-view prediction, taken without gradient, is the pseudo-label; the strong-view prediction is trained on
    the pixels whose confidence max(p, 1 - p) reaches tau (binary cross-entropy, averaged over all pixels);
  * total loss = supervised dice loss (as in BTC) + lambda_u * unlabelled loss. The two terms are back-propagated one
    after the other and applied in one optimiser step, so memory stays close to the supervised run;
  * with --lambda_u 0 the unlabelled stream is not touched at all: the run is BTC's supervised training through this
    code path (used as a check);
  * pause / resume: every --state_every epochs the full training state (weights, optimiser, schedule, mixed-precision
    scaler, epoch counter, elapsed time) is written atomically to --state_dir; starting the same command again
    continues from there. No validation is run during training; the model after the last epoch is tested once.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import albumentations as A
from albumentations.pytorch import ToTensorV2
from lightning import Trainer, seed_everything
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchmetrics import MetricCollection
from torchmetrics.classification import BinaryF1Score, BinaryJaccardIndex, BinaryPrecision, BinaryRecall

from configs.config_parser import get_parser
from data.datamodule import CDDataModule
from data.transforms import build_transforms
from models.finetune_framework import FinetuneFramework


def log(msg):
    print(f"[semi {time.strftime('%H:%M:%S')}] {msg}", flush=True)


class UnlabeledPairs(Dataset):
    """Image pairs without labels. Returns a weak and a strong view of each pair."""

    def __init__(self, root, exclude_names, config):
        self.root = Path(root)
        self.files = sorted(p.name for p in (self.root / "A").glob("*.png") if p.name not in exclude_names)
        if not self.files:
            raise ValueError(f"no unlabelled images under {root}")
        # Take BTC's own training transforms (Resize, flips, Rotate, Normalize, ToTensor) and split them, so the weak
        # view is exactly what BTC does to labelled data.
        btc = build_transforms(config, pretrain=False, test=False, has_mask=False).transforms.transforms
        assert isinstance(btc[-2], A.Normalize) and isinstance(btc[-1], ToTensorV2), [type(t).__name__ for t in btc]
        self.geo = A.Compose(list(btc[:-2]), additional_targets={"imageB": "image"})
        self.fin = A.Compose([btc[-2], btc[-1]])
        self.strong = A.Compose(
            [
                A.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5, hue=0.25, p=0.8),
                A.ToGray(p=0.2),
                A.GaussianBlur(blur_limit=(3, 7), p=0.5),
            ]
        )

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        f = self.files[i]
        a = np.array(Image.open(self.root / "A" / f).convert("RGB"))
        b = np.array(Image.open(self.root / "B" / f).convert("RGB"))
        g = self.geo(image=a, imageB=b)
        wa, wb = g["image"], g["imageB"]
        sa = self.strong(image=wa)["image"]
        sb = self.strong(image=wb)["image"]
        return {
            "wA": self.fin(image=wa)["image"],
            "wB": self.fin(image=wb)["image"],
            "sA": self.fin(image=sa)["image"],
            "sB": self.fin(image=sb)["image"],
        }


def cutmix_mask(n, h, w, p, device):
    """Boolean [n,1,h,w]: True inside the box that is replaced by the neighbouring sample (box rules as in UniMatch)."""
    m = torch.zeros(n, 1, h, w, dtype=torch.bool, device=device)
    for i in range(n):
        if np.random.rand() > p:
            continue
        area = np.random.uniform(0.02, 0.4) * h * w
        ratio = float(np.exp(np.random.uniform(np.log(0.3), np.log(1 / 0.3))))
        bh = int(min(h, max(1, round(np.sqrt(area * ratio)))))
        bw = int(min(w, max(1, round(np.sqrt(area / ratio)))))
        y = np.random.randint(0, h - bh + 1)
        x = np.random.randint(0, w - bw + 1)
        m[i, :, y : y + bh, x : x + bw] = True
    return m


class SemiFramework(FinetuneFramework):
    def __init__(self, metrics, semi, *args, **kwargs):
        super().__init__(metrics, *args, **kwargs)
        self.semi = semi
        self.automatic_optimization = False
        self.unl_loader = None
        self._unl_iter = None
        self.epochs_done = int(semi.get("epochs_done", 0))
        self.elapsed_prev = float(semi.get("elapsed", 0.0))
        self.t_session = time.time()
        self._acc = {}

    # ---- results folder: same naming as BTC, but an existing folder is allowed (needed for resume)
    def generate_and_verify_res_path(self, save_path):
        if self.res_path is None:
            c = self.config
            name = f"{c.tag}_[{self.enc.name}_{self.diff.name}_{self.dec.name}_{self.loss_name}]"
            p = Path(save_path) / c.config_tag / name / c.data.dataset
            p.mkdir(parents=True, exist_ok=True)
            self.res_path = p
        return self.res_path

    # ---- unlabelled stream
    def _next_unl(self):
        if self._unl_iter is None:
            self._unl_iter = iter(self.unl_loader)
        try:
            b = next(self._unl_iter)
        except StopIteration:
            self._unl_iter = iter(self.unl_loader)
            b = next(self._unl_iter)
        return {k: v.to(self.device, non_blocking=True) for k, v in b.items()}

    def _add(self, **kw):
        for k, v in kw.items():
            s, n = self._acc.get(k, (0.0, 0))
            self._acc[k] = (s + float(v), n + 1)

    def on_train_start(self):
        st = self.semi.get("resume_state")
        if st:
            self.optimizers().optimizer.load_state_dict(st["optimizer"])
            sch = self.lr_schedulers()
            if sch is not None and st.get("scheduler") is not None:
                sch.load_state_dict(st["scheduler"])
            scaler = getattr(self.trainer.precision_plugin, "scaler", None)
            if scaler is not None and st.get("scaler") is not None:
                scaler.load_state_dict(st["scaler"])
            self.semi["resume_state"] = None
            log(f"optimiser / schedule / scaler restored, continuing after epoch {self.epochs_done}")
        self.t_session = time.time()
        self.t_epoch = time.time()

    def training_step(self, batch, *args, **kwargs):
        opt = self.optimizers()
        opt.zero_grad()

        # supervised term, exactly BTC's
        x = self.forward(batch)
        assert not isinstance(x, tuple), "auxiliary head is not supported in the semi-supervised script"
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
            sA, sB = u["sA"], u["sB"]
            if self.semi["cutmix_p"] > 0:
                m = cutmix_mask(sA.shape[0], sA.shape[-2], sA.shape[-1], self.semi["cutmix_p"], sA.device)
                sA = torch.where(m, sA.roll(1, 0), sA)
                sB = torch.where(m, sB.roll(1, 0), sB)
                pl = torch.where(m, pl.roll(1, 0), pl)
                conf = torch.where(m, conf.roll(1, 0), conf)
            assert pl.shape[-2:] == sA.shape[-2:], (pl.shape, sA.shape)
            keep = (conf >= self.semi["tau"]).float()
            x_s = self.forward({"imageA": sA, "imageB": sB}).float()
            per_pixel = F.binary_cross_entropy_with_logits(x_s, pl, reduction="none")
            loss_u = (per_pixel * keep).sum() / keep.numel()
            self.manual_backward(lam * loss_u)
            self._add(loss_u=loss_u.detach(), keep=keep.mean(), pl_pos=pl.mean())
            total = total + lam * loss_u.detach()

        opt.step()
        self.log("loss", total, prog_bar=True, logger=True)

    def on_train_epoch_end(self):
        sch = self.lr_schedulers()
        if sch is not None:
            sch.step()
        self.epochs_done += 1
        total = int(self.config.train.epochs)
        stats = {k: s / max(n, 1) for k, (s, n) in self._acc.items()}
        self._acc = {}
        lr = self.optimizers().optimizer.param_groups[0]["lr"]
        every = int(self.semi.get("log_every", 1))
        if self.epochs_done % every == 0 or self.epochs_done == total:
            msg = " ".join(f"{k}={v:.4f}" for k, v in stats.items())
            log(f"epoch {self.epochs_done}/{total} next_lr={lr:.3e} {msg} epoch_s={time.time() - self.t_epoch:.1f}")
        self.t_epoch = time.time()

        k = int(self.semi.get("state_every", 0))
        sd = self.semi.get("state_dir")
        if sd and ((k > 0 and self.epochs_done % k == 0) or self.epochs_done == total):
            self.save_state(Path(sd))
        ca = int(self.semi.get("crash_after", 0))
        if ca and self.epochs_done == ca and not self.semi.get("resumed"):
            log(f"--crash_after {ca}: simulating an abnormal stop now")
            sys.stdout.flush()
            os._exit(75)

    def elapsed(self):
        return self.elapsed_prev + (time.time() - self.t_session)

    def save_state(self, sd):
        sd.mkdir(parents=True, exist_ok=True)
        sch = self.lr_schedulers()
        scaler = getattr(self.trainer.precision_plugin, "scaler", None)
        state = {
            "model": self.state_dict(),
            "optimizer": self.optimizers().optimizer.state_dict(),
            "scheduler": sch.state_dict() if sch is not None else None,
            "scaler": scaler.state_dict() if scaler is not None else None,
            "epochs_done": self.epochs_done,
            "elapsed": self.elapsed(),
            "tag": self.config.tag,
            "seed": int(self.config.seed),
            "total_epochs": int(self.config.train.epochs),
        }
        tmp = sd / "state.tmp"
        torch.save(state, tmp)
        os.replace(tmp, sd / "state.ckpt")
        (sd / "heartbeat.json").write_text(
            json.dumps({"tag": self.config.tag, "epochs_done": self.epochs_done, "total_epochs": state["total_epochs"],
                        "elapsed_s": round(state["elapsed"]), "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")})
        )
        log(f"state saved after epoch {self.epochs_done}")


def main():
    parser = get_parser()
    parser.add_argument("--unl_root", type=str, default=None, help="folder with A/ and B/ of all training pairs")
    parser.add_argument("--lambda_u", type=float, default=1.0)
    parser.add_argument("--tau", type=float, default=0.95)
    parser.add_argument("--unl_batch", type=int, default=32)
    parser.add_argument("--cutmix_p", type=float, default=0.5)
    parser.add_argument("--state_dir", type=str, default=None)
    parser.add_argument("--state_every", type=int, default=0, help="save the training state every N epochs (0 = only at the end)")
    parser.add_argument("--log_every", type=int, default=1)
    parser.add_argument("--crash_after", type=int, default=0, help="test only: kill the process after this epoch")
    parser.add_argument("--results_csv", type=str, default=None)
    config = parser.parse_args()

    sd = Path(config.state_dir) if config.state_dir else None
    resume_state, resumes = None, 0
    if sd is not None:
        sd.mkdir(parents=True, exist_ok=True)
        if (sd / "state.ckpt").exists():
            resume_state = torch.load(sd / "state.ckpt", map_location="cpu", weights_only=False)
            assert resume_state["tag"] == config.tag and resume_state["seed"] == int(config.seed), "state belongs to another run"
            assert resume_state["total_epochs"] == int(config.train.epochs), "state was saved with a different epoch count"
            resumes = int((sd / "resumes.txt").read_text()) + 1 if (sd / "resumes.txt").exists() else 1
            (sd / "resumes.txt").write_text(str(resumes))
            log(f"found saved state after epoch {resume_state['epochs_done']} (resume number {resumes})")
        elif (sd / "resumes.txt").exists():
            resumes = int((sd / "resumes.txt").read_text())

    # a resumed session must not replay the same random augmentations from the beginning
    seed_everything(int(config.seed) + 100003 * resumes)

    datamodule = CDDataModule(
        config, data_path=config.data.data_path, pretrain=False, use_hf=config.data.use_hf, load_in_mem=config.data.load_in_mem
    )
    semi = {
        "lambda_u": float(config.lambda_u), "tau": float(config.tau), "cutmix_p": float(config.cutmix_p),
        "state_dir": str(sd) if sd else None, "state_every": int(config.state_every), "log_every": int(config.log_every),
        "crash_after": int(config.crash_after), "resumed": resume_state is not None,
        "epochs_done": resume_state["epochs_done"] if resume_state else 0,
        "elapsed": resume_state["elapsed"] if resume_state else 0.0,
    }
    fw = SemiFramework(
        MetricCollection({"F1": BinaryF1Score(), "Recall": BinaryRecall(), "Precision": BinaryPrecision(), "cIoU": BinaryJaccardIndex()}),
        dict(semi),
        config_namespace=config,
        config=config.as_dict(),
        logger=None,
    )
    fw.semi["resume_state"] = resume_state
    if resume_state:
        fw.load_state_dict(resume_state["model"])
    res_path = fw.generate_and_verify_res_path(Path(config.res_path) / str(config.seed))
    fw.dump_config()

    n_lab = len(datamodule.train_data)
    if config.lambda_u > 0:
        assert config.unl_root, "--unl_root is required when lambda_u > 0"
        lab_dir = Path(config.data.data_path) / config.data.dataset / "train" / "A"
        lab_names = {p.name for p in lab_dir.glob("*.png")}
        unl = UnlabeledPairs(config.unl_root, lab_names, config)
        n_all = len(list((Path(config.unl_root) / "A").glob("*.png")))
        assert len(unl) + len(lab_names) == n_all, (len(unl), len(lab_names), n_all)
        fw.unl_loader = DataLoader(
            unl, batch_size=int(config.unl_batch), shuffle=True, drop_last=True,
            num_workers=config.data.num_workers, persistent_workers=config.data.num_workers > 0,
        )
        log(f"labelled pairs {n_lab}, unlabelled pairs {len(unl)} (all training pairs {n_all}); lambda_u={config.lambda_u} tau={config.tau} cutmix_p={config.cutmix_p}")
    else:
        log(f"labelled pairs {n_lab}; lambda_u=0, supervised training through the semi-supervised code path")

    total = int(config.train.epochs)
    remaining = total - fw.epochs_done
    has_cuda = torch.cuda.is_available()
    assert config.train.grad_clip_val is None, "gradient clipping is not handled in manual optimisation"
    if remaining > 0:
        if has_cuda:
            torch.cuda.reset_peak_memory_stats()
        trainer = Trainer(
            max_epochs=remaining,
            logger=False,
            enable_progress_bar=False,
            enable_checkpointing=False,
            accelerator="auto",
            devices=config.devices if has_cuda else "auto",
            precision="16-mixed" if has_cuda else None,
            limit_val_batches=0,
            num_sanity_val_steps=0,
        )
        log(f"training: {remaining} of {total} epochs to go, {len(datamodule.train_dataloader())} iterations per epoch")
        trainer.fit(model=fw, train_dataloaders=datamodule.train_dataloader())
    else:
        log("training already complete in the saved state, going straight to the test")
    train_seconds = fw.elapsed() if remaining > 0 else fw.elapsed_prev
    peak_gb = torch.cuda.max_memory_allocated() / 2**30 if has_cuda else 0.0

    log("testing the model after the last epoch")
    tester = Trainer(logger=False, enable_checkpointing=False, accelerator="auto", devices=[0] if has_cuda else "auto")
    results = tester.test(model=fw, datamodule=datamodule)
    pd.DataFrame(results).to_csv(res_path / "res.csv", index=False)
    r = results[0]
    info = {
        "tag": config.tag, "dataset": config.data.dataset, "seed": int(config.seed), "epochs": total, "labelled": n_lab,
        "lambda_u": float(config.lambda_u), "tau": float(config.tau), "cutmix_p": float(config.cutmix_p),
        "F1": r["F1"], "Precision": r["Precision"], "Recall": r["Recall"], "cIoU": r["cIoU"],
        "train_seconds": round(train_seconds), "resumes": resumes, "peak_gpu_gb": round(peak_gb, 2), "res_path": str(res_path),
    }
    (res_path / "run_info.json").write_text(json.dumps(info, indent=1))
    log("RESULT " + json.dumps(info))
    if config.results_csv:
        cols = ["tag", "dataset", "seed", "epochs", "labelled", "lambda_u", "tau", "cutmix_p", "F1", "Precision", "Recall", "cIoU", "train_seconds", "resumes", "peak_gpu_gb"]
        p = Path(config.results_csv)
        new = not p.exists()
        with p.open("a", encoding="utf-8") as f:
            if new:
                f.write(",".join(cols) + "\n")
            f.write(",".join(str(info[c]) for c in cols) + "\n")
    if sd is not None:
        (sd / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
        if (sd / "state.ckpt").exists():
            (sd / "state.ckpt").unlink()


if __name__ == "__main__":
    main()
