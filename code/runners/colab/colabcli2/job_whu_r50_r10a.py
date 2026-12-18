# Colab CLI job, queue whu_r50_r10a (WHU-CD ResNet-50, PLAN_CN.md 2026-11-29 17:20); started detached by run_job.sh. Generated from job_r50_20.py: WHU data build + check instead of LEVIR, WHU unlabelled pool, WHU queues.

# Generated from the notebook cells; %%writefile cells become plain file writes.

# ---- 1. 配置(命令行版:不挂载 Drive)----
QUEUE_NAME = "whu_r50_r10a"            # "val" = 验证集调参队列;"final" = 最终评测队列
RELEASE_WHEN_DONE = True      # 队列跑完后自动释放显卡
RELEASE_ON_PAUSE = True       # 手动中断(暂停)后保存状态并释放显卡

import json, os, re, shutil, subprocess, sys, time
DRIVE = '/content/btc_semi'   # CLI variant: results stay on the VM and are pulled by run_job.sh (no Drive mount)
os.makedirs(DRIVE + '/logs', exist_ok=True)
WORK = '/content/work'; BTC = WORK + '/BTC-change-detection'; RAW = WORK + '/semicd_raw'; OUT = WORK + '/semicd_btc'
VENV = '/content/venv'; PY = VENV + '/bin/python'; STATE = '/content/state'
os.makedirs(WORK, exist_ok=True); os.makedirs(STATE, exist_ok=True)
BTC_COMMIT = 'db41090f2f26b84b2bd803b517756a10f0805b2f'

def sh(cmd, **kw):
    print('$', cmd if isinstance(cmd, str) else ' '.join(cmd), flush=True)
    return subprocess.run(cmd, shell=isinstance(cmd, str), check=True, **kw)

def set_status(state, **kw):
    d = {'state': state, 'queue': QUEUE_NAME, 'updated': time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()), **kw}
    with open(DRIVE + '/status.json', 'w') as f: json.dump(d, f, ensure_ascii=False)

gpu = subprocess.run('nvidia-smi --query-gpu=name,memory.total --format=csv,noheader', shell=True, capture_output=True, text=True).stdout.strip()
print('GPU:', gpu or '没有 GPU —— 请在「代码执行程序 → 更改运行时类型」里选 A100')
assert gpu, 'no GPU runtime'
set_status('SETUP', gpu=gpu)

import os; os.environ['MPLBACKEND'] = 'Agg'   # fix: Colab's inline matplotlib backend does not exist inside the virtual environment

# ---- 2. 环境(与本机 btc_env 相同的版本,装在独立的虚拟环境里)----
PKGS = ("torch==2.7.0+cu118 torchvision==0.22.0+cu118 lightning==2.6.6 torchmetrics==1.7.2 albumentations==2.0.8 albucore==0.0.24 "
        "transformers==4.48.3 tokenizers==0.21.4 safetensors==0.8.0 timm==1.0.31 jsonargparse==4.53.0 numpy==2.2.6 datasets==3.6.0 "
        "huggingface_hub==0.36.2 opencv-python-headless==5.1.0.95 pillow==12.3.0 pandas==2.3.3 scipy==1.15.3 einops==0.8.2 yacs==0.1.8 "
        "h5py==3.16.0 matplotlib==3.10.9 wandb==0.31.0 pyyaml==6.0.3 attrs")
# G4 = RTX PRO 6000 Blackwell (compute capability 12.x): the cu118 wheels have no kernels for it, so use the cu128 build
# of the same torch / torchvision versions there. Every run of a ratio uses one card type (PLAN_CN.md 11-24).
CC = subprocess.run('nvidia-smi --query-gpu=compute_cap --format=csv,noheader', shell=True, capture_output=True, text=True).stdout.strip()
CU = 'cu128' if ('Blackwell' in gpu or 'RTX PRO 6000' in gpu or CC.startswith('12')) else 'cu118'
PKGS = PKGS.replace('+cu118', '+' + CU)
print('compute capability', CC or '?', '-> torch build', CU)
if not os.path.exists(VENV + '/.ok'):
    t0 = time.time()
    sh(f'{sys.executable} -m pip -q install virtualenv')
    sh(f'{sys.executable} -m virtualenv -q {VENV}')
    sh(f'{VENV}/bin/pip -q install --extra-index-url https://download.pytorch.org/whl/{CU} {PKGS}')
    open(VENV + '/.ok', 'w').close()
    print(f'environment built in {time.time() - t0:.0f} s')
sh([PY, '-c', 'import sys, torch, lightning, albumentations, torchmetrics, transformers; '
              'print("python", sys.version.split()[0], "| torch", torch.__version__, "| lightning", lightning.__version__, "| albumentations", albumentations.__version__, '
              '"| torchmetrics", torchmetrics.__version__, "| transformers", transformers.__version__); '
              'assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'])
if not os.path.exists(BTC + '/train.py'):
    sh(f'git clone -q https://github.com/blaz-r/BTC-change-detection.git {BTC}')
sh(f'git -C {BTC} checkout -q {BTC_COMMIT} && git -C {BTC} rev-parse HEAD')

import os; os.makedirs(os.path.dirname('/content/work/BTC-change-detection/semi_train.py'), exist_ok=True)
open('/content/work/BTC-change-detection/semi_train.py', 'w').write('"""Hypothesis B, step 2: FixMatch-style semi-supervised training on top of BTC.\n\nThis file sits next to BTC\'s own train.py and reuses BTC\'s modules unchanged (encoder, difference, decoder, loss,\nlabelled data pipeline, optimiser and scheduler construction, test metrics). What it adds:\n\n  * an unlabelled stream: the training images that are not in the labelled split (their label files are never opened);\n  * a weak view (the same geometric transforms BTC applies to labelled data) and a strong view (weak view + colour\n    jitter / grayscale / blur drawn independently for the two dates, + CutMix between samples of the batch);\n  * the weak-view prediction, taken without gradient, is the pseudo-label; the strong-view prediction is trained on\n    the pixels whose confidence max(p, 1 - p) reaches tau (binary cross-entropy, averaged over all pixels);\n  * total loss = supervised dice loss (as in BTC) + lambda_u * unlabelled loss. The two terms are back-propagated one\n    after the other and applied in one optimiser step, so memory stays close to the supervised run;\n  * with --lambda_u 0 the unlabelled stream is not touched at all: the run is BTC\'s supervised training through this\n    code path (used as a check);\n  * pause / resume: every --state_every epochs the full training state (weights, optimiser, schedule, mixed-precision\n    scaler, epoch counter, elapsed time) is written atomically to --state_dir; starting the same command again\n    continues from there. No validation is run during training; the model after the last epoch is tested once.\n"""\nimport json\nimport os\nimport sys\nimport time\nfrom pathlib import Path\n\nimport numpy as np\nimport pandas as pd\nimport torch\nimport torch.nn.functional as F\nimport albumentations as A\nfrom albumentations.pytorch import ToTensorV2\nfrom lightning import Trainer, seed_everything\nfrom PIL import Image\nfrom torch.utils.data import DataLoader, Dataset\nfrom torchmetrics import MetricCollection\nfrom torchmetrics.classification import BinaryF1Score, BinaryJaccardIndex, BinaryPrecision, BinaryRecall\n\nfrom configs.config_parser import get_parser\nfrom data.datamodule import CDDataModule\nfrom data.transforms import build_transforms\nfrom models.finetune_framework import FinetuneFramework\n\n\ndef log(msg):\n    print(f"[semi {time.strftime(\'%H:%M:%S\')}] {msg}", flush=True)\n\n\nclass UnlabeledPairs(Dataset):\n    """Image pairs without labels. Returns a weak and a strong view of each pair."""\n\n    def __init__(self, root, exclude_names, config):\n        self.root = Path(root)\n        self.files = sorted(p.name for p in (self.root / "A").glob("*.png") if p.name not in exclude_names)\n        if not self.files:\n            raise ValueError(f"no unlabelled images under {root}")\n        # Take BTC\'s own training transforms (Resize, flips, Rotate, Normalize, ToTensor) and split them, so the weak\n        # view is exactly what BTC does to labelled data.\n        btc = build_transforms(config, pretrain=False, test=False, has_mask=False).transforms.transforms\n        assert isinstance(btc[-2], A.Normalize) and isinstance(btc[-1], ToTensorV2), [type(t).__name__ for t in btc]\n        self.geo = A.Compose(list(btc[:-2]), additional_targets={"imageB": "image"})\n        self.fin = A.Compose([btc[-2], btc[-1]])\n        self.strong = A.Compose(\n            [\n                A.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5, hue=0.25, p=0.8),\n                A.ToGray(p=0.2),\n                A.GaussianBlur(blur_limit=(3, 7), p=0.5),\n            ]\n        )\n\n    def __len__(self):\n        return len(self.files)\n\n    def __getitem__(self, i):\n        f = self.files[i]\n        a = np.array(Image.open(self.root / "A" / f).convert("RGB"))\n        b = np.array(Image.open(self.root / "B" / f).convert("RGB"))\n        g = self.geo(image=a, imageB=b)\n        wa, wb = g["image"], g["imageB"]\n        sa = self.strong(image=wa)["image"]\n        sb = self.strong(image=wb)["image"]\n        return {\n            "wA": self.fin(image=wa)["image"],\n            "wB": self.fin(image=wb)["image"],\n            "sA": self.fin(image=sa)["image"],\n            "sB": self.fin(image=sb)["image"],\n        }\n\n\ndef cutmix_mask(n, h, w, p, device):\n    """Boolean [n,1,h,w]: True inside the box that is replaced by the neighbouring sample (box rules as in UniMatch)."""\n    m = torch.zeros(n, 1, h, w, dtype=torch.bool, device=device)\n    for i in range(n):\n        if np.random.rand() > p:\n            continue\n        area = np.random.uniform(0.02, 0.4) * h * w\n        ratio = float(np.exp(np.random.uniform(np.log(0.3), np.log(1 / 0.3))))\n        bh = int(min(h, max(1, round(np.sqrt(area * ratio)))))\n        bw = int(min(w, max(1, round(np.sqrt(area / ratio)))))\n        y = np.random.randint(0, h - bh + 1)\n        x = np.random.randint(0, w - bw + 1)\n        m[i, :, y : y + bh, x : x + bw] = True\n    return m\n\n\nclass SemiFramework(FinetuneFramework):\n    def __init__(self, metrics, semi, *args, **kwargs):\n        super().__init__(metrics, *args, **kwargs)\n        self.semi = semi\n        self.automatic_optimization = False\n        self.unl_loader = None\n        self._unl_iter = None\n        self.epochs_done = int(semi.get("epochs_done", 0))\n        self.elapsed_prev = float(semi.get("elapsed", 0.0))\n        self.t_session = time.time()\n        self._acc = {}\n\n    # ---- results folder: same naming as BTC, but an existing folder is allowed (needed for resume)\n    def generate_and_verify_res_path(self, save_path):\n        if self.res_path is None:\n            c = self.config\n            name = f"{c.tag}_[{self.enc.name}_{self.diff.name}_{self.dec.name}_{self.loss_name}]"\n            p = Path(save_path) / c.config_tag / name / c.data.dataset\n            p.mkdir(parents=True, exist_ok=True)\n            self.res_path = p\n        return self.res_path\n\n    # ---- unlabelled stream\n    def _next_unl(self):\n        if self._unl_iter is None:\n            self._unl_iter = iter(self.unl_loader)\n        try:\n            b = next(self._unl_iter)\n        except StopIteration:\n            self._unl_iter = iter(self.unl_loader)\n            b = next(self._unl_iter)\n        return {k: v.to(self.device, non_blocking=True) for k, v in b.items()}\n\n    def _add(self, **kw):\n        for k, v in kw.items():\n            s, n = self._acc.get(k, (0.0, 0))\n            self._acc[k] = (s + float(v), n + 1)\n\n    def on_train_start(self):\n        st = self.semi.get("resume_state")\n        if st:\n            self.optimizers().optimizer.load_state_dict(st["optimizer"])\n            sch = self.lr_schedulers()\n            if sch is not None and st.get("scheduler") is not None:\n                sch.load_state_dict(st["scheduler"])\n            scaler = getattr(self.trainer.precision_plugin, "scaler", None)\n            if scaler is not None and st.get("scaler") is not None:\n                scaler.load_state_dict(st["scaler"])\n            self.semi["resume_state"] = None\n            log(f"optimiser / schedule / scaler restored, continuing after epoch {self.epochs_done}")\n        self.t_session = time.time()\n        self.t_epoch = time.time()\n\n    def training_step(self, batch, *args, **kwargs):\n        opt = self.optimizers()\n        opt.zero_grad()\n\n        # supervised term, exactly BTC\'s\n        x = self.forward(batch)\n        assert not isinstance(x, tuple), "auxiliary head is not supported in the semi-supervised script"\n        loss_s, _ = self.criterion(x, batch["label"])\n        self.manual_backward(loss_s)\n        self._add(loss_s=loss_s.detach())\n        total = loss_s.detach()\n\n        lam = self.semi["lambda_u"]\n        if lam > 0:\n            u = self._next_unl()\n            with torch.no_grad():\n                p_w = torch.sigmoid(self.forward({"imageA": u["wA"], "imageB": u["wB"]}).float())\n                pl = (p_w > 0.5).float()\n                conf = torch.maximum(p_w, 1 - p_w)\n            sA, sB = u["sA"], u["sB"]\n            if self.semi["cutmix_p"] > 0:\n                m = cutmix_mask(sA.shape[0], sA.shape[-2], sA.shape[-1], self.semi["cutmix_p"], sA.device)\n                sA = torch.where(m, sA.roll(1, 0), sA)\n                sB = torch.where(m, sB.roll(1, 0), sB)\n                pl = torch.where(m, pl.roll(1, 0), pl)\n                conf = torch.where(m, conf.roll(1, 0), conf)\n            assert pl.shape[-2:] == sA.shape[-2:], (pl.shape, sA.shape)\n            keep = (conf >= self.semi["tau"]).float()\n            x_s = self.forward({"imageA": sA, "imageB": sB}).float()\n            per_pixel = F.binary_cross_entropy_with_logits(x_s, pl, reduction="none")\n            loss_u = (per_pixel * keep).sum() / keep.numel()\n            self.manual_backward(lam * loss_u)\n            self._add(loss_u=loss_u.detach(), keep=keep.mean(), pl_pos=pl.mean())\n            total = total + lam * loss_u.detach()\n\n        opt.step()\n        self.log("loss", total, prog_bar=True, logger=True)\n\n    def on_train_epoch_end(self):\n        sch = self.lr_schedulers()\n        if sch is not None:\n            sch.step()\n        self.epochs_done += 1\n        total = int(self.config.train.epochs)\n        stats = {k: s / max(n, 1) for k, (s, n) in self._acc.items()}\n        self._acc = {}\n        lr = self.optimizers().optimizer.param_groups[0]["lr"]\n        every = int(self.semi.get("log_every", 1))\n        if self.epochs_done % every == 0 or self.epochs_done == total:\n            msg = " ".join(f"{k}={v:.4f}" for k, v in stats.items())\n            log(f"epoch {self.epochs_done}/{total} next_lr={lr:.3e} {msg} epoch_s={time.time() - self.t_epoch:.1f}")\n        self.t_epoch = time.time()\n\n        k = int(self.semi.get("state_every", 0))\n        sd = self.semi.get("state_dir")\n        if sd and ((k > 0 and self.epochs_done % k == 0) or self.epochs_done == total):\n            self.save_state(Path(sd))\n        ca = int(self.semi.get("crash_after", 0))\n        if ca and self.epochs_done == ca and not self.semi.get("resumed"):\n            log(f"--crash_after {ca}: simulating an abnormal stop now")\n            sys.stdout.flush()\n            os._exit(75)\n\n    def elapsed(self):\n        return self.elapsed_prev + (time.time() - self.t_session)\n\n    def save_state(self, sd):\n        sd.mkdir(parents=True, exist_ok=True)\n        sch = self.lr_schedulers()\n        scaler = getattr(self.trainer.precision_plugin, "scaler", None)\n        state = {\n            "model": self.state_dict(),\n            "optimizer": self.optimizers().optimizer.state_dict(),\n            "scheduler": sch.state_dict() if sch is not None else None,\n            "scaler": scaler.state_dict() if scaler is not None else None,\n            "epochs_done": self.epochs_done,\n            "elapsed": self.elapsed(),\n            "tag": self.config.tag,\n            "seed": int(self.config.seed),\n            "total_epochs": int(self.config.train.epochs),\n        }\n        tmp = sd / "state.tmp"\n        torch.save(state, tmp)\n        os.replace(tmp, sd / "state.ckpt")\n        (sd / "heartbeat.json").write_text(\n            json.dumps({"tag": self.config.tag, "epochs_done": self.epochs_done, "total_epochs": state["total_epochs"],\n                        "elapsed_s": round(state["elapsed"]), "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")})\n        )\n        log(f"state saved after epoch {self.epochs_done}")\n\n\ndef main():\n    parser = get_parser()\n    parser.add_argument("--unl_root", type=str, default=None, help="folder with A/ and B/ of all training pairs")\n    parser.add_argument("--lambda_u", type=float, default=1.0)\n    parser.add_argument("--tau", type=float, default=0.95)\n    parser.add_argument("--unl_batch", type=int, default=32)\n    parser.add_argument("--cutmix_p", type=float, default=0.5)\n    parser.add_argument("--state_dir", type=str, default=None)\n    parser.add_argument("--state_every", type=int, default=0, help="save the training state every N epochs (0 = only at the end)")\n    parser.add_argument("--log_every", type=int, default=1)\n    parser.add_argument("--crash_after", type=int, default=0, help="test only: kill the process after this epoch")\n    parser.add_argument("--results_csv", type=str, default=None)\n    config = parser.parse_args()\n\n    sd = Path(config.state_dir) if config.state_dir else None\n    resume_state, resumes = None, 0\n    if sd is not None:\n        sd.mkdir(parents=True, exist_ok=True)\n        if (sd / "state.ckpt").exists():\n            resume_state = torch.load(sd / "state.ckpt", map_location="cpu", weights_only=False)\n            assert resume_state["tag"] == config.tag and resume_state["seed"] == int(config.seed), "state belongs to another run"\n            assert resume_state["total_epochs"] == int(config.train.epochs), "state was saved with a different epoch count"\n            resumes = int((sd / "resumes.txt").read_text()) + 1 if (sd / "resumes.txt").exists() else 1\n            (sd / "resumes.txt").write_text(str(resumes))\n            log(f"found saved state after epoch {resume_state[\'epochs_done\']} (resume number {resumes})")\n        elif (sd / "resumes.txt").exists():\n            resumes = int((sd / "resumes.txt").read_text())\n\n    # a resumed session must not replay the same random augmentations from the beginning\n    seed_everything(int(config.seed) + 100003 * resumes)\n\n    datamodule = CDDataModule(\n        config, data_path=config.data.data_path, pretrain=False, use_hf=config.data.use_hf, load_in_mem=config.data.load_in_mem\n    )\n    semi = {\n        "lambda_u": float(config.lambda_u), "tau": float(config.tau), "cutmix_p": float(config.cutmix_p),\n        "state_dir": str(sd) if sd else None, "state_every": int(config.state_every), "log_every": int(config.log_every),\n        "crash_after": int(config.crash_after), "resumed": resume_state is not None,\n        "epochs_done": resume_state["epochs_done"] if resume_state else 0,\n        "elapsed": resume_state["elapsed"] if resume_state else 0.0,\n    }\n    fw = SemiFramework(\n        MetricCollection({"F1": BinaryF1Score(), "Recall": BinaryRecall(), "Precision": BinaryPrecision(), "cIoU": BinaryJaccardIndex()}),\n        dict(semi),\n        config_namespace=config,\n        config=config.as_dict(),\n        logger=None,\n    )\n    fw.semi["resume_state"] = resume_state\n    if resume_state:\n        fw.load_state_dict(resume_state["model"])\n    res_path = fw.generate_and_verify_res_path(Path(config.res_path) / str(config.seed))\n    fw.dump_config()\n\n    n_lab = len(datamodule.train_data)\n    if config.lambda_u > 0:\n        assert config.unl_root, "--unl_root is required when lambda_u > 0"\n        lab_dir = Path(config.data.data_path) / config.data.dataset / "train" / "A"\n        lab_names = {p.name for p in lab_dir.glob("*.png")}\n        unl = UnlabeledPairs(config.unl_root, lab_names, config)\n        n_all = len(list((Path(config.unl_root) / "A").glob("*.png")))\n        assert len(unl) + len(lab_names) == n_all, (len(unl), len(lab_names), n_all)\n        fw.unl_loader = DataLoader(\n            unl, batch_size=int(config.unl_batch), shuffle=True, drop_last=True,\n            num_workers=config.data.num_workers, persistent_workers=config.data.num_workers > 0,\n        )\n        log(f"labelled pairs {n_lab}, unlabelled pairs {len(unl)} (all training pairs {n_all}); lambda_u={config.lambda_u} tau={config.tau} cutmix_p={config.cutmix_p}")\n    else:\n        log(f"labelled pairs {n_lab}; lambda_u=0, supervised training through the semi-supervised code path")\n\n    total = int(config.train.epochs)\n    remaining = total - fw.epochs_done\n    has_cuda = torch.cuda.is_available()\n    assert config.train.grad_clip_val is None, "gradient clipping is not handled in manual optimisation"\n    if remaining > 0:\n        if has_cuda:\n            torch.cuda.reset_peak_memory_stats()\n        trainer = Trainer(\n            max_epochs=remaining,\n            logger=False,\n            enable_progress_bar=False,\n            enable_checkpointing=False,\n            accelerator="auto",\n            devices=config.devices if has_cuda else "auto",\n            precision="16-mixed" if has_cuda else None,\n            limit_val_batches=0,\n            num_sanity_val_steps=0,\n        )\n        log(f"training: {remaining} of {total} epochs to go, {len(datamodule.train_dataloader())} iterations per epoch")\n        trainer.fit(model=fw, train_dataloaders=datamodule.train_dataloader())\n    else:\n        log("training already complete in the saved state, going straight to the test")\n    train_seconds = fw.elapsed() if remaining > 0 else fw.elapsed_prev\n    peak_gb = torch.cuda.max_memory_allocated() / 2**30 if has_cuda else 0.0\n\n    log("testing the model after the last epoch")\n    tester = Trainer(logger=False, enable_checkpointing=False, accelerator="auto", devices=[0] if has_cuda else "auto")\n    results = tester.test(model=fw, datamodule=datamodule)\n    pd.DataFrame(results).to_csv(res_path / "res.csv", index=False)\n    r = results[0]\n    info = {\n        "tag": config.tag, "dataset": config.data.dataset, "seed": int(config.seed), "epochs": total, "labelled": n_lab,\n        "lambda_u": float(config.lambda_u), "tau": float(config.tau), "cutmix_p": float(config.cutmix_p),\n        "F1": r["F1"], "Precision": r["Precision"], "Recall": r["Recall"], "cIoU": r["cIoU"],\n        "train_seconds": round(train_seconds), "resumes": resumes, "peak_gpu_gb": round(peak_gb, 2), "res_path": str(res_path),\n    }\n    (res_path / "run_info.json").write_text(json.dumps(info, indent=1))\n    log("RESULT " + json.dumps(info))\n    if config.results_csv:\n        cols = ["tag", "dataset", "seed", "epochs", "labelled", "lambda_u", "tau", "cutmix_p", "F1", "Precision", "Recall", "cIoU", "train_seconds", "resumes", "peak_gpu_gb"]\n        p = Path(config.results_csv)\n        new = not p.exists()\n        with p.open("a", encoding="utf-8") as f:\n            if new:\n                f.write(",".join(cols) + "\\n")\n            f.write(",".join(str(info[c]) for c in cols) + "\\n")\n    if sd is not None:\n        (sd / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))\n        if (sd / "state.ckpt").exists():\n            (sd / "state.ckpt").unlink()\n\n\nif __name__ == "__main__":\n    main()')
print('Writing', '/content/work/BTC-change-detection/semi_train.py', flush=True)

import os; os.makedirs(os.path.dirname('/content/work/BTC-change-detection/unimatch_train.py'), exist_ok=True)
open('/content/work/BTC-change-detection/unimatch_train.py', 'w').write('"""Hypothesis B, step 2d: UniMatch-style semi-supervised training on top of BTC.\n\nRuns through semi_train.py (unchanged, imported) and only replaces the training step and the unlabelled dataset:\n\n  * dual strong views: two independent strong augmentations of each unlabelled pair (colour jitter / grayscale / blur,\n    drawn independently for the two dates), each with its own CutMix box (partner = next sample in the batch);\n  * feature perturbation: the difference features of the weak view (output of BTC\'s difference module, i.e. the\n    decoder input) go through channel dropout (Dropout2d, p = 0.5) and are decoded again;\n  * pseudo-label = weak-view prediction (train mode, no gradient), confidence max(p, 1 - p) >= tau;\n  * loss = supervised dice (as in BTC) + lambda_u * (0.5 * L_fp + 0.25 * L_s1 + 0.25 * L_s2), each L a confidence-masked\n    binary cross-entropy averaged over all pixels. UniMatch additionally divides the whole loss by 2; with AdamW this\n    overall scale has almost no effect and is left out so that the supervised term is weighted exactly as in the\n    supervised and FixMatch runs.\n  * The supervised path (lambda_u = 0), pause / resume, testing and the results file are those of semi_train.py.\n"""\nimport time\n\nimport numpy as np\nimport torch\nimport torch.nn.functional as F\nfrom PIL import Image\n\nimport semi_train as S\n\nFP_P = 0.5  # UniMatch default\n\n\ndef _map(x, fn):\n    if isinstance(x, dict):\n        return {k: _map(v, fn) for k, v in x.items()}\n    if isinstance(x, (list, tuple)):\n        return type(x)(_map(v, fn) for v in x)\n    if torch.is_tensor(x):\n        return fn(x)\n    return x\n\n\nclass UnlabeledPairs2(S.UnlabeledPairs):\n    """Weak view + two independent strong views of each pair."""\n\n    def __getitem__(self, i):\n        f = self.files[i]\n        a = np.array(Image.open(self.root / "A" / f).convert("RGB"))\n        b = np.array(Image.open(self.root / "B" / f).convert("RGB"))\n        g = self.geo(image=a, imageB=b)\n        wa, wb = g["image"], g["imageB"]\n        out = {"wA": self.fin(image=wa)["image"], "wB": self.fin(image=wb)["image"]}\n        for k in ("", "2"):\n            out[f"s{k}A"] = self.fin(image=self.strong(image=wa)["image"])["image"]\n            out[f"s{k}B"] = self.fin(image=self.strong(image=wb)["image"])["image"]\n        return out\n\n\nclass UniMatchFramework(S.SemiFramework):\n    def _feats(self, batch):\n        x = torch.cat([batch["imageA"], batch["imageB"]], dim=0)\n        if self.in_proc:\n            x = self.in_proc(x)\n        x = self.enc(x)\n        if self.pre_diff:\n            x = self.pre_diff(x)\n        if self.diff:\n            x = self.diff(x)\n        return x\n\n    def _head(self, x):\n        x = self.dec(x)\n        if self.out_proc:\n            x = self.out_proc(x)\n        assert not isinstance(x, tuple), "auxiliary head is not supported"\n        return x\n\n    def on_train_start(self):\n        if not getattr(self, "_um_logged", False):\n            S.log(f"UniMatch mode: weak + 2 strong views + feature perturbation (Dropout2d p={FP_P}); "\n                  f"unlabelled loss = lambda_u * (0.5 fp + 0.25 s1 + 0.25 s2), tau={self.semi[\'tau\']}")\n            self._um_logged = True\n        super().on_train_start()\n\n    def _masked_bce(self, logits, pl, keep):\n        return (F.binary_cross_entropy_with_logits(logits.float(), pl, reduction="none") * keep).sum() / keep.numel()\n\n    def training_step(self, batch, *args, **kwargs):\n        opt = self.optimizers()\n        opt.zero_grad()\n\n        x = self.forward(batch)\n        assert not isinstance(x, tuple)\n        loss_s, _ = self.criterion(x, batch["label"])\n        self.manual_backward(loss_s)\n        self._add(loss_s=loss_s.detach())\n        total = loss_s.detach()\n\n        lam = self.semi["lambda_u"]\n        if lam > 0:\n            u = self._next_unl()\n            tau = self.semi["tau"]\n            # weak view: features with gradient (for the perturbed branch), pseudo-label without gradient\n            f = self._feats({"imageA": u["wA"], "imageB": u["wB"]})\n            with torch.no_grad():\n                p_w = torch.sigmoid(self._head(_map(f, lambda t: t.detach())).float())\n                pl = (p_w > 0.5).float()\n                conf = torch.maximum(p_w, 1 - p_w)\n            keep_w = (conf >= tau).float()\n            x_fp = self._head(_map(f, lambda t: F.dropout2d(t, FP_P, training=True)))\n            l_fp = self._masked_bce(x_fp, pl, keep_w)\n            self.manual_backward(lam * 0.5 * l_fp)\n            del f, x_fp\n\n            ls = []\n            for kA, kB in (("sA", "sB"), ("s2A", "s2B")):\n                sA, sB, pli, confi = u[kA], u[kB], pl, conf\n                if self.semi["cutmix_p"] > 0:\n                    m = S.cutmix_mask(sA.shape[0], sA.shape[-2], sA.shape[-1], self.semi["cutmix_p"], sA.device)\n                    sA = torch.where(m, sA.roll(1, 0), sA)\n                    sB = torch.where(m, sB.roll(1, 0), sB)\n                    pli = torch.where(m, pl.roll(1, 0), pl)\n                    confi = torch.where(m, conf.roll(1, 0), conf)\n                keep = (confi >= tau).float()\n                xs = self.forward({"imageA": sA, "imageB": sB})\n                l = self._masked_bce(xs, pli, keep)\n                self.manual_backward(lam * 0.25 * l)\n                ls.append(l.detach())\n                del xs\n\n            self._add(loss_fp=l_fp.detach(), loss_s1=ls[0], loss_s2=ls[1], keep=keep_w.mean(), pl_pos=pl.mean())\n            total = total + lam * (0.5 * l_fp.detach() + 0.25 * ls[0] + 0.25 * ls[1])\n\n        opt.step()\n        self.log("loss", total, prog_bar=True, logger=True)\n\n\n# semi_train.main looks these names up in its own module at call time\nS.SemiFramework = UniMatchFramework\nS.UnlabeledPairs = UnlabeledPairs2\n\nif __name__ == "__main__":\n    S.main()')
print('Writing', '/content/work/BTC-change-detection/unimatch_train.py', flush=True)

# ---- 5. 数据:WHU-CD 用与本机相同的 whu_build.py 重建,并核对内容清单总哈希与本机一致(PLAN 2026-11-29 16:30 / 17:20)----
WHU_BUILD_SRC = "\"\"\"Rebuild WHU-CD-256 (SemiCD naming) from the official WHU building change detection archive, in BTC's folder format.\n\nUsage: whu_build.py <raw_dir> <out_dir>\n1. From https://gpcv.whu.edu.cn/data/Building%20change%20detection%20dataset_add.zip (5.84 GB) only the six needed members\n   are fetched with HTTP range requests (2012 and 2016 whole images, train and test areas; change label, train and test).\n2. Train and test areas share the top edge and the test area starts 21,242 px right of the train area (from the .tfw\n   files), so they are joined left-right into the full 32,507 x 15,354 image.\n3. Non-overlapping 256-px patches, 126 columns x 59 rows = 7,434, named whucd_00001.png ... row-major from the top-left\n   (the order SemiCD used cannot be checked; its split lists contain exactly 7,434 names whucd_00001 ... whucd_07434).\n4. Split lists from the SemiCD-VL repository (splits/whu); symlinked BTC folders whu_semi{5,10,20,40}, whu_semi5_pilot\n   (test folder = validation split) and full/whu.\n\"\"\"\nimport os\nimport struct\nimport sys\nimport urllib.request\nimport zlib\n\nimport numpy as np\nfrom PIL import Image\n\nImage.MAX_IMAGE_PIXELS = None\nURL = \"https://gpcv.whu.edu.cn/data/Building%20change%20detection%20dataset_add.zip\"\nSIZE = 5838920506\nP = \"Building change detection dataset_add/1. The two-period image data/\"\nMEMBERS = {\n    \"2012_train.tif\": P + \"2012/whole_image/train/image/2012_train.tif\",\n    \"2012_test.tif\": P + \"2012/whole_image/test/image/2012_test.tif\",\n    \"2016_train.tif\": P + \"2016/whole_image/train/image/2016_train.tif\",\n    \"2016_test.tif\": P + \"2016/whole_image/test/image/2016_test.tif\",\n    \"label_train.tif\": P + \"change_label/train/change_label.tif\",\n    \"label_test.tif\": P + \"change_label/test/change_label.tif\",\n}\nOFFSET_X = 21242  # (1564408.5 - 1560160.1) / 0.2\nW_FULL, H_FULL, PS, NCOL, NROW = 32507, 15354, 256, 126, 59\n\n\ndef rng(a, b, tries=8):\n    import time\n    for k in range(tries):\n        try:\n            req = urllib.request.Request(URL, headers={\"Range\": f\"bytes={a}-{b}\", \"User-Agent\": \"Mozilla/5.0\"})\n            with urllib.request.urlopen(req, timeout=120) as r:\n                assert r.status == 206, r.status\n                data = r.read()\n            assert len(data) == b - a + 1, (len(data), b - a + 1)\n            return data\n        except Exception as e:  # network hiccups: retry the same range\n            print(f\"  range {a}-{b} failed ({e}); retry {k + 1}/{tries}\", flush=True)\n            time.sleep(min(60, 5 * 2 ** k))\n    raise RuntimeError(f\"range {a}-{b} failed {tries} times\")\n\n\ndef central_directory():\n    t = rng(SIZE - 65600, SIZE - 1)\n    i = t.rfind(b\"PK\\x06\\x06\")\n    assert i >= 0, \"no zip64 end record\"\n    cdsz, cdoff = struct.unpack_from(\"<QQ\", t, i + 40)\n    cd = rng(cdoff, cdoff + cdsz - 1)\n    ent, i = {}, 0\n    while i + 46 <= len(cd) and cd[i:i + 4] == b\"PK\\x01\\x02\":\n        meth, = struct.unpack_from(\"<H\", cd, i + 10)\n        cs, us, nl, el, cl = struct.unpack_from(\"<IIHHH\", cd, i + 20)\n        lho, = struct.unpack_from(\"<I\", cd, i + 42)\n        name = cd[i + 46:i + 46 + nl].decode(\"utf-8\", \"replace\")\n        p, end = i + 46 + nl, i + 46 + nl + el\n        while p < end:\n            hid, sz = struct.unpack_from(\"<HH\", cd, p)\n            if hid == 1:\n                q = p + 4\n                if us == 0xFFFFFFFF:\n                    us, = struct.unpack_from(\"<Q\", cd, q); q += 8\n                if cs == 0xFFFFFFFF:\n                    cs, = struct.unpack_from(\"<Q\", cd, q); q += 8\n                if lho == 0xFFFFFFFF:\n                    lho, = struct.unpack_from(\"<Q\", cd, q); q += 8\n            p += 4 + sz\n        ent[name] = (meth, cs, us, lho)\n        i += 46 + nl + el + cl\n    return ent\n\n\ndef fetch_member(entry, out_path):\n    meth, cs, us, lho = entry\n    if os.path.exists(out_path) and os.path.getsize(out_path) == us:\n        print(\"have\", out_path, flush=True); return\n    h = rng(lho, lho + 29)\n    fnl, fel = struct.unpack_from(\"<HH\", h, 26)\n    start = lho + 30 + fnl + fel\n    part = out_path + \".part\"\n    have = os.path.getsize(part) if os.path.exists(part) else 0\n    chunk = 64 * 2**20\n    with open(part, \"ab\") as f:\n        while have < cs:\n            b = rng(start + have, start + min(cs, have + chunk) - 1)\n            f.write(b); have += len(b)\n            print(f\"  {os.path.basename(out_path)}: {have / 2**20:.0f} / {cs / 2**20:.0f} MB\", flush=True)\n    if meth == 0:\n        os.replace(part, out_path)\n    else:\n        assert meth == 8, meth\n        d = zlib.decompressobj(-15)\n        with open(part, \"rb\") as fi, open(out_path + \".tmp\", \"wb\") as fo:\n            while True:\n                b = fi.read(chunk)\n                if not b:\n                    break\n                fo.write(d.decompress(b))\n            fo.write(d.flush())\n        os.replace(out_path + \".tmp\", out_path)\n        os.remove(part)\n    assert os.path.getsize(out_path) == us, (out_path, os.path.getsize(out_path), us)\n    print(\"fetched\", out_path, us, flush=True)\n\n\ndef load(path, gray=False):\n    im = Image.open(path)\n    print(os.path.basename(path), im.mode, im.size, flush=True)\n    a = np.array(im.convert(\"L\") if gray else im.convert(\"RGB\"))\n    return a\n\n\ndef main():\n    raw, out = sys.argv[1], sys.argv[2]\n    os.makedirs(raw, exist_ok=True); os.makedirs(out, exist_ok=True)\n    if os.path.exists(os.path.join(out, \".whu_ok\")):\n        print(\"WHU already built\"); return\n    ent = central_directory()\n    for local, member in MEMBERS.items():\n        fetch_member(ent[member], os.path.join(raw, local))\n\n    p256 = os.path.join(raw, \"whu256\")\n    for sub in (\"A\", \"B\", \"label\"):\n        os.makedirs(os.path.join(p256, sub), exist_ok=True)\n    flag = os.path.join(raw, \"whu256.ok\")\n    if not os.path.exists(flag):\n        full = {}\n        for key, gray in ((\"2012\", False), (\"2016\", False), (\"label\", True)):\n            tr = load(os.path.join(raw, f\"{key}_train.tif\"), gray)\n            te = load(os.path.join(raw, f\"{key}_test.tif\"), gray)\n            assert tr.shape[0] == te.shape[0] == H_FULL, (key, tr.shape, te.shape)\n            # the train area is one pixel wider than the offset (21,243 vs 21,242): its last column lies over the\n            # test area's first column. Keep the test area's column so that the full width is 32,507.\n            assert tr.shape[1] >= OFFSET_X and OFFSET_X + te.shape[1] == W_FULL, (key, tr.shape, te.shape)\n            if tr.shape[1] > OFFSET_X:\n                ov = tr[:, OFFSET_X:].astype(np.int16) - te[:, :tr.shape[1] - OFFSET_X].astype(np.int16)\n                print(f\"{key}: overlap {tr.shape[1] - OFFSET_X} column(s), mean |train - test| = {np.abs(ov).mean():.3f}, \"\n                      f\"identical fraction = {(ov == 0).mean():.4f}\", flush=True)\n            full[key] = np.concatenate([tr[:, :OFFSET_X], te], axis=1)\n            assert full[key].shape[:2] == (H_FULL, W_FULL)\n            del tr, te\n        lab = full[\"label\"]\n        print(\"label values:\", np.unique(lab)[:10], flush=True)\n        full[\"label\"] = np.where(lab > 0, 255, 0).astype(np.uint8)\n        k = 0\n        for r in range(NROW):\n            for c in range(NCOL):\n                k += 1\n                ys, xs = r * PS, c * PS\n                name = f\"whucd_{k:05d}.png\"\n                for sub, key in ((\"A\", \"2012\"), (\"B\", \"2016\"), (\"label\", \"label\")):\n                    Image.fromarray(full[key][ys:ys + PS, xs:xs + PS]).save(os.path.join(p256, sub, name))\n        assert k == 7434\n        open(flag, \"w\").close()\n        print(\"cropped 7434 patches\", flush=True)\n\n    LD = os.path.join(raw, \"lists\", \"whu\"); os.makedirs(LD, exist_ok=True)\n    for f in (\"train.txt\", \"val.txt\", \"test.txt\", \"5%25/labeled.txt\", \"10%25/labeled.txt\", \"20%25/labeled.txt\", \"40%25/labeled.txt\"):\n        o = os.path.join(LD, f.replace(\"%25/labeled\", \"_labeled\"))\n        if not (os.path.exists(o) and os.path.getsize(o) > 0):\n            urllib.request.urlretrieve(\"https://raw.githubusercontent.com/likyoo/SemiCD-VL/main/splits/whu/\" + f, o)\n\n    def names(fn):\n        return [l.strip() for l in open(os.path.join(LD, fn)) if l.strip()]\n\n    have = set(os.listdir(os.path.join(p256, \"A\")))\n\n    def build(name, splits):\n        for split, files in splits.items():\n            miss = [f for f in files if f not in have]\n            assert not miss, (name, split, len(miss), miss[:3])\n            for sub in (\"A\", \"B\", \"label\"):\n                d = os.path.join(out, name, split, sub); os.makedirs(d, exist_ok=True)\n                for f in files:\n                    dst = os.path.join(d, f)\n                    if not os.path.lexists(dst):\n                        os.symlink(os.path.join(p256, sub, f), dst)\n        print(\"built\", name, {k: len(v) for k, v in splits.items()}, flush=True)\n\n    val, test, train_all = names(\"val.txt\"), names(\"test.txt\"), names(\"train.txt\")\n    assert len(set(val) | set(test) | set(train_all)) == 7434\n    for r in (5, 10, 20, 40):\n        sup = names(f\"{r}_labeled.txt\"); assert set(sup) <= set(train_all)\n        build(f\"whu_semi{r}\", {\"train\": sup, \"val\": val, \"test\": test})\n        if r == 5:\n            build(\"whu_semi5_pilot\", {\"train\": sup, \"val\": val, \"test\": val})\n    build(os.path.join(\"full\", \"whu\"), {\"train\": train_all, \"val\": val, \"test\": test})\n\n    def change_frac(files):\n        return float(np.mean([np.array(Image.open(os.path.join(p256, \"label\", f))).mean() / 255 for f in files]))\n    print({k: round(change_frac(v), 4) for k, v in ((\"train\", train_all), (\"val\", val), (\"test\", test))}, \"<- changed-pixel fraction\", flush=True)\n    print(\"counts:\", {k: len(names(f\"{k}.txt\")) for k in (\"train\", \"val\", \"test\")},\n          {r: len(names(f\"{r}_labeled.txt\")) for r in (5, 10, 20, 40)}, flush=True)\n    open(os.path.join(out, \".whu_ok\"), \"w\").close()\n\n\nif __name__ == \"__main__\":\n    main()\n"
WHU_MANIFEST_SRC = "\"\"\"Content manifest of a WHU-CD build (whu_build.py), to check that two builds are identical.\n\nUsage: whu_manifest.py <raw_dir> <out_dir> <manifest.csv>\nRows (kind,name,value): one per patch with the SHA-256 of its DECODED pixels (dtype, shape and bytes; independent of\nPNG compression settings), one per split list file (SHA-256 of its text), one per BTC folder (number of entries and\nSHA-256 of the sorted file names), and a final 'all' row = SHA-256 over all preceding rows.\n\"\"\"\nimport hashlib\nimport os\nimport sys\n\nimport numpy as np\nfrom PIL import Image\n\nraw, out, dst = sys.argv[1], sys.argv[2], sys.argv[3]\nrows = []\np256 = os.path.join(raw, \"whu256\")\nfor sub in (\"A\", \"B\", \"label\"):\n    for f in sorted(os.listdir(os.path.join(p256, sub))):\n        a = np.array(Image.open(os.path.join(p256, sub, f)))\n        h = hashlib.sha256(f\"{a.dtype}|{a.shape}|\".encode() + a.tobytes()).hexdigest()\n        rows.append((\"patch\", f\"{sub}/{f}\", h))\nLD = os.path.join(raw, \"lists\", \"whu\")\nfor f in sorted(os.listdir(LD)):\n    rows.append((\"list\", f, hashlib.sha256(open(os.path.join(LD, f), \"rb\").read().replace(b\"\\r\\n\", b\"\\n\")).hexdigest()))\ndirs = [f\"whu_semi{r}\" for r in (5, 10, 20, 40)] + [\"whu_semi5_pilot\", \"full/whu\"]\nfor d in dirs:\n    for split in (\"train\", \"val\", \"test\"):\n        for sub in (\"A\", \"B\", \"label\"):\n            p = os.path.join(out, d, split, sub)\n            names = sorted(os.listdir(p))\n            rows.append((\"dir\", f\"{d}/{split}/{sub}\", f\"{len(names)}:\" + hashlib.sha256(\"\\n\".join(names).encode()).hexdigest()))\nallh = hashlib.sha256(\"\\n\".join(\",\".join(r) for r in rows).encode()).hexdigest()\nwith open(dst, \"w\") as fo:\n    fo.write(\"kind,name,value\\n\")\n    for r in rows:\n        fo.write(\",\".join(r) + \"\\n\")\n    fo.write(f\"all,all,{allh}\\n\")\nprint(f\"{len(rows)} rows, all = {allh}\", flush=True)\n"
open(WORK + '/whu_build.py', 'w').write(WHU_BUILD_SRC); open(WORK + '/whu_manifest.py', 'w').write(WHU_MANIFEST_SRC)
sh([PY, WORK + '/whu_build.py', WORK + '/whu_raw', OUT])
sh([PY, WORK + '/whu_manifest.py', WORK + '/whu_raw', OUT, WORK + '/whu_manifest.csv'])
WHU_ALL = '29ba9cfb22d831040dc858f95f4482ba506f04a9425c9a7ae94e31f63c5752c6'   # local build (whu/logs/whu_manifest_local.csv)
got = open(WORK + '/whu_manifest.csv').read().strip().splitlines()[-1].split(',')[-1]
print('WHU manifest', got, 'expected', WHU_ALL, flush=True)
if got != WHU_ALL:
    set_status('FAIL', tag='whu-manifest-mismatch'); raise SystemExit('WHU build differs from the local build')

# ---- 6. 两项环境核对:已于 2026-11-20 在 Colab A100 上做过(见 PLAN_CN.md),命令行版不重做 ----
print('checks skipped (done on Colab A100 on 2026-11-20, see PLAN_CN.md)')


# ---- 7. 训练队列(可随时中断;再次「全部运行」即续跑)----
QUEUES = {
"val": """
# 验证集调参(5% 标注;levir_semi5_pilot 的 "test" 文件夹是验证集)。全部用种子 43,在同一台机器上相互比较。
# TAG DATASET SEED ITERATIONS LAMBDA_U TAU CUTMIX_P
val_sup_s43     levir_semi5_pilot 43 6000 0   0.95 0.5
val_fm_t95_s43  levir_semi5_pilot 43 6000 1.0 0.95 0.5
val_fm_nc_s43   levir_semi5_pilot 43 6000 1.0 0.95 0
val_fm_t99_s43  levir_semi5_pilot 43 6000 1.0 0.99 0.5
val_fm_l05_s43  levir_semi5_pilot 43 6000 0.5 0.95 0.5
val_fm_l20_s43  levir_semi5_pilot 43 6000 2.0 0.95 0.5
""",
"final": """
# 最终评测(2026-11-21 写定,见 PLAN_CN.md):LEVIR-CD 5/10/20/40% x 种子 42/43/44,测试集,最后一轮模型。
# 每个(种子, 比例)先跑纯监督(lambda_u 0),再跑半监督(lambda_u 1, tau 0.99, CutMix 0.5),同机同脚本配对。
# TAG DATASET SEED ITERATIONS LAMBDA_U TAU CUTMIX_P
fin_sup_r5_s42  levir_semi5 42 6000 0   0.99 0.5
fin_fm_r5_s42   levir_semi5 42 6000 1.0 0.99 0.5
fin_sup_r10_s42  levir_semi10 42 6000 0   0.99 0.5
fin_fm_r10_s42   levir_semi10 42 6000 1.0 0.99 0.5
fin_sup_r20_s42  levir_semi20 42 6000 0   0.99 0.5
fin_fm_r20_s42   levir_semi20 42 6000 1.0 0.99 0.5
fin_sup_r40_s42  levir_semi40 42 6000 0   0.99 0.5
fin_fm_r40_s42   levir_semi40 42 6000 1.0 0.99 0.5
fin_sup_r5_s43  levir_semi5 43 6000 0   0.99 0.5
fin_fm_r5_s43   levir_semi5 43 6000 1.0 0.99 0.5
fin_sup_r10_s43  levir_semi10 43 6000 0   0.99 0.5
fin_fm_r10_s43   levir_semi10 43 6000 1.0 0.99 0.5
fin_sup_r20_s43  levir_semi20 43 6000 0   0.99 0.5
fin_fm_r20_s43   levir_semi20 43 6000 1.0 0.99 0.5
fin_sup_r40_s43  levir_semi40 43 6000 0   0.99 0.5
fin_fm_r40_s43   levir_semi40 43 6000 1.0 0.99 0.5
fin_sup_r5_s44  levir_semi5 44 6000 0   0.99 0.5
fin_fm_r5_s44   levir_semi5 44 6000 1.0 0.99 0.5
fin_sup_r10_s44  levir_semi10 44 6000 0   0.99 0.5
fin_fm_r10_s44   levir_semi10 44 6000 1.0 0.99 0.5
fin_sup_r20_s44  levir_semi20 44 6000 0   0.99 0.5
fin_fm_r20_s44   levir_semi20 44 6000 1.0 0.99 0.5
fin_sup_r40_s44  levir_semi40 44 6000 0   0.99 0.5
fin_fm_r40_s44   levir_semi40 44 6000 1.0 0.99 0.5
""",
"r50_40": """
# ResNet-50, 40% labels (2026-11-24, see PLAN_CN.md): per seed supervised, FixMatch (tau 0.99) and UniMatch (tau 0.95),
# same machine and same scripts; 6000 iterations (68 epochs), last-epoch model, TEST split, run once.
# TAG DATASET SEED ITERATIONS LAMBDA_U TAU CUTMIX_P SCRIPT BACKBONE
r50_sup_r40_s42  levir_semi40 42 6000 0   0.99 0.5 semi_train.py     r50
r50_fm_r40_s42   levir_semi40 42 6000 1.0 0.99 0.5 semi_train.py     r50
r50_um_r40_s42   levir_semi40 42 6000 1.0 0.95 0.5 unimatch_train.py r50
r50_sup_r40_s43  levir_semi40 43 6000 0   0.99 0.5 semi_train.py     r50
r50_fm_r40_s43   levir_semi40 43 6000 1.0 0.99 0.5 semi_train.py     r50
r50_um_r40_s43   levir_semi40 43 6000 1.0 0.95 0.5 unimatch_train.py r50
r50_sup_r40_s44  levir_semi40 44 6000 0   0.99 0.5 semi_train.py     r50
r50_fm_r40_s44   levir_semi40 44 6000 1.0 0.99 0.5 semi_train.py     r50
r50_um_r40_s44   levir_semi40 44 6000 1.0 0.95 0.5 unimatch_train.py r50
""",
"r50_20": """
# ResNet-50, 20% labels (2026-11-25, see PLAN_CN.md): per seed supervised, FixMatch (tau 0.99) and UniMatch (tau 0.95),
# same machine and same scripts; 6000 iterations (134 epochs), last-epoch model, TEST split, run once.
# TAG DATASET SEED ITERATIONS LAMBDA_U TAU CUTMIX_P SCRIPT BACKBONE
r50_sup_r20_s42  levir_semi20 42 6000 0   0.99 0.5 semi_train.py     r50
r50_fm_r20_s42  levir_semi20 42 6000 1.0 0.99 0.5 semi_train.py     r50
r50_um_r20_s42  levir_semi20 42 6000 1.0 0.95 0.5 unimatch_train.py r50
r50_sup_r20_s43  levir_semi20 43 6000 0   0.99 0.5 semi_train.py     r50
r50_fm_r20_s43  levir_semi20 43 6000 1.0 0.99 0.5 semi_train.py     r50
r50_um_r20_s43  levir_semi20 43 6000 1.0 0.95 0.5 unimatch_train.py r50
r50_sup_r20_s44  levir_semi20 44 6000 0   0.99 0.5 semi_train.py     r50
r50_fm_r20_s44  levir_semi20 44 6000 1.0 0.99 0.5 semi_train.py     r50
r50_um_r20_s44  levir_semi20 44 6000 1.0 0.95 0.5 unimatch_train.py r50
""",
"whu_r50_r10a": """
# WHU-CD, ResNet-50 (2026-11-29, PLAN_CN.md 17:20): per seed supervised, FixMatch (tau 0.99), UniMatch (tau 0.95), same session and card;
# 6000-iteration epoch rule, last-epoch model, TEST split, run once.
# TAG DATASET SEED ITERATIONS LAMBDA_U TAU CUTMIX_P SCRIPT BACKBONE
whu_r50_sup_r10_s42  whu_semi10 42 6000 0   0.99 0.5 semi_train.py     r50
whu_r50_fm_r10_s42   whu_semi10 42 6000 1.0 0.99 0.5 semi_train.py     r50
whu_r50_um_r10_s42   whu_semi10 42 6000 1.0 0.95 0.5 unimatch_train.py r50
whu_r50_sup_r10_s43  whu_semi10 43 6000 0   0.99 0.5 semi_train.py     r50
whu_r50_fm_r10_s43   whu_semi10 43 6000 1.0 0.99 0.5 semi_train.py     r50
whu_r50_um_r10_s43   whu_semi10 43 6000 1.0 0.95 0.5 unimatch_train.py r50
""",
"whu_r50_r20a": """
# WHU-CD, ResNet-50 (2026-11-29, PLAN_CN.md 17:20): per seed supervised, FixMatch (tau 0.99), UniMatch (tau 0.95), same session and card;
# 6000-iteration epoch rule, last-epoch model, TEST split, run once.
# TAG DATASET SEED ITERATIONS LAMBDA_U TAU CUTMIX_P SCRIPT BACKBONE
whu_r50_sup_r20_s42  whu_semi20 42 6000 0   0.99 0.5 semi_train.py     r50
whu_r50_fm_r20_s42   whu_semi20 42 6000 1.0 0.99 0.5 semi_train.py     r50
whu_r50_um_r20_s42   whu_semi20 42 6000 1.0 0.95 0.5 unimatch_train.py r50
whu_r50_sup_r20_s43  whu_semi20 43 6000 0   0.99 0.5 semi_train.py     r50
whu_r50_fm_r20_s43   whu_semi20 43 6000 1.0 0.99 0.5 semi_train.py     r50
whu_r50_um_r20_s43   whu_semi20 43 6000 1.0 0.95 0.5 unimatch_train.py r50
""",
"whu_r50_r40a": """
# WHU-CD, ResNet-50 (2026-11-29, PLAN_CN.md 17:20): per seed supervised, FixMatch (tau 0.99), UniMatch (tau 0.95), same session and card;
# 6000-iteration epoch rule, last-epoch model, TEST split, run once.
# TAG DATASET SEED ITERATIONS LAMBDA_U TAU CUTMIX_P SCRIPT BACKBONE
whu_r50_sup_r40_s42  whu_semi40 42 6000 0   0.99 0.5 semi_train.py     r50
whu_r50_fm_r40_s42   whu_semi40 42 6000 1.0 0.99 0.5 semi_train.py     r50
whu_r50_um_r40_s42   whu_semi40 42 6000 1.0 0.95 0.5 unimatch_train.py r50
whu_r50_sup_r40_s43  whu_semi40 43 6000 0   0.99 0.5 semi_train.py     r50
whu_r50_fm_r40_s43   whu_semi40 43 6000 1.0 0.99 0.5 semi_train.py     r50
whu_r50_um_r40_s43   whu_semi40 43 6000 1.0 0.95 0.5 unimatch_train.py r50
""",
"whu_r50_b1": """
# WHU-CD, ResNet-50 (2026-11-29, PLAN_CN.md 17:20): per seed supervised, FixMatch (tau 0.99), UniMatch (tau 0.95), same session and card;
# 6000-iteration epoch rule, last-epoch model, TEST split, run once.
# TAG DATASET SEED ITERATIONS LAMBDA_U TAU CUTMIX_P SCRIPT BACKBONE
whu_r50_sup_r10_s44  whu_semi10 44 6000 0   0.99 0.5 semi_train.py     r50
whu_r50_fm_r10_s44   whu_semi10 44 6000 1.0 0.99 0.5 semi_train.py     r50
whu_r50_um_r10_s44   whu_semi10 44 6000 1.0 0.95 0.5 unimatch_train.py r50
whu_r50_sup_r20_s44  whu_semi20 44 6000 0   0.99 0.5 semi_train.py     r50
whu_r50_fm_r20_s44   whu_semi20 44 6000 1.0 0.99 0.5 semi_train.py     r50
whu_r50_um_r20_s44   whu_semi20 44 6000 1.0 0.95 0.5 unimatch_train.py r50
""",
"whu_r50_b2": """
# WHU-CD, ResNet-50 (2026-11-29, PLAN_CN.md 17:20): per seed supervised, FixMatch (tau 0.99), UniMatch (tau 0.95), same session and card;
# 6000-iteration epoch rule, last-epoch model, TEST split, run once.
# TAG DATASET SEED ITERATIONS LAMBDA_U TAU CUTMIX_P SCRIPT BACKBONE
whu_r50_sup_r40_s44  whu_semi40 44 6000 0   0.99 0.5 semi_train.py     r50
whu_r50_fm_r40_s44   whu_semi40 44 6000 1.0 0.99 0.5 semi_train.py     r50
whu_r50_um_r40_s44   whu_semi40 44 6000 1.0 0.95 0.5 unimatch_train.py r50
""",
}
RES = f'{DRIVE}/results_{QUEUE_NAME}.csv'

def done_tags():
    if not os.path.exists(RES): return set()
    return {l.split(',')[0] for l in open(RES).read().splitlines()[1:] if l.strip()}

def mkcfg_semi(ds, iters, backbone='swin'):
    n = len(os.listdir(f'{OUT}/{ds}/train/A'))
    ipe_ceil, ipe = (n + 31) // 32, n // 32
    ep = (iters + ipe_ceil - 1) // ipe_ceil          # same epoch rule as step 1 (500 / 261 / 134 / 68 for 6000 iterations)
    k = max(1, 600 // ipe)
    t = open(f'{BTC}/configs/exp/BTC-T.yaml').read()
    t = re.sub(r'^([ \t]*dataset:[ \t]*).*$', lambda m: f'{m.group(1)}"{ds}"\n  use_hf: False\n  data_path: "{OUT}"', t, count=1, flags=re.M)
    t = re.sub(r'^([ \t]*epochs:[ \t]*)\d+', lambda m: f'{m.group(1)}{ep}', t, count=1, flags=re.M)
    t = re.sub(r'^(vis_path:[ \t]*)True', lambda m: f'{m.group(1)}False', t, count=1, flags=re.M)
    if backbone == 'r50':
        t = re.sub(r'^config_tag:[ \t]*BTC-T', 'config_tag: BTC-R50', t, count=1, flags=re.M)
        t = re.sub(r'^([ \t]*model_name:[ \t]*).*$', lambda m: f'{m.group(1)}microsoft/resnet-50', t, count=1, flags=re.M)
        assert 'microsoft/resnet-50' in t and 'config_tag: BTC-R50' in t
    cfg = f'configs/exp/semi2_{backbone}_{ds}_{iters}.yaml'
    open(f'{BTC}/{cfg}', 'w').write(t)
    return cfg, ep, ipe, k

def save_pause_state(tag):
    src = f'{STATE}/{tag}'
    if not os.path.exists(f'{src}/state.ckpt'): return False
    dst = f'{DRIVE}/pause_state/{tag}'; os.makedirs(dst, exist_ok=True)
    for f in ('state.ckpt', 'resumes.txt', 'heartbeat.json'):
        if os.path.exists(f'{src}/{f}'): shutil.copyfile(f'{src}/{f}', f'{dst}/{f}')
    return True

def restore_pause_state(tag):
    src = f'{DRIVE}/pause_state/{tag}'
    if os.path.exists(f'{src}/state.ckpt') and not os.path.exists(f'{STATE}/{tag}/state.ckpt'):
        os.makedirs(f'{STATE}/{tag}', exist_ok=True)
        for f in os.listdir(src): shutil.copyfile(f'{src}/{f}', f'{STATE}/{tag}/{f}')
        print(f'restored the paused state of {tag} from Drive')
    if os.path.exists(src): shutil.rmtree(src)

def release():
    print('queue finished; run_job.sh on the local machine downloads the results and stops the session', flush=True)

lines = [l.split() for l in QUEUES[QUEUE_NAME].splitlines() if l.strip() and not l.strip().startswith('#')]
print(f'queue {QUEUE_NAME}: {len(lines)} runs, {len(done_tags() & {l[0] for l in lines})} already done')
current, proc = None, None
try:
    for fields in lines:
        tag, ds, seed, iters, lam, tau, cut = fields[:7]
        script = fields[7] if len(fields) > 7 else 'semi_train.py'
        backbone = fields[8] if len(fields) > 8 else 'swin'
        if tag in done_tags(): print('skip', tag, '(done)'); continue
        current = tag
        restore_pause_state(tag)
        cfg, ep, ipe, k = mkcfg_semi(ds, int(iters), backbone)
        print(f"---- {time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())} UTC {tag}: {ds}, seed {seed}, {ep} epochs x {ipe} iterations, lambda_u {lam}, tau {tau}, cutmix {cut}, {script}, {backbone}", flush=True)
        set_status('RUNNING', tag=tag)
        cmd = [PY, '-u', script, '--config', cfg, '--seed', seed, '--tag', tag, '--unl_root', f'{OUT}/full/whu/train',
               '--lambda_u', lam, '--tau', tau, '--cutmix_p', cut, '--state_dir', f'{STATE}/{tag}', '--state_every', str(k),
               '--log_every', '10', '--results_csv', RES]
        proc = subprocess.Popen(cmd, cwd=BTC, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        last = 0
        with open(f'{DRIVE}/logs/{tag}.log', 'a') as lf:
            for line in proc.stdout:
                lf.write(line)
                if line.startswith('[semi'):
                    print(line.rstrip(), flush=True)
                    if time.time() - last > 120:
                        lf.flush(); set_status('RUNNING', tag=tag, last=line.strip()[:160]); last = time.time()
        rc = proc.wait(); proc = None
        if rc != 0 or tag not in done_tags():
            set_status('FAIL', tag=tag, rc=rc)
            print(subprocess.run(f'tail -30 "{DRIVE}/logs/{tag}.log"', shell=True, capture_output=True, text=True).stdout)
            raise RuntimeError(f'{tag} failed with exit code {rc}; see {DRIVE}/logs/{tag}.log')
        current = None
    set_status('DONE')
    print('==== queue done ===='); print(open(RES).read())
    if RELEASE_WHEN_DONE: release()
except KeyboardInterrupt:
    if proc is not None:
        proc.terminate()
        try: proc.wait(timeout=30)
        except Exception: proc.kill()
    saved = save_pause_state(current) if current else False
    set_status('PAUSED', tag=current, state_saved=bool(saved))
    print(f'已暂停。{current} 的存档' + ('已复制到 Drive,下次「全部运行」会从存档接着跑。' if saved else '还没有产生(不到 10 分钟),下次从头跑这一次。'))
    if RELEASE_ON_PAUSE: release()
