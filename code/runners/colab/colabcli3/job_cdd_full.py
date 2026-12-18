# Colab CLI job, queue cdd_full (CDD ResNet-50 100% upper bound, PLAN_CN.md 2026-11-30 19:50); started detached by run_job.sh. Generated from job_r50_20.py: CDD from the uploaded CDD.zip + split check instead of LEVIR, CDD unlabelled pool.

# Generated from the notebook cells; %%writefile cells become plain file writes.

# ---- 1. 配置(命令行版:不挂载 Drive)----
QUEUE_NAME = "cdd_full"            # "val" = 验证集调参队列;"final" = 最终评测队列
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

# ---- 5. 数据:CDD 由本机上传的 CDD.zip(md5 核对)用与本机相同的 cdd_build.py 构建,划分列表须与本机逐字节一致(PLAN 2026-11-30 19:50)----
import hashlib, zipfile
ZIP = '/content/CDD.zip'
for _ in range(240):
    if os.path.exists(ZIP + '.done'): break
    time.sleep(30)
assert os.path.exists(ZIP + '.done'), 'CDD.zip was not uploaded'
h = hashlib.md5()
with open(ZIP, 'rb') as f:
    for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
print('CDD.zip md5', h.hexdigest(), flush=True)
if h.hexdigest() != '3b8960676844e9e8604c51aa6998dfcf':
    set_status('FAIL', tag='cdd-md5'); raise SystemExit('CDD.zip md5 mismatch')
if not os.path.exists(WORK + '/raw_cdd/CDD/Real'):
    zipfile.ZipFile(ZIP).extractall(WORK + '/raw_cdd/CDD')
CDD_BUILD_SRC = "\"\"\"Build CDD (Lebedev et al. 2018, seasonal real subset) in BTC's folder format with semi-supervised label splits.\nPLAN_CN.md 2026-11-30 16:10. Usage: cdd_build.py <unzipped CDD dir> <out_dir (BTC data root)> <splits_dir>\n\n- Official split kept: train 10,000 / val 2,998 / test 3,000 (256 x 256, JPEG). File names repeat across splits, so patches\n  are renamed <split>_<name>.png.\n- Images A / B: decoded JPEG re-saved as PNG (lossless from here on). Labels (OUT, single-channel JPEG): binarised as\n  value > 127 -> 255, else 0; the share of label pixels in the JPEG-artefact band 32..223 is reported.\n- Labelled subsets: one random permutation of the 10,000 training names (numpy default_rng(2026)); 5 / 10 / 20 / 40% =\n  the first 500 / 1,000 / 2,000 / 4,000 names (nested). Lists written to <splits_dir> (published with the paper).\n- BTC folders: cdd_semi{5,10,20,40} (train = labelled subset, val = val, test = test), cdd_semi5_pilot (test folder =\n  validation split) and full/cdd (all 10,000 training patches; unlabelled pool and 100% upper bound). Symlinks to one\n  patch store <out>/../cdd256.\n\"\"\"\nimport os, sys\nimport numpy as np\nfrom PIL import Image\n\nsrc, out, sd = sys.argv[1], sys.argv[2], sys.argv[3]\nbase = os.path.join(src, \"Real\", \"subset\")\nstore = os.path.join(os.path.dirname(os.path.abspath(out)), \"cdd256\")\nif os.path.exists(os.path.join(out, \".cdd_ok\")):\n    print(\"CDD already built\"); sys.exit(0)\nfor sub in (\"A\", \"B\", \"label\"):\n    os.makedirs(os.path.join(store, sub), exist_ok=True)\nnames, band, tot, pos = {}, 0, 0, 0\nfor split in (\"train\", \"val\", \"test\"):\n    fs = sorted(os.listdir(os.path.join(base, split, \"A\")))\n    assert fs == sorted(os.listdir(os.path.join(base, split, \"B\"))) == sorted(os.listdir(os.path.join(base, split, \"OUT\"))), split\n    names[split] = []\n    for f in fs:\n        n = f\"{split}_{os.path.splitext(f)[0]}.png\"\n        for sub, d in ((\"A\", \"A\"), (\"B\", \"B\")):\n            im = Image.open(os.path.join(base, split, d, f)).convert(\"RGB\")\n            assert im.size == (256, 256), (split, f, im.size)\n            im.save(os.path.join(store, sub, n))\n        y = np.array(Image.open(os.path.join(base, split, \"OUT\", f)).convert(\"L\"))\n        band += int(((y >= 32) & (y <= 223)).sum()); tot += y.size\n        yb = np.where(y > 127, 255, 0).astype(np.uint8); pos += int((yb > 0).sum())\n        Image.fromarray(yb).save(os.path.join(store, \"label\", n))\n        names[split].append(n)\n    print(split, len(names[split]), flush=True)\nprint(f\"label pixels in JPEG band 32..223: {band / tot:.5f}; changed-pixel share after binarising: {pos / tot:.4f}\", flush=True)\nos.makedirs(sd, exist_ok=True)\nperm = np.random.default_rng(2026).permutation(len(names[\"train\"]))\ntrain_sorted = names[\"train\"]\norder = [train_sorted[i] for i in perm]\nfor split in (\"train\", \"val\", \"test\"):\n    open(os.path.join(sd, f\"{split}.txt\"), \"w\").write(\"\\n\".join(names[split]) + \"\\n\")\nsubsets = {}\nfor r, k in ((5, 500), (10, 1000), (20, 2000), (40, 4000)):\n    subsets[r] = order[:k]\n    open(os.path.join(sd, f\"{r}_labeled.txt\"), \"w\").write(\"\\n\".join(subsets[r]) + \"\\n\")\nassert set(subsets[5]) < set(subsets[10]) < set(subsets[20]) < set(subsets[40])\n\n\ndef build(name, splits):\n    for split, files in splits.items():\n        for sub in (\"A\", \"B\", \"label\"):\n            d = os.path.join(out, name, split, sub); os.makedirs(d, exist_ok=True)\n            for f in files:\n                dst = os.path.join(d, f)\n                if not os.path.lexists(dst):\n                    os.symlink(os.path.join(store, sub, f), dst)\n    print(\"built\", name, {k: len(v) for k, v in splits.items()}, flush=True)\n\n\nfor r in (5, 10, 20, 40):\n    build(f\"cdd_semi{r}\", {\"train\": subsets[r], \"val\": names[\"val\"], \"test\": names[\"test\"]})\nbuild(\"cdd_semi5_pilot\", {\"train\": subsets[5], \"val\": names[\"val\"], \"test\": names[\"val\"]})\nbuild(os.path.join(\"full\", \"cdd\"), {\"train\": names[\"train\"], \"val\": names[\"val\"], \"test\": names[\"test\"]})\nfor r in (5, 10, 20, 40):\n    fr = np.mean([np.array(Image.open(os.path.join(store, \"label\", f))).mean() / 255 for f in subsets[r]])\n    print(f\"{r}% labelled: changed-pixel share {fr:.4f}\", flush=True)\nopen(os.path.join(out, \".cdd_ok\"), \"w\").close()\nprint(\"done\", flush=True)\n"
open(WORK + '/cdd_build.py', 'w').write(CDD_BUILD_SRC)
sh([PY, WORK + '/cdd_build.py', WORK + '/raw_cdd/CDD', OUT, WORK + '/cdd_splits'])
EXPECT = {"10_labeled.txt": "be5f61ea76e9d6de947bbde7377ab87b0a82a6e7cfac7a15435e4aff1943b59b", "20_labeled.txt": "6efdd79592e166002bf3efa065fd66b931361149e3dd49611c0a7af48dcc9a14", "40_labeled.txt": "e28a136b3c581ce3725d03295c68feb9ea1682eb274a6301ad9a98ac3a88951c", "5_labeled.txt": "a0db347cd61624fb5c11474a230f4c2fd591f61d7fd3573c81784127e3833518", "test.txt": "0191025afddacdf9c861719dd2f23deccf8ef8bc85f5657be2d10127d91dd38a", "train.txt": "c7c70038e6beb774faa433cf34c20989fb22e215b2f5b6bef01d7518637cf1cb", "val.txt": "ef5228842d2c193c25ce8005510bcd1c3014e52e50efe9ff1f705a6e126e9d13"}
got = {f: hashlib.sha256(open(os.path.join(WORK + '/cdd_splits', f), 'rb').read()).hexdigest() for f in EXPECT}
print('CDD split lists identical to the local ones:', got == EXPECT, flush=True)
if got != EXPECT:
    set_status('FAIL', tag='cdd-splits-mismatch'); raise SystemExit('CDD split lists differ from the local build')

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
"cdd_full": """
# CDD, ResNet-50, 100% labels, supervised only (2026-11-30, PLAN_CN.md 19:50): BTC's full-data recipe (100 epochs x 312 iterations),
# upper bound for the CDD label-ratio runs; TEST split, run once.
# TAG DATASET SEED ITERATIONS LAMBDA_U TAU CUTMIX_P SCRIPT BACKBONE
cdd_r50_sup_full_s42  full/cdd 42 31300 0 0.99 0.5 semi_train.py r50
cdd_r50_sup_full_s43  full/cdd 43 31300 0 0.99 0.5 semi_train.py r50
cdd_r50_sup_full_s44  full/cdd 44 31300 0 0.99 0.5 semi_train.py r50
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
    cfg = f'configs/exp/semi2_{backbone}_{ds.replace("/", "_")}_{iters}.yaml'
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
        cmd = [PY, '-u', script, '--config', cfg, '--seed', seed, '--tag', tag, '--unl_root', f'{OUT}/full/cdd/train',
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
