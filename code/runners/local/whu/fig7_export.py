"""Fig. 7 export (PLAN 2026-12-13 13:40): load a finished run's kept last-epoch weights (final.ckpt), predict every
test tile (sigmoid > 0.5, fp32, as BTC's test), check the recomputed test IoU against the run's logged cIoU (< 0.001),
write per-tile TP / FP / FN and binary prediction PNGs. Runs inside the BTC repository, like semi_train.py."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchmetrics import MetricCollection
from torchmetrics.classification import BinaryF1Score, BinaryJaccardIndex, BinaryPrecision, BinaryRecall

import semi_train as S
from configs.config_parser import get_parser
from data.datamodule import CDDataModule


def main():
    parser = get_parser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--method", type=str, required=True)
    parser.add_argument("--expect_ciou", type=float, required=True)
    parser.add_argument("--out", type=str, required=True)
    config = parser.parse_args()
    if config.method == "um":
        import unimatch_train  # noqa: F401  replaces S.SemiFramework as in the training run
    dm = CDDataModule(config, data_path=config.data.data_path, pretrain=False, use_hf=config.data.use_hf,
                      load_in_mem=config.data.load_in_mem)
    fw = S.SemiFramework(
        MetricCollection({"F1": BinaryF1Score(), "Recall": BinaryRecall(), "Precision": BinaryPrecision(), "cIoU": BinaryJaccardIndex()}),
        {"epochs_done": 0, "elapsed": 0.0}, config_namespace=config, config=config.as_dict(), logger=None)
    st = torch.load(config.ckpt, map_location="cpu", weights_only=False)
    assert st["tag"] == config.tag and st["seed"] == int(config.seed), "checkpoint belongs to another run"
    assert st["epochs_done"] == st["total_epochs"] == int(config.train.epochs), "not the last-epoch state"
    fw.load_state_dict(st["model"])  # strict
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fw = fw.to(dev).eval()
    out = Path(config.out)
    pdir = out / f"pred_{config.method}"
    pdir.mkdir(parents=True, exist_ok=True)
    TP = FP = FN = 0
    rows = []
    with torch.no_grad():
        for batch in dm.test_dataloader():
            b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in batch.items()}
            p = fw.predict_step(b)
            pred = (p > 0.5)
            pred = pred.reshape(pred.shape[0], pred.shape[-2], pred.shape[-1])
            gt = (b["label"] > 0.5)
            gt = gt.reshape(gt.shape[0], gt.shape[-2], gt.shape[-1])
            for i, name in enumerate(batch["img_idx"]):
                pr, g = pred[i], gt[i]
                tp = int((pr & g).sum()); fp = int((pr & ~g).sum()); fn = int((~pr & g).sum())
                TP += tp; FP += fp; FN += fn
                u = tp + fp + fn
                rows.append((str(name), float(g.float().mean()), tp, fp, fn, tp / u if u else float("nan")))
                Image.fromarray((pr.cpu().numpy() * 255).astype(np.uint8)).save(pdir / f"{name}.png")
    iou = TP / (TP + FP + FN)
    prec = TP / (TP + FP) if TP + FP else float("nan")
    rec = TP / (TP + FN)
    ok = abs(iou - config.expect_ciou) < 1e-3
    with open(out / f"tiles_{config.method}.csv", "w") as f:
        f.write("tile,gt_frac,tp,fp,fn,iou\n")
        f.writelines(f"{r[0]},{r[1]:.6f},{r[2]},{r[3]},{r[4]},{r[5]:.6f}\n" for r in rows)
    info = {"tag": config.tag, "method": config.method, "n_tiles": len(rows), "iou_recomputed": iou,
            "precision": prec, "recall": rec, "iou_logged": config.expect_ciou, "match": ok}
    (out / f"export_{config.method}.json").write_text(json.dumps(info, indent=1))
    print("EXPORT " + json.dumps(info))
    sys.exit(0 if ok else 3)


if __name__ == "__main__":
    main()
