"""DINOv2 encoder for BTC (backbone probe, PLAN_CN.md 2026-12-07).

Copied into BTC's models/modules/ as a NEW file; no BTC file is changed. Design (fixed before any run):
  * backbone: DINOv2 ViT-S/14 from Hugging Face (facebook/dinov2-small), pretrained, fine-tuned with BTC's base lr;
  * input: the 256x256 tile is resized bilinearly to `input_size` (a multiple of 14) inside the encoder, so the data
    pipeline, labels and output size stay exactly as in every other BTC run;
  * features: hidden states after blocks `return_layers` (default 3, 6, 9, 12; patch tokens only, CLS dropped),
    turned into a 4-level pyramid with the standard simple feature pyramid used for ViT + UperNet (BEiT / ViTDet):
    level 1 = 2x transposed conv (+BN+GELU), level 2 = identity, level 3 = 2x max-pool, level 4 = 4x max-pool.
    With input_size 448 the token grid is 32x32, so the levels have strides 4 / 8 / 16 / 32 w.r.t. the 256 tile,
    the same strides as ResNet-50.
"""
import torch
import torch.nn.functional as F
from torch import nn

from models.modules.base import BaseCDEncoder


class DinoV2Pyramid(BaseCDEncoder):
    name = "DINOv2Pyr"

    def __init__(self, model_name: str = "facebook/dinov2-small", return_layers: list = [3, 6, 9, 12],
                 input_size: int = 448, backbone_lr: float | None = None, pretraining: bool = False, train_args: dict | None = None,
                 pretrain_args: dict | None = None, *args, **kwargs):
        super().__init__(return_layers=return_layers, pretraining=pretraining, *args, **kwargs)
        from transformers import Dinov2Model
        assert input_size % 14 == 0, "input_size must be a multiple of the patch size 14"
        self.model_name, self.input_size = model_name, input_size
        self.backbone_lr = backbone_lr   # 12-08 gate: optional lower lr for the DINOv2 weights only (None = as in the 12-07 runs)
        self.backbone = Dinov2Model.from_pretrained(model_name)
        print(f"Using pretrained backbone from {model_name}, input resized to {input_size}")
        c = self.backbone.config.hidden_size
        self.fpn1 = nn.Sequential(nn.ConvTranspose2d(c, c, 2, 2), nn.BatchNorm2d(c), nn.GELU())
        self.fpn2 = nn.Identity()
        self.fpn3 = nn.MaxPool2d(2, 2)
        self.fpn4 = nn.MaxPool2d(4, 4)
        self.channels = [c] * 4
        self.train()

    def forward(self, x, mask=None, unnormed_ly3=False):
        x = F.interpolate(x, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False)
        out = self.backbone(pixel_values=x, output_hidden_states=True)
        g = self.input_size // 14
        feats = []
        for i in self.return_layers:                    # hidden_states[0] = embeddings, [i] = after block i
            h = out.hidden_states[i][:, 1:, :]          # drop CLS
            feats.append(h.transpose(1, 2).reshape(h.shape[0], -1, g, g))
        levels = [self.fpn1(feats[0]), self.fpn2(feats[1]), self.fpn3(feats[2]), self.fpn4(feats[3])]
        return {k: v for k, v in zip(self.return_layers, levels)}

    def get_parameters(self, pretraining: bool) -> list:
        base = self.get_lr_dict()
        if self.backbone_lr is None:
            return [{"params": self.parameters(), **base}]
        new = [p for n, p in self.named_parameters() if not n.startswith("backbone.")]
        return [{"params": self.backbone.parameters(), **base, "lr": self.backbone_lr}, {"params": new, **base}]

    @torch.no_grad()
    def _probe(self):
        was = self.training
        self.eval()
        f = self.forward(torch.rand(1, 3, 256, 256))
        self.train(was)
        return list(f.values())

    def get_out_dims(self) -> list:
        return self.channels

    def get_strides(self) -> list:
        return [256 / f.shape[2] for f in self._probe()]
