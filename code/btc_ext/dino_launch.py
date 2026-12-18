"""Runs BTC's semi_train.py or unimatch_train.py (both unchanged) with the DINOv2 encoder.

BTC's build_encoder only knows HFBackbone and OtherPT; this launcher adds DinoV2Pyramid to it at run time and then
executes the unchanged training script as __main__ with the same command line.
Usage: python dino_launch.py semi_train.py|unimatch_train.py <the usual arguments>
"""
import runpy
import sys

import models.framework as fw
import models.modules as mm
from models.modules.dinov2_pyramid import DinoV2Pyramid

_orig = mm.build_encoder


def build_encoder(config, logger, pretraining):
    if config.encoder.class_path.split(".")[-1] == DinoV2Pyramid.__name__:
        return DinoV2Pyramid(**config.encoder.init_args.as_dict(), pretraining=pretraining)
    return _orig(config, logger, pretraining)


mm.build_encoder = build_encoder
fw.build_encoder = build_encoder
script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
