# evals/utils.py
import sys
import numpy as np
from pathlib import Path


def fatal(msg):
    print(f"[ERROR] {msg}")
    sys.exit(1)


def ensure(path, name):
    if not path.exists():
        fatal(f"{name} not found: {path}")




# ============================================================
# EGO LANES DEFAULT SETTINGS
# ============================================================

DATASET_ROOT = Path("TODO/path/to/datasets")  # TODO: set to the directory containing TUSimple/ and Curvelanes/

EGOLANESLITE_DEFAULT_CONFIG = {

    "experiment": {
        "name": "val",
        "wandb": {"enabled": False},
        "seed": 42,
    },

    "dataset": {
        "tusimple_root": str(DATASET_ROOT / "TUSimple"),
        "curvelanes_root": str(DATASET_ROOT / "Curvelanes"),
        "training_sets": [],
        "validation_sets": [],
        "augmentations": {
            "rescaling": {
                "enabled": True,
                "mode": "fixed_resize",
                "height": 320,
                "width": 640,
                "scale_range": [1, 1],
            },
            "normalize": {
                "enabled": True,
                "mean": [0.485, 0.456, 0.406],
                "std": [0.229, 0.224, 0.225],
            },
        },
    },

    "dataloader": {
        "batch_size_val": 1,
        "num_workers": 2,
    },

    "network": {
        "model": "deeplabv3plus",
        "type": "custom",
        "output_channels": 3,
        "backbone": {
            "type": "efficientnet_b1",
            "pretrained": True,
            "encoder_depth": 5,
            "output_stride": 16,
            "load_encoder": False,
            "freeze_encoder": False,
        },
        "decoder": {
            "aspp_dilations": [12, 24, 36],
            "deeplabv3plus_decoder_channels": 64,
        },
        "head": {
            "head_activation": None,
            "head_depth": 1,
            "head_mid_channels": None,
            "head_upsampling": 1,
            "head_kernel_size": 3,
        },
    },

    "checkpoint": {
        "load_from": None,
        "strict_load": True,
    },
}
