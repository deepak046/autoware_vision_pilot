#!/usr/bin/env python3

import argparse
import copy
from pathlib import Path
import torch
import numpy as np
import cv2

from Models.training.ego_lanes_lite_trainer import EgoLanesLiteTrainer
from Models.data_utils.lite_models.helpers.lanes import validate_lanes
from Models.data_utils.lite_models.helpers.training import load_yaml, set_global_seed
from Models.exports.lite_models.helpers import ensure, EGOLANESLITE_DEFAULT_CONFIG
import onnxruntime as ort


# ============================================================
# ONNX Wrapper
# ============================================================

class ONNXWrapper:
    def __init__(self, onnx_path, device="cuda"):
        providers = ["CUDAExecutionProvider"] if "cuda" in device else ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(onnx_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name

    def eval(self):
        return self

    def __call__(self, x):
        x_np = x.detach().cpu().numpy()
        out = self.session.run(None, {self.input_name: x_np})[0]
        return torch.from_numpy(out).to(x.device)


# ============================================================
# MAIN
# ============================================================

def build_eval_config(args):
    """
    Evaluation config. With --config the training YAML defines the network, the validation
    transforms and the dataset roots (so results match the trainer's validation); without it
    the legacy defaults in helpers.EGOLANESLITE_DEFAULT_CONFIG are used. Explicit CLI flags
    override either.
    """
    if args.config:
        cfg = copy.deepcopy(load_yaml(args.config))
    else:
        cfg = copy.deepcopy(EGOLANESLITE_DEFAULT_CONFIG)

    # Evaluation only: no output dirs, no W&B, no training set, never resume optimizer state.
    exp = cfg.setdefault("experiment", {})
    exp["name"] = "val"
    exp.setdefault("wandb", {})["enabled"] = False
    exp["device"] = args.device
    ds = cfg.setdefault("dataset", {})
    ds["training_sets"] = []
    if args.datasets:
        ds["validation_sets"] = args.datasets
    if not ds.get("validation_sets"):
        raise ValueError("No datasets to evaluate: pass --datasets or set dataset.validation_sets in --config")
    if args.curvelanes_root:
        ds["curvelanes_root"] = args.curvelanes_root
    if args.tusimple_root:
        ds["tusimple_root"] = args.tusimple_root

    rescaling = ds.setdefault("augmentations", {}).setdefault("rescaling", {})
    if args.height is not None:
        rescaling["height"] = args.height
    if args.width is not None:
        rescaling["width"] = args.width

    net = cfg.setdefault("network", {})
    if args.backbone is not None:
        net.setdefault("backbone", {})["type"] = args.backbone
    if args.output_stride is not None:
        net.setdefault("backbone", {})["output_stride"] = args.output_stride
    if args.decoder_channels is not None:
        net.setdefault("decoder", {})["deeplabv3plus_decoder_channels"] = args.decoder_channels
    if args.head_upsampling is not None:
        net.setdefault("head", {})["head_upsampling"] = args.head_upsampling

    if args.batch_size is not None:
        cfg.setdefault("dataloader", {})["batch_size_val"] = args.batch_size
    cfg["checkpoint"] = {"load_from": None, "strict_load": True}
    return cfg


@torch.no_grad()
def main():

    ap = argparse.ArgumentParser("EgoLanes Lite evaluation (checkpoint- or ONNX-based)")

    # Model
    ap.add_argument("--config", "-c", help="training YAML (network, validation transforms, dataset roots)")
    ap.add_argument("--checkpoint", help=".pth checkpoint")
    ap.add_argument("--onnx", help=".onnx model (overrides checkpoint)")

    # Data
    ap.add_argument("--datasets", nargs="+", default=None,
                    help="validation sets (default: dataset.validation_sets from --config)")
    ap.add_argument("--curvelanes-root", default=None, help="override dataset.curvelanes_root")
    ap.add_argument("--tusimple-root", default=None, help="override dataset.tusimple_root")

    # Network overrides (default: from --config, or the legacy defaults without it)
    ap.add_argument("--backbone", default=None)
    ap.add_argument("--output-stride", type=int, default=None)
    ap.add_argument("--decoder-channels", type=int, default=None)
    ap.add_argument("--head-upsampling", type=int, default=None)

    # Resize overrides
    ap.add_argument("--height", type=int, default=None)
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None,
                    help="validation batch size (default: as in training, dataloader.batch_size_val or 4). "
                         "The loss is a mean of batch means with a batch-pooled Dice term, so it only "
                         "matches training validation at the same batch size")

    # Runtime
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out_dir", default="runs/eval/egolanes_lite_eval")
    ap.add_argument("--viz", type=int, default=10)

    args = ap.parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("[INFO] CUDA not available; using CPU")
        args.device = "cpu"
    device = torch.device(args.device)

    # ============================================================
    # Build config
    # ============================================================

    cfg = build_eval_config(args)

    set_global_seed(cfg["experiment"].get("seed", 42))

    # ============================================================
    # Backend selection
    # ============================================================

    if args.onnx:
        print("[INFO] Using ONNX backend")
        model = ONNXWrapper(args.onnx, device=args.device)

        # Exported models have a fixed H x W (only the batch axis is dynamic), so evaluate
        # at that size instead of the native-resolution validation used during training.
        shape = model.session.get_inputs()[0].shape
        if isinstance(shape[2], int) and isinstance(shape[3], int):
            rescaling = cfg["dataset"]["augmentations"]["rescaling"]
            rescaling.update(enabled=True, mode="fixed_resize", height=shape[2], width=shape[3])
            print(f"[INFO] ONNX input is {shape[3]}x{shape[2]}; validation images are resized to it")

        trainer = EgoLanesLiteTrainer(cfg)
        val_loaders = trainer.val_loaders
        loss_fn = trainer.loss_fn

    else:
        if args.checkpoint is None:
            raise ValueError("Either --checkpoint or --onnx must be provided")

        ensure(Path(args.checkpoint), "checkpoint")

        cfg["checkpoint"]["load_from"] = args.checkpoint

        trainer = EgoLanesLiteTrainer(cfg)
        model = trainer.model.to(device).eval()

        val_loaders = trainer.val_loaders
        loss_fn = trainer.loss_fn

    # ============================================================
    # Evaluation
    # ============================================================

    all_totals = []

    for ds_name, loader in val_loaders.items():

        print(f"\n=== Evaluating: {ds_name} ===")

        results, vis_images = validate_lanes(
            model=model,
            dataloader=loader,
            loss_fn=loss_fn,
            device=device,
            dataset_name=ds_name,
            vis_count=args.viz,
            # same decision rule as EgoLanesLiteTrainer validation
            pred_use_sigmoid=True,
            pred_threshold=0.5,
            pred_use_argmax=False,
        )

        print(f"Mean IoU  : {results['mean_iou']:.4f}")
        print(f"Pixel Acc : {results['pixel_acc']:.4f}")
        print(f"Val Loss  : {results['loss']:.4f}")

        all_totals.append(results)

        for i, vis in enumerate(vis_images):
            Path(args.out_dir).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(
                str(Path(args.out_dir) / f"{ds_name}_sample_{i:03d}.png"),
                cv2.cvtColor(vis, cv2.COLOR_RGB2BGR),
            )

    print("\n=== Overall ===")
    print(f"Mean IoU  : {np.nanmean([r['mean_iou'] for r in all_totals]):.4f}")
    print(f"Pixel Acc : {np.nanmean([r['pixel_acc'] for r in all_totals]):.4f}")
    print(f"Val Loss  : {np.nanmean([r['loss'] for r in all_totals]):.4f}")


if __name__ == "__main__":
    main()
