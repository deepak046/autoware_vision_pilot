# EgoLanesLite Evaluation

`eval_egolaneslite.py` evaluates a trained EgoLanesLite model on lane-detection validation sets
and reports loss, mean IoU, pixel accuracy and per-class IoU. Run it from the repository root.

## With the training config (recommended)

The training YAML defines the network, the validation transforms and the dataset roots, so the
results match the validation step of training:

```bash
python -m Models.exports.lite_models.eval_egolaneslite \
    --config Models/config/EgoLanesLite.yaml \
    --checkpoint /path/to/checkpoints/best.pth \
    --out_dir runs/eval/egolaneslite
```

Evaluate an exported ONNX model instead (validation images are resized to the model's fixed
input size, e.g. 800x416, so numbers can differ slightly from native-resolution validation):

```bash
python -m Models.exports.lite_models.eval_egolaneslite \
    --config Models/config/EgoLanesLite.yaml \
    --onnx /path/to/exports/ego_lanes_lite.onnx
```

## Options

- `--datasets curvelanes tusimple`: datasets to evaluate (default: `dataset.validation_sets`).
- `--curvelanes-root`, `--tusimple-root`: override the dataset roots from the config.
- `--height`, `--width`, `--backbone`, `--output-stride`, `--decoder-channels`, `--head-upsampling`:
  override the config. Without `--config`, the legacy defaults in `helpers.py`
  (`EGOLANESLITE_DEFAULT_CONFIG`, a 3-channel DeepLabV3+) are used.
- `--batch-size` (default: the validation batch size of the training config, `dataloader.batch_size_val` or 4, so the loss matches training validation), `--device` (default `cuda`, falls back to CPU).
- `--viz N`: save N overlay images to `--out_dir` (default `runs/eval/egolanes_lite_eval`).

Predictions use sigmoid > 0.5 per class channel, as in training validation.
