# EgoLanesLite End-to-End Guide

This document covers the full workflow for the lite lane model:

1. Repository setup
2. LabelMe -> CurveLanes conversion
3. CurveLanes post-processing for training
4. Training with `EgoLanesLite.yaml`
5. Model export (ONNX / TorchScript) and evaluation
6. Standalone inference on images or video

## Dataset and the best model

- Dataset:
  `TODO/path/to/complete_raw/`
  Has the dataset saved in sessions from the video recordings.

- PyTorch model:
  `TODO/path/to/checkpoints/best.pth`
- TorchScript model:
  `TODO/path/to/checkpoints/best_torchscript.pt`

---

## 1) Repository Setup

### 1.1 Clone

```bash
git clone git@github.com:deepak046/autoware_vision_pilot.git autoware_vision_pilot
cd autoware_vision_pilot
```

### 1.2 Python environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r Models/requirements.txt
```

If using GPU inference/training, verify CUDA-visible torch:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

---

## 2) Convert Raw LabelMe Sessions to CurveLanes Format

Use `Models/data_parsing/lite_models/curvelanes/convert_labelme_to_curvelanes.py`.

### 2.1 Expected raw input

Raw recording sessions (anywhere under the raw dataset root, nested folders are fine) contain:

- `images/` (or `rot_images/`, which is preferred when present)
- `Annotations/` (LabelMe JSONs)

The converter reads sessions with `images/` + `labels/`, so first copy the raw sessions into that
layout. This also drops images that have no annotation JSON:

```bash
python Models/data_parsing/lite_models/curvelanes/copy_session_folders.py \
  --input-dir /path/to/raw_sessions \
  --output-dir /path/to/labelme_sessions
```

Each session under `/path/to/labelme_sessions` then contains `images/` and `labels/`.

### 2.2 Output format

The converter creates:

```text
<output_dir>/
  train/
    images/
    labels/        # *.lines.json
    train.txt
  valid/
    images/
    labels/
    valid.txt
  test/
    images/
    labels/
    test.txt
```

### 2.3 Recommended command (8-class)

```bash
python Models/data_parsing/lite_models/curvelanes/convert_labelme_to_curvelanes.py \
  --input-dir /path/to/labelme_sessions \
  --output-dir /path/to/CurveLanes \
  --class-mode 8 \
  --split-mode session \
  --train-ratio 0.8 \
  --valid-ratio 0.1 \
  --seed 42 \
  --num-lanes 6 \
  --lane-width 16 \
  --include-stop-lines
```

### 2.4 Important options

- `--input-dir`: the output of `copy_session_folders.py` (sessions with `images/` + `labels/`).
- `--class-mode {3,8}`: lane taxonomy mode (default `8`; `3` = egoleft/egoright/other_lanes).
- `--split-mode {session,stratified}`:
  - `session` (default, recommended): every session goes whole into one split, so frames of one
    recording never appear in both train and valid/test. Within that constraint, sessions are
    assigned so that each split gets close to `--train-ratio` / `--valid-ratio` / the rest of the
    images *and* of the images containing each lane class (rare classes such as `stop_line` are
    balanced as carefully as common ones). With very few sessions the ratios can only be met roughly.
  - `stratified`: class-balanced split by individual images. Balances classes more exactly, but
    neighbouring frames of one session land in different splits, so validation/test scores are
    optimistic.
  - Both modes drop the same images (missing image, no shapes, fewer than 2 lanes) and print the
    per-class image counts of each split. `<output_dir>/split_summary.json` records the mode, seed,
    ratios, per-split image/class counts and the sessions in each split.
- `--include-stop-lines`: include stop lines (otherwise skipped).

---

## 3) Process CurveLanes for Lite Training

Use `Models/data_parsing/lite_models/curvelanes/process_curvelanes.py`.

This step writes the images, RGB class masks and per-image class metadata that training reads.
Images from the train and valid splits are numbered `000000.jpg`, `000001.jpg`, ... (train first).
`<output_dir>/splits.json` records which split each image came from; training uses it, so the
train/val separation chosen in step 2 (by default whole sessions) carries through to training.
Datasets processed before `splits.json` existed fall back to every 10th frame for validation
(which mixes frames of one session into both splits): re-run this step to use the session split.
Known camera resolutions are resized/cropped by the presets in `SIZE_PRESETS`
(2560x1440, 1280x720 and 1570x660 to 1024x640; GoPro 2704x2028 to 1920x1080; 1920x1080 unchanged);
other sizes are written unchanged.

### 3.1 Command

```bash
python Models/data_parsing/lite_models/curvelanes/process_curvelanes.py \
  --dataset_dir /path/to/CurveLanes \
  --output_dir /path/to/CurveLanes/processed \
  --sampling_step 1
```

Options:

- `--sampling_step s`: keep every s-th image of each split (1 = every image).
- `--early_stopping N`: process at most N images per split (debugging).
- `--no_visualization`: skip the mask-over-image previews.
- `--overwrite`: replace an existing `<output_dir>/CURVELANES/` (the script refuses otherwise).
- `--metadata_only`: only rewrite `annotated_lane_classes.json` (fast, but not enough to train).

### 3.2 Processed output

```text
<output_dir>/
  annotated_lane_classes.json   # "000123.jpg" -> lane classes present (weighted sampler)
  CURVELANES/
    image/000123.jpg
    mask/000123.png             # RGB, one colour per lane class
    visualization/000123.jpg
```

Set `dataset.curvelanes_root` in the training config to `<output_dir>`. Training re-splits these
images itself (every 10th image goes to validation); the converter's `test/` split is not processed.

---

## 4) Configure and Train EgoLanesLite

Main config: `Models/config/EgoLanesLite.yaml`

Main trainer entrypoint: `Models/training/train_ego_lanes_lite.py`

### 4.1 Must-check config fields before training

- `dataset.training_sets` / `dataset.validation_sets`
- `dataset.curvelanes_root`: the `--output_dir` of step 3, e.g. `/path/to/CurveLanes/processed`
- `dataset.augmentations.output_channels` and `network.output_channels` (must match the class mode: 8 or 3)
- `experiment.wandb.enabled`: set to `false` to train without Weights & Biases
  (or keep it `true` and run with `WANDB_MODE=offline`)
- `checkpoint.load_from`: a `last.pth` to resume from (optimizer, scheduler, epoch and best mIoU are restored)
- `dataloader.batch_size`, `num_workers`
- `training.max_epochs`, validation cadence
- `network.model` and backbone/decoder/head settings

### 4.2 Launch training

```bash
python -m Models.training.train_ego_lanes_lite \
  --config Models/config/EgoLanesLite.yaml
```

Checkpoints are written to `<experiment.output_dir>/<experiment.name>/checkpoints/`: `last.pth` after
every validation and `best.pth` whenever the mean mIoU improves.

---

## 5) Export Trained Model

You can export to ONNX or TorchScript for deployment.

### 5.1 ONNX export

Use `Models/exports/convert_pytorch_to_onnx.py`:

```bash
python -m Models.exports.convert_pytorch_to_onnx \
  -n EgoLanesLite \
  -c Models/config/EgoLanesLite.yaml \
  -p /path/to/checkpoints/best.pth \
  -o /path/to/exports/ego_lanes_lite.onnx
```

The export uses ONNX opset 18 with the PyTorch dynamo exporter (needs `onnxscript`, installed by
`Models/requirements.txt`), the same as the exported models under `runs/training/`. ONNX Runtime
1.14+ and TensorRT 8.6+ read opset 18.

### 5.2 TorchScript export

Use `Models/exports/trace_pytorch_model.py`:

```bash
python -m Models.exports.trace_pytorch_model \
  -n EgoLanesLite \
  -c Models/config/EgoLanesLite.yaml \
  -p /path/to/checkpoints/best.pth \
  -o /path/to/exports/ego_lanes_lite.pt
```

### 5.3 Evaluate a checkpoint or exported model

`Models/exports/lite_models/eval_egolaneslite.py` reports loss, mIoU and pixel accuracy on the
validation sets of the training config, with the same transforms and thresholds as validation
during training:

```bash
python -m Models.exports.lite_models.eval_egolaneslite \
  --config Models/config/EgoLanesLite.yaml \
  --checkpoint /path/to/checkpoints/best.pth \
  --out_dir runs/eval/egolaneslite
```

Pass `--onnx /path/to/exports/ego_lanes_lite.onnx` instead of `--checkpoint` to evaluate an
exported model (images are then resized to the ONNX input size). `--datasets` and
`--curvelanes-root` override the config.

---

## 6) Standalone Inference

Inference script:

- `Models/inference/ego_lanes_lite_infer_standalone.py`

Supports:

- ONNX (`.onnx`)
- TorchScript (`.pt`)
- image directory input
- video input
- benchmarking mode

### 6.1 Inference on image directory

```bash
python -m Models.inference.ego_lanes_lite_infer_standalone \
  --model /path/to/exports/ego_lanes_lite.onnx \
  --backend onnx \
  --input_dir /path/to/images \
  --output_dir runs/inference/egolaneslite_images \
  --render lines
```

### 6.2 Inference on video

```bash
python -m Models.inference.ego_lanes_lite_infer_standalone \
  --model /path/to/exports/ego_lanes_lite.pt \
  --backend torchscript \
  --torch_device cuda \
  --input_video /path/to/video.mp4 \
  --output_dir runs/inference/egolaneslite_video \
  --render both \
  --save_lane_lines_json
```

### 6.3 Benchmark model-only latency

```bash
python -m Models.inference.ego_lanes_lite_infer_standalone \
  --model /path/to/exports/ego_lanes_lite.onnx \
  --backend onnx \
  --benchmark_only \
  --benchmark_image /path/to/sample.jpg \
  --benchmark_warmup 5 \
  --benchmark_runs 200
```

---

## 7) Quick Troubleshooting

- `No images found`:
  - Check `--input_dir` path and file extensions (`.png/.jpg/.jpeg`).
- Output size mismatch in inference:
  - The script forces network size from config defaults (`800x416`), then optionally rescales outputs.
- Wrong classes/channels:
  - Ensure `class-mode`, `augmentations.output_channels`, and `network.output_channels` are aligned.
- Poor training convergence:
  - Verify processed dataset integrity (`annotated_lane_classes.json`, masks, split balance) and tune augmentation probabilities.

