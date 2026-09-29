# EgoLanesLite End-to-End Guide

This document covers the full workflow for the lite lane model:

1. Repository setup
2. LabelMe -> CurveLanes conversion
3. CurveLanes post-processing for training
4. Training with `EgoLanesLite.yaml`
5. Model export (ONNX / TorchScript)
6. Standalone inference on images or video

## Dataset and the best model

- Dataset:
  `/home/new_user/Desktop/shared-data/Line/Training/Train_Lane_Detection/Line_Annotations_New/complete_raw/`
  Has the dataset saved in sessions from the video recordings.

- PyTorch model:
  `./autoware_vision_pilot/runs/training/EgoLanesLite_8class/best_complete_unet_8class_fcn_skip_cbam_batch8_sigmoid_0.5_cross/checkpoints/best.pth`
- TorchScript model:
  `./autoware_vision_pilot/runs/training/EgoLanesLite_8class/best_complete_unet_8class_fcn_skip_cbam_batch8_sigmoid_0.5_cross/checkpoints/best_torchscript.pt`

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
pip install -r requirements.txt
```

If using GPU inference/training, verify CUDA-visible torch:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

---

## 2) Convert Raw LabelMe Sessions to CurveLanes Format

Use `Models/data_parsing/lite_models/curvelanes/convert_labelme_to_curvelanes.py`.

### 2.1 Expected raw input

The converter expects session folders under `--input-dir`, where each session contains:

- `images/`
- `Annotations/` (LabelMe JSONs)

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
  --input-dir /path/to/raw_sessions \
  --output-dir /path/to/CurveLanes \
  --class-mode 8 \
  --split-mode stratified \
  --train-ratio 0.8 \
  --valid-ratio 0.1 \
  --seed 42 \
  --num-lanes 6 \
  --lane-width 16 \
  --include-stop-lines
```

### 2.4 Important options

- `--input-dir /home/new_user/Desktop/shared-data/Line/Training/Train_Lane_Detection/Line_Annotations_New/complete_raw/`: Has all the session folders including the GoPRO images.
- `--class-mode {3,8,9}`: lane taxonomy mode.
- `--split-mode {session,stratified}`:
  - `session`: split by full sessions
  - `stratified`: class-balanced split by images
- `--include-stop-lines`: include stop lines (otherwise skipped).

---

## 3) Process CurveLanes for Lite Training

Use `Models/data_parsing/lite_models/curvelanes/process_curvelanes.py`.

This step generates training metadata such as per-image annotated class presence.

### 3.1 Command

```bash
python Models/data_parsing/lite_models/curvelanes/process_curvelanes.py \
  --dataset_dir /path/to/CurveLanes \
  --output_dir /path/to/CurveLanes/processed \
  --sampling_step 1
```

Optional debug args:

- `--samping_step s` where s is the sampling rate (s==1 to read every image in the dataset)
- `--early_stopping N` to limit processed files.

### 3.2 Processed output

At minimum:

```text
<processed_dir>/
  annotated_lane_classes.json
```

Depending on script options/version, additional generated assets can include mask and visualization outputs.

---

## 4) Configure and Train EgoLanesLite

Main config: `Models/config/EgoLanesLite.yaml`

Main trainer entrypoint: `Models/training/train_ego_lanes_lite.py`

### 4.1 Must-check config fields before training

- `dataset.training_sets` / `dataset.validation_sets`
- dataset root paths, e.g. `dataset.curvelanes_root`
- `dataset.augmentations.output_channels` and `network.output_channels` (should match class mode, e.g. 9)
- `dataloader.batch_size`, `num_workers`
- `training.max_epochs`, validation cadence
- `network.model` and backbone/decoder/head settings

### 4.2 Launch training

```bash
python -m Models.training.train_ego_lanes_lite \
  --config Models/config/EgoLanesLite.yaml
```

Checkpoints are written under the run directory configured in `experiment.output_dir`.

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

### 5.2 TorchScript export

Use `Models/exports/trace_pytorch_model.py`:

```bash
python Models/exports/trace_pytorch_model.py \
  -n EgoLanesLite \
  -c Models/config/EgoLanesLite.yaml \
  -p /path/to/checkpoints/best.pth \
  -o /path/to/exports/ego_lanes_lite.pt
```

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
  --model /path/to/ego_lanes_lite.onnx \
  --backend onnx \
  --i /path/to/images \
  --o runs/inference/egolaneslite_images \
  --render lines
```

### 6.2 Inference on video

```bash
python -m Models.inference.ego_lanes_lite_infer_standalone \
  --model /path/to/ego_lanes_lite.pt \
  --backend torchscript \
  --torch_device cuda \
  --v /path/to/video.mp4 \
  --o runs/inference/egolaneslite_video \
  --render both \
  --save_lane_lines_json
```

### 6.3 Benchmark model-only latency

```bash
python -m Models.inference.ego_lanes_lite_infer_standalone \
  --model /path/to/ego_lanes_lite.onnx \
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

