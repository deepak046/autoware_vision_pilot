# dataloader/CurveLanesDataset.py

import os
import glob
import json
from collections import Counter
from typing import Dict, Iterable, List, Optional, Set, Tuple

import cv2
import numpy as np

from Models.data_utils.lite_models.dataloaders.BaseDataset import BaseDataset


"""
CurveLanes Dataset (processed version).

Expected structure (written by process_curvelanes.py):

<curvelanes_root>/                  (if its name is not "processed", "<root>/processed" is used)
├── annotated_lane_classes.json     (per-image lane classes, used by the weighted sampler)
├── splits.json                     ({"train": [...], "valid": [...]}: train/val assignment from
│                                    the converter, e.g. its session split; see _build_file_list)
└── CURVELANES/
    ├── image/            (*.jpg)
    ├── mask/             (*.png, RGB, one colour per lane class)
    └── visualization/

Each image must have a corresponding mask with the same basename.
Example:
    CURVELANES/image/000123.jpg
    CURVELANES/mask/000123.png
"""

LANE_CLASSES_8 = [
    "continuous_white_line",
    "continuous_yellow_line",
    "dashed_white_line",
    "double_white_lines",
    "double_yellow_lines",
    "curb_line",
    "stop_line",
    "invisible_line",
]
LANE_CLASS_TO_ID_8 = {name: idx for idx, name in enumerate(LANE_CLASSES_8)}

class CurveLanesDataset(BaseDataset):

    def __init__(
        self,
        dataset_root: str,
        aug_cfg: dict = {},
        mode: str = "train",
        data_type: str = "LANE_DETECTION",
        pseudo_labeling: bool = False,
        annotated_lane_classes: Optional[Dict[str, List[str]]] = None,
    ):
        super().__init__(
            dataset_root,
            aug_cfg=aug_cfg,
            mode=mode,
            data_type=data_type,
            pseudo_labeling=pseudo_labeling,
        )

        self.root = dataset_root

        # Force processed version
        if "processed" not in os.path.basename(self.root):
            print(
                "[CurveLanesDataset] WARNING: dataset_root does not point to 'processed/'. "
                "Appending '/processed'."
            )
            self.root = os.path.join(self.root, "processed")

        self.split = mode.lower()   # "train" | "val" | "test"
        self.dataset_name = "Curvelanes"
        self.annotated_lane_classes: Dict[str, List[str]] = {}

        if self.data_type != "LANE_DETECTION":
            raise ValueError(
                f"[CurveLanesDataset] Unsupported data_type: {self.data_type}. "
                "Only 'LANE_DETECTION' is supported."
            )

        # Dict of annotated lane classes within each image
        if annotated_lane_classes is not None:
            self.annotated_lane_classes = annotated_lane_classes
        else:
            meta_path = os.path.join(self.root, "annotated_lane_classes.json")
            if os.path.isfile(meta_path):
                with open(meta_path, "r") as f:
                    self.annotated_lane_classes = json.load(f)

        # ---- Build file list ----
        self.samples = self._build_file_list()

    # ------------------------------------------------------------
    # Build file list 
    # ------------------------------------------------------------
    def _load_split_map(self) -> Optional[Dict[str, str]]:
        """Image file name -> "train" | "valid", from <root>/splits.json (None if absent)."""
        path = os.path.join(self.root, "splits.json")
        if not os.path.isfile(path):
            return None
        with open(path, "r") as f:
            payload = json.load(f)
        split_map = {}
        for split_name, names in payload.items():
            for name in names:
                split_map[name] = split_name
        return split_map

    def _build_file_list(self) -> List[Tuple[str, str]]:
        """
        Build file list for CurveLanes dataset.

        With <root>/splits.json (written by process_curvelanes.py), the converter's assignment
        is used: its "train" images form the train split, its "valid" images the val split.
        With the default --split-mode session no recording session appears in both.

        Without splits.json (datasets processed before it existed), frames are sorted and every
        10th one goes to validation. Neighbouring frames of one session then land in both
        splits, so validation scores are optimistic.

        Validation is capped at MAX_VAL_SAMPLES: taken evenly across the split with splits.json
        (so every validation session stays represented), the first ones without it (as before).

        Returns:
            samples: list[(img_path, gt_path)]
        """
        MAX_VAL_SAMPLES = 2000

        print(
            f"[CurveLanesDataset] Building file list for split='{self.split}', "
            f"data_type='{self.data_type}'"
        )

        image_root = os.path.join(self.root, "CURVELANES", "image")
        mask_root  = os.path.join(self.root, "CURVELANES", "mask")

        if not os.path.isdir(image_root):
            raise FileNotFoundError(f"Missing image directory: {image_root}")
        if not os.path.isdir(mask_root):
            raise FileNotFoundError(f"Missing mask directory: {mask_root}")

        img_files = sorted(glob.glob(os.path.join(image_root, "*.jpg")))
        if len(img_files) == 0:
            raise RuntimeError(f"[CurveLanesDataset] No images found in {image_root}")
        print(f"[CurveLanesDataset] Found {len(img_files)} images total.")

        split_map = self._load_split_map()
        if split_map is None:
            print(
                f"[CurveLanesDataset] WARNING: no splits.json in {self.root}; using every 10th "
                "frame for validation. Re-run process_curvelanes.py to use the converter's split."
            )
        else:
            print("[CurveLanesDataset] Using the converter's train/valid split from splits.json.")
        wanted = "train" if self.split == "train" else "valid"

        samples = []
        unassigned = 0
        for idx, img_path in enumerate(img_files):
            name = os.path.basename(img_path)
            basename = os.path.splitext(name)[0]
            gt_path = os.path.join(mask_root, f"{basename}.png")

            if not os.path.isfile(gt_path):
                print(f"[CurveLanesDataset] WARNING: Missing GT mask for {img_path}")
                continue

            if split_map is None:
                split_name = "valid" if idx % 10 == 0 else "train"
            else:
                split_name = split_map.get(name)
                if split_name is None:
                    unassigned += 1
                    continue

            if split_name == wanted:
                samples.append((img_path, gt_path))

        if unassigned:
            print(f"[CurveLanesDataset] WARNING: {unassigned} image(s) are not in splits.json and were skipped.")

        if self.split != "train" and len(samples) > MAX_VAL_SAMPLES:
            if split_map is None:
                samples = samples[:MAX_VAL_SAMPLES]  # unchanged legacy behaviour
            else:
                keep = np.linspace(0, len(samples) - 1, MAX_VAL_SAMPLES).round().astype(int)
                samples = [samples[i] for i in keep]

        print(
            f"[CurveLanesDataset] Loaded {len(samples)} samples for split='{self.split}'."
        )

        if len(samples) == 0:
            raise RuntimeError(
                f"[CurveLanesDataset] Empty dataset split='{self.split}'. "
                "Check dataset path and split logic."
            )

        return samples

    def _present_class_ids_from_mask(self, mask_path: str) -> Set[int]:
        """Extract present class ids from precomputed per-image class metadata."""
        basename = os.path.splitext(os.path.basename(mask_path))[0]
        candidate_keys = (f"{basename}.jpg", f"{basename}.png", basename)
        class_names: Optional[List[str]] = None
        for key in candidate_keys:
            if key in self.annotated_lane_classes:
                class_names = self.annotated_lane_classes[key]
                break

        if class_names is None:
            return set()

        present_ids: Set[int] = set()
        for class_name in class_names:
            if class_name in LANE_CLASS_TO_ID_8:
                present_ids.add(LANE_CLASS_TO_ID_8[class_name])
            else:
                print(
                    f"[CurveLanesDataset] WARNING: Unknown lane class '{class_name}' "
                    f"in annotated_lane_classes for '{basename}'."
                )
        return present_ids

    def build_sample_weights(
        self,
        class_weights: Dict[str, float],
        min_weight: float = 1.0,
    ) -> List[float]:
        """Build per-sample weights for `WeightedRandomSampler`.

        Weight rule (requested):
            sample_weight = max(weight[c] for c in classes_present_in_image)
        No multiplicative stacking is used when multiple rare classes are present.

        Args:
            class_weights: Class->weight dictionary. Keys should follow `LANE_CLASSES_8`.
            min_weight: Default/floor weight for images where no configured class is found.

        Returns:
            List of weights aligned with `self.samples` order.
        """
        if min_weight <= 0:
            raise ValueError(f"[CurveLanesDataset] min_weight must be > 0, got {min_weight}")
        if not self.annotated_lane_classes:
            print(
                f"[CurveLanesDataset] WARNING: no annotated_lane_classes.json in {self.root}; "
                "every sample gets min_weight, so weighted sampling has no effect."
            )

        raw_weights: Dict[int, float] = {}
        for class_name, weight in class_weights.items():
            if class_name not in LANE_CLASS_TO_ID_8:
                print(
                    f"[CurveLanesDataset] WARNING: Unknown class '{class_name}' in class_weights; skipping."
                )
                continue
            weight_value = float(weight)
            if weight_value <= 0:
                print(
                    f"[CurveLanesDataset] WARNING: Non-positive weight for '{class_name}' ({weight_value}); skipping."
                )
                continue
            raw_weights[LANE_CLASS_TO_ID_8[class_name]] = weight_value

        if not raw_weights:
            raise ValueError(
                "[CurveLanesDataset] No valid class weights provided. "
                "Expected keys from 8-class taxonomy with positive values."
            )

        weight_sum = float(sum(raw_weights.values()))
        if weight_sum <= 0:
            raise ValueError(
                f"[CurveLanesDataset] Invalid weight sum ({weight_sum}). "
                "All class weights must be positive."
            )
        normalized_weights = {
            class_id: weight_value / weight_sum for class_id, weight_value in raw_weights.items()
        }
        normalized_min_weight = float(min_weight) / weight_sum

        sample_weights: List[float] = []
        per_class_presence: Counter = Counter()
        for _img_path, gt_path in self.samples:
            present_ids = self._present_class_ids_from_mask(gt_path)
            candidate_weights = [
                normalized_weights[class_id]
                for class_id in present_ids
                if class_id in normalized_weights
            ]
            sample_weight = max(candidate_weights) if candidate_weights else normalized_min_weight
            sample_weights.append(sample_weight)

            for class_id in present_ids:
                per_class_presence[LANE_CLASSES_8[class_id]] += 1

        print(
            f"[CurveLanesDataset] Weighted sampling metadata ready: {len(sample_weights)} samples."
        )
        print(
            f"[CurveLanesDataset] Present-class coverage: "
            + ", ".join(
                f"{class_name}={per_class_presence.get(class_name, 0)}"
                for class_name in LANE_CLASSES_8
            )
        )
        return sample_weights
