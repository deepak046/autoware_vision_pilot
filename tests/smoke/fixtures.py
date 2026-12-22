"""
Synthetic fixtures for the EgoLanesLite smoke tests.

Everything here is generated from a seed, so no real dataset is needed:

* ``make_labelme_sessions``: raw LabelMe sessions as recorded
  (``<session>/images/*.jpg`` + ``<session>/Annotations/*.json``; README 2.1),
  with every class of the 8-class taxonomy represented, one session at GoPro
  resolution (2704x2028), plus a few deliberate edge cases (single shape,
  missing image, empty shapes list).
* ``make_video``: a short MP4 of a synthetic road for video inference.
"""

import json
import os
from typing import Dict, List

import cv2
import numpy as np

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

# Classes usable for longitudinal lane lines (stop_line is drawn separately).
_LONGITUDINAL = [c for c in LANE_CLASSES_8 if c != "stop_line"]

_DRAW_BGR = {
    "continuous_white_line": (235, 235, 235),
    "continuous_yellow_line": (0, 210, 240),
    "dashed_white_line": (220, 220, 220),
    "double_white_lines": (235, 235, 235),
    "double_yellow_lines": (0, 200, 235),
    "curb_line": (150, 150, 150),
    "stop_line": (245, 245, 245),
    "invisible_line": (95, 95, 95),
}


def _road_background(w: int, h: int, rng: np.random.Generator) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    horizon = int(h * 0.42)
    img[:horizon] = (200, 160, 110)  # sky (BGR)
    img[horizon:] = (70, 70, 70)     # asphalt
    noise = rng.integers(-12, 12, size=(h, w, 1), dtype=np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def _line_points(x_bottom: float, vp: tuple, h: int, n: int = 5) -> List[List[float]]:
    """Polyline from the bottom edge towards the vanishing point (stops short of it)."""
    vx, vy = vp
    y_top = vy + 40
    pts = []
    for t in np.linspace(0.0, 1.0, n):
        y = (h - 1) + t * (y_top - (h - 1))
        frac = (y - vy) / ((h - 1) - vy)
        x = vx + (x_bottom - vx) * frac
        pts.append([float(round(x, 2)), float(round(y, 2))])
    return pts


def _draw_polyline(img, pts, cls, thickness=10):
    color = _DRAW_BGR[cls]
    arr = np.array(pts, dtype=np.int32)
    if cls == "dashed_white_line":
        for i in range(len(arr) - 1):
            if i % 2 == 0:
                cv2.line(img, tuple(arr[i]), tuple(arr[i + 1]), color, thickness)
    elif cls in ("double_white_lines", "double_yellow_lines"):
        cv2.polylines(img, [arr - [8, 0]], False, color, thickness // 2)
        cv2.polylines(img, [arr + [8, 0]], False, color, thickness // 2)
    else:
        cv2.polylines(img, [arr], False, color, thickness)


def _labelme_payload(shapes: List[Dict], image_name: str, w: int, h: int) -> Dict:
    return {
        "version": "5.4.1",
        "flags": {},
        "shapes": shapes,
        "imagePath": f"../images/{image_name}",
        "imageData": None,
        "imageHeight": h,
        "imageWidth": w,
    }


def _shape(label: str, points: List[List[float]]) -> Dict:
    return {
        "label": label,
        "points": points,
        "group_id": None,
        "description": "",
        "shape_type": "linestrip",
        "flags": {},
        "mask": None,
    }


def make_labelme_sessions(
    root: str,
    n_sessions: int = 6,
    images_per_session: int = 6,
    width: int = 1920,
    height: int = 1080,
    seed: int = 0,
    label_dir: str = "Annotations",
    gopro_sessions: int = 1,
) -> Dict[str, int]:
    """
    Create raw LabelMe sessions. Nested folders are used on purpose, because
    the converter discovers sessions recursively.

    Returns counters describing what was written (used by the assertions).
    """
    rng = np.random.default_rng(seed)
    stats = {"sessions": 0, "valid_images": 0, "single_shape": 0, "missing_image": 0,
             "empty_shapes": 0, "gopro_images": 0}
    img_idx = 0
    base_width, base_height = width, height

    for s in range(n_sessions + gopro_sessions):
        is_gopro = s >= n_sessions
        width, height = (2704, 2028) if is_gopro else (base_width, base_height)
        vp = (width / 2, height * 0.45)
        # Mix flat and nested session folders.
        if is_gopro:
            session_rel = os.path.join("gopro", f"session_{s:02d}")
        else:
            session_rel = f"drive_{s:02d}" if s % 2 == 0 else os.path.join(f"day_{s // 2}", f"cam_{s:02d}")
        img_dir = os.path.join(root, session_rel, "images")
        lbl_dir = os.path.join(root, session_rel, label_dir)
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)
        stats["sessions"] += 1

        for i in range(images_per_session):
            name = f"frame_{i:05d}"
            img = _road_background(width, height, rng)
            shapes = []

            # 4 longitudinal lines: outer-left, ego-left, ego-right, outer-right.
            jitter = rng.uniform(-40, 40)
            bottoms = [width * 0.05 + jitter, width * 0.33 + jitter,
                       width * 0.67 + jitter, width * 0.95 + jitter]
            for k, xb in enumerate(bottoms):
                cls = _LONGITUDINAL[(img_idx + k) % len(_LONGITUDINAL)]
                pts = _line_points(xb, vp, height)
                _draw_polyline(img, pts, cls)
                shapes.append(_shape(cls, pts))

            # Stop line on every third image so the class is present but rarer.
            if img_idx % 3 == 0:
                y = height * 0.78
                pts = [[width * 0.36, y], [width * 0.50, y + 2], [width * 0.64, y]]
                _draw_polyline(img, pts, "stop_line", thickness=14)
                shapes.append(_shape("stop_line", pts))

            cv2.imwrite(os.path.join(img_dir, name + ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
            with open(os.path.join(lbl_dir, name + ".json"), "w") as f:
                json.dump(_labelme_payload(shapes, name + ".jpg", width, height), f)
            stats["valid_images"] += 1
            stats["gopro_images"] += int(is_gopro)
            img_idx += 1

        # Edge cases, only in the first session.
        if s == 0:
            # (a) only one shape -> filtered by "<2 raw shapes" / "<2 valid slots"
            img = _road_background(width, height, rng)
            pts = _line_points(width * 0.33, vp, height)
            cv2.imwrite(os.path.join(img_dir, "edge_single.jpg"), img)
            with open(os.path.join(lbl_dir, "edge_single.json"), "w") as f:
                json.dump(_labelme_payload([_shape("dashed_white_line", pts)], "edge_single.jpg", width, height), f)
            stats["single_shape"] += 1

            # (b) label without image -> "missing image"
            with open(os.path.join(lbl_dir, "edge_noimage.json"), "w") as f:
                json.dump(_labelme_payload([_shape("curb_line", pts), _shape("curb_line", pts)],
                                           "edge_noimage.jpg", width, height), f)
            stats["missing_image"] += 1

            # (c) empty shapes list
            cv2.imwrite(os.path.join(img_dir, "edge_empty.jpg"), img)
            with open(os.path.join(lbl_dir, "edge_empty.json"), "w") as f:
                json.dump(_labelme_payload([], "edge_empty.jpg", width, height), f)
            stats["empty_shapes"] += 1

    return stats


def make_video(path: str, n_frames: int = 12, width: int = 1280, height: int = 720, fps: int = 10, seed: int = 1) -> str:
    rng = np.random.default_rng(seed)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open VideoWriter for {path}")
    vp = (width / 2, height * 0.45)
    for f in range(n_frames):
        img = _road_background(width, height, rng)
        shift = 30 * np.sin(f / 3.0)
        for k, xb in enumerate([width * 0.3 + shift, width * 0.7 + shift]):
            _draw_polyline(img, _line_points(xb, vp, height), _LONGITUDINAL[k], thickness=8)
        writer.write(img)
    writer.release()
    return path


def make_image_dir(path: str, n: int = 3, width: int = 1920, height: int = 1080, seed: int = 2) -> str:
    """Plain inference inputs, mixing .jpg and .png."""
    rng = np.random.default_rng(seed)
    os.makedirs(path, exist_ok=True)
    vp = (width / 2, height * 0.45)
    for i in range(n):
        img = _road_background(width, height, rng)
        for k, xb in enumerate([width * 0.3, width * 0.7]):
            _draw_polyline(img, _line_points(xb, vp, height), _LONGITUDINAL[(i + k) % 7])
        ext = ".png" if i % 2 else ".jpg"
        cv2.imwrite(os.path.join(path, f"infer_{i:02d}{ext}"), img)
    return path
