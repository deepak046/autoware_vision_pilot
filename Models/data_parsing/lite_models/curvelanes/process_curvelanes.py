#! /usr/bin/env python3

import argparse
import json
import os
import shutil
import warnings
import numpy as np
from tqdm import tqdm
from PIL import Image, ImageDraw


# ============================= Format functions ============================= #

# Lane taxonomy (matches LabelMe / convert_labelme_to_curvelanes .lines.json).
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
# Dataset preprocessing uses the 8-class taxonomy. Labels outside it
# (e.g. Occluded_curb_lines) fall back to invisible_line.
LANE_CLASSES = list(LANE_CLASSES_8)
LANE_CLASS_TO_ID = {name: i for i, name in enumerate(LANE_CLASSES)}
# RGB colors for semantic id 1..N (background 0 = black), aligned with LANE_CLASSES.
LANE_CLASS_SEMANTIC_RGB = [
    (240, 240, 240),
    (0, 255, 255),
    (200, 200, 200),
    (220, 220, 220),
    (0, 220, 255),
    (0, 140, 255),
    (0, 0, 255),
    (128, 128, 128),
]

# Default interpolation density when lines have few points (used by parseAnnotations).
LINE_INTERP_THRESHOLD = 5


def round_line_floats(line, ndigits = 6):
    line = list(line)
    for i in range(len(line)):
        line[i] = [
            round(line[i][0], ndigits),
            round(line[i][1], ndigits)
        ]
    line = tuple(line)
    return line


# Custom warning format cuz the default one is wayyyyyy too verbose
def custom_warning_format(message, category, filename, lineno, line = None):
    return f"WARNING : {message}\n"

warnings.formatwarning = custom_warning_format


# ============================== Helper functions ============================== #


def normalizeCoords(line, width, height):
    """
    Normalize the coords of line points.
    """
    return [(x / width, y / height) for x, y in line]


def interpLine(line: list, points_quota: int):
    """
    Interpolates a line of (x, y) points to have at least `point_quota` points.
    This helps with CurveLanes since most of its lines have so few points, 2~3.
    """
    if len(line) >= points_quota:
        return line

    # Extract x, y separately then parse to interp
    x = np.array([pt[0] for pt in line])
    y = np.array([pt[1] for pt in line])
    interp_x = np.interp
    interp_y = np.interp

    # Here I try to interp more points along the line, based on
    # distance between each subsequent original points. 

    # 1) Use distance along line as param (t)
    # This is Euclidian distance between each point and the one before it
    distances = np.cumsum(np.sqrt(
        np.diff(x, prepend = x[0])**2 + \
        np.diff(y, prepend = y[0])**2
    ))
    # Force first t as zero
    distances[0] = 0

    # 2) Generate new t evenly spaced along original line
    evenly_t = np.linspace(distances[0], distances[-1], points_quota)

    # 3) Interp x, y coordinates based on evenly t
    x_new = interp_x(evenly_t, distances, x)
    y_new = interp_y(evenly_t, distances, y)

    return list(zip(x_new, y_new))


def getLineAnchor(
        line, 
        new_img_height,
        verbose: bool = False
):
    """
    Determine "anchor" point of a line.
    """
    (x2, y2) = line[0]
    (x1, y1) = line[1]

    for i in range(1, len(line) - 1, 1):
        if (line[i][0] != x2) & (line[i][1] != y2):
            (x1, y1) = line[i]
            break

    if (x1 == x2) or (y1 == y2):
        if (x1 == x2):
            error_lane = "Vertical"
        elif (y1 == y2):
            error_lane = "Horizontal"
        if (verbose):
            warnings.warn(f"{error_lane} line detected: {line}, with these 2 anchors: ({x1}, {y1}), ({x2}, {y2}).")
        return (x1, None, None)
    
    a = (y2 - y1) / (x2 - x1)
    b = y1 - a * x1
    x0 = (new_img_height - b) / a

    return (x0, a, b)


def getEgoIndexes(
        anchors, 
        new_img_width,
        verbose: bool = False
):
    """
    Identifies 2 ego lanes - left and right - from a sorted list of line anchors.
    """
    for i in range(len(anchors)):
        if (anchors[i][0] >= new_img_width / 2):
            if (i == 0):
                if (verbose):
                    print("NO LINES on the LEFT side of frame. Registering FIRST 2 lines on the right side as egolines.")
                return (i, i + 1)
            
            return (i - 1, i)

    if (verbose):
        print("NO LINES on the RIGHT side of frame. Registering LAST 2 lines on the left side as egolines.")
    return (-2, -1)


def getDrivablePath(
        left_ego, right_ego, 
        new_img_height,
        y_coords_interp = False
):
    """
    Computes drivable path as midpoint between 2 ego lanes, basically the main point of this task.
    """
    drivable_path = []

    # When it's CurveLanes and we need interpolation among non-uniform y-coords
    if (y_coords_interp):
        left_ego = np.array(left_ego)
        right_ego = np.array(right_ego)
        y_coords_ASSEMBLE = np.unique(
            np.concatenate((
                left_ego[:, 1],
                right_ego[:, 1]
            ))
        )[::-1]
        left_x_interp = np.interp(
            y_coords_ASSEMBLE, 
            left_ego[:, 1][::-1], 
            left_ego[:, 0][::-1]
        )
        right_x_interp = np.interp(
            y_coords_ASSEMBLE, 
            right_ego[:, 1][::-1], 
            right_ego[:, 0][::-1]
        )
        mid_x = (left_x_interp + right_x_interp) / 2
        # Filter out those points that are not in the common vertical zone between 2 egos
        drivable_path = [
            [x, y] for x, y in list(zip(mid_x, y_coords_ASSEMBLE))
            if y <= min(left_ego[0][1], right_ego[0][1])
        ]
    else:
        # Get the normal drivable path from the longest common y-coords
        while (i <= len(left_ego) - 1 and j <= len(right_ego) - 1):
            if (left_ego[i][1] == right_ego[j][1]):
                drivable_path.append((
                    (left_ego[i][0] + right_ego[j][0]) / 2,     # Midpoint along x axis
                    left_ego[i][1]
                ))
                i += 1
                j += 1
            elif (left_ego[i][1] > right_ego[j][1]):
                i += 1
            else:
                j += 1

    # Extend drivable path to bottom edge of the frame
    if ((len(drivable_path) >= 2) and (drivable_path[0][1] < new_img_height - 1)):
        x1, y1 = drivable_path[1]
        x2, y2 = drivable_path[0]
        if (x2 == x1):
            x_bottom = x2
        else:
            a = (y2 - y1) / (x2 - x1)
            x_bottom = x2 + (new_img_height - 1 - y2) / a
        drivable_path.insert(0, (x_bottom, new_img_height - 1))

    # Extend drivable path to be on par with longest ego line
    # By making it parallel with longer ego line
    y_top = min(left_ego[-1][1], right_ego[-1][1])
    if ((len(drivable_path) >= 2) and (drivable_path[-1][1] > y_top)):
        sign_left_ego = left_ego[-1][0] - left_ego[-2][0]
        sign_right_ego = right_ego[-1][0] - right_ego[-2][0]
        sign_val = sign_left_ego * sign_right_ego
        # 2 egos going the same direction
        if (sign_val > 0):
            longer_ego = left_ego if left_ego[-1][1] < right_ego[-1][1] else right_ego
            if len(longer_ego) >= 2 and len(drivable_path) >= 2:
                x1, y1 = longer_ego[-1]
                x2, y2 = longer_ego[-2]
                if (x2 == x1):
                    x_top = drivable_path[-1][0]
                else:
                    a = (y2 - y1) / (x2 - x1)
                    x_top = drivable_path[-1][0] + (y_top - drivable_path[-1][1]) / a

                drivable_path.append((x_top, y_top))
        # 2 egos going opposite directions
        else:
            if len(drivable_path) >= 2:
                x1, y1 = drivable_path[-1]
                x2, y2 = drivable_path[-2]
                if (x2 == x1):
                    x_top = x1
                else:
                    a = (y2 - y1) / (x2 - x1)
                    x_top = x1 + (y_top - y1) / a

                drivable_path.append((x_top, y_top))

    return drivable_path


def calcLaneSegMask(
    lanes, 
    width, height,
    normalized: bool = True
):
    """
    Calculates binary segmentation mask for some lane lines.

    """

    # Create blank mask as new Image
    bin_seg = np.zeros(
        (height, width), 
        dtype = np.uint8
    )
    bin_seg_img = Image.fromarray(bin_seg)

    # Draw lines on mask
    draw = ImageDraw.Draw(bin_seg_img)
    for lane in lanes:
        if (normalized):
            lane = [
                (
                    x * width, 
                    y * height
                ) 
                for x, y in lane
            ]
        draw.line(
            lane, 
            fill = 255, 
            width = 4
        )
    
    # Convert back to numpy array
    bin_seg = np.array(
        bin_seg_img, 
        dtype = np.uint8
    )
    
    return bin_seg


def _resolve_line_label(i, payload):
    """Line i class name from LineLabels or LineClassIds (+ optional LaneClassMap)."""
    line_labels = payload.get("LineLabels") or []
    line_class_ids = payload.get("LineClassIds") or []
    lane_class_map = payload.get("LaneClassMap") or {}

    if i < len(line_labels) and str(line_labels[i]).strip():
        return str(line_labels[i]).strip()
    if i < len(line_class_ids):
        cid = line_class_ids[i]
        if isinstance(cid, int) and 0 <= cid < len(LANE_CLASSES):
            return LANE_CLASSES[cid]
        if isinstance(cid, str) and cid.strip() in LANE_CLASS_TO_ID:
            return cid.strip()
    if isinstance(lane_class_map, dict) and lane_class_map and i < len(line_class_ids):
        cid = line_class_ids[i]
        for name, idx in lane_class_map.items():
            if int(idx) == int(cid):
                return str(name).strip()
    return "invisible_line"


def semantic_id_map_to_rgb(id_map: np.ndarray) -> np.ndarray:
    """H,W uint8 with values 0..N -> H,W,3 RGB for visualization."""
    h, w = id_map.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for cid in range(1, len(LANE_CLASS_SEMANTIC_RGB) + 1):
        m = id_map == cid
        rgb[m] = LANE_CLASS_SEMANTIC_RGB[cid - 1]
    return rgb


def build_semantic_lane_mask(lines, labels, width, height):
    """
    H,W uint8: 0 = background, 1..N = lane class index + 1 (order matches LANE_CLASSES).
    Later-drawn lanes overwrite earlier pixels on overlap.
    """
    if len(lines) != len(labels):
        raise ValueError("lines and labels length mismatch")
    out = np.zeros((height, width), dtype=np.uint8)
    order = sorted(
        range(len(lines)),
        key=lambda i: (LANE_CLASS_TO_ID.get(labels[i], LANE_CLASS_TO_ID["invisible_line"]), i),
    )
    for i in order:
        line = lines[i]
        lab = labels[i]
        cid = LANE_CLASS_TO_ID.get(lab, LANE_CLASS_TO_ID["invisible_line"]) + 1
        binm = calcLaneSegMask([line], width, height, normalized=False)
        out = np.where(binm > 0, np.uint8(cid), out)
    return out


def annotateGT(
        raw_img, anno_entry,
        raw_dir, mask_dir, visualization_dir,
        init_img_width, init_img_height,
        normalized = True,
        resize = None,
        crop = None,
        save_name = None,
        save_visualization = True,
):
    """
    Annotates and saves an image with:
        - Raw image, in "output_dir/image".
        - Lane seg mask, in "output_dir/mask".
        - Annotated image with all lanes, in "output_dir/visualization".
    """

    # Define save name (6-digit index; must match the annotated_lane_classes.json key)
    if save_name is None:
        save_name = str(img_id_counter).zfill(6)

    # Load img
    raw_img = raw_img
    new_img_height = init_img_height
    new_img_width = init_img_width
    
    # Handle image resizing
    if (resize):
        new_img_height = round(new_img_height * resize)
        new_img_width = round(new_img_width * resize)
        raw_img = raw_img.resize((
            new_img_width, 
            new_img_height
        ))

    # Handle image cropping
    if (crop):
        CROP_TOP = crop["TOP"]
        CROP_RIGHT = crop["RIGHT"]
        CROP_BOTTOM = crop["BOTTOM"]
        CROP_LEFT = crop["LEFT"]
        raw_img = raw_img.crop((
            CROP_LEFT, 
            CROP_TOP, 
            new_img_width - CROP_RIGHT, 
            new_img_height - CROP_BOTTOM
        ))
        new_img_height -= (CROP_TOP + CROP_BOTTOM)
        new_img_width -= (CROP_LEFT + CROP_RIGHT)




    # Save raw image as JPG for lighter weight
    raw_img.save(os.path.join(raw_dir, save_name + ".jpg"))

    # # Draw all lanes & lines
    # draw = ImageDraw.Draw(raw_img)
    # lane_colors = {
    #     "outer_red": (255, 0, 0), 
    #     "ego_green": (0, 255, 0), 
    #     "drive_path_yellow": (255, 255, 0)
    # }
    # lane_w = 5
    # # Draw lanes
    # for idx, line in enumerate(anno_entry["lanes"]):
    #     if (normalized):
    #         line = [
    #             (x * new_img_width, y * new_img_height) 
    #             for x, y in line
    #         ]
    #     if (idx in anno_entry["ego_indexes"]):
    #         # Ego lanes, in green
    #         draw.line(line, fill = lane_colors["ego_green"], width = lane_w)
    #     else:
    #         # Outer lanes, in red
    #         draw.line(line, fill = lane_colors["outer_red"], width = lane_w)
    # # Drivable path, in yellow
    # if (normalized):
    #     drivable_renormed = [
    #         (x * new_img_width, y * new_img_height) 
    #         for x, y in anno_entry["drivable_path"]
    #     ]
    # else:
    #     drivable_renormed = anno_entry["drivable_path"]
    # draw.line(drivable_renormed, fill = lane_colors["drive_path_yellow"], width = lane_w)

    # Fetch seg mask: HxW class ids (0..N) or legacy HxWx3
    mask_array = np.array(anno_entry["mask"], dtype=np.uint8)
    if mask_array.ndim == 2:
        mask_rgb = semantic_id_map_to_rgb(mask_array)
        mask_img = Image.fromarray(mask_rgb)
    else:
        mask_img = Image.fromarray(mask_array).convert("RGB")

    # Save mask (PNG, lossless)
    mask_img.save(os.path.join(mask_dir, save_name + ".png"))

    if not save_visualization:
        return

    # Overlay mask on raw image, ratio 1:1
    overlayed_img = Image.blend(
        raw_img, 
        mask_img, 
        alpha = 0.5
    )

    # Save visualization img (JPG)
    overlayed_img.save(os.path.join(visualization_dir, save_name + ".jpg"))




def parseAnnotations(
        anno_path, 
        init_img_width,
        init_img_height,
        crop = None,
        resize = None,
        verbose: bool = False
    ):
    """
    Parses .lines.json annotations into per-class polylines and a semantic mask.

    Expects JSON with ``Lines`` and optionally ``LineLabels`` / ``LineClassIds`` /
    ``LaneClassMap`` (as produced by convert_labelme_to_curvelanes). Without
    class fields, lanes are assigned to ``invisible_line``.

    Returns:
        ``lanes_by_class``: dict mapping each of ``LANE_CLASSES`` to a list of
        normalized polylines (may be empty).
        ``mask``: uint8 array (H, W) with values 0..N (background + N classes).
    """
    with open(anno_path, "r") as f:
        payload = json.load(f)
    read_data = payload.get("Lines", [])
    if len(read_data) < 1:
        if verbose:
            warnings.warn(
                f"Parsing {anno_path}: no lines in raw data. Skipping this frame."
            )
        return None

    lines = []
    labels = []
    for i, line in enumerate(read_data):
        lab = _resolve_line_label(i, payload)
        if lab not in LANE_CLASS_TO_ID:
            lab = "invisible_line"
        sorted_line = sorted(
            [(float(point["x"]), float(point["y"])) for point in line],
            key=lambda x: x[1],
            reverse=True,
        )
        lines.append(sorted_line)
        labels.append(lab)

    for i in range(len(lines)):
        if len(lines[i]) < LINE_INTERP_THRESHOLD:
            lines[i] = interpLine(lines[i], LINE_INTERP_THRESHOLD)

    new_img_height = init_img_height
    new_img_width = init_img_width

    if resize:
        new_img_height = round(new_img_height * resize)
        new_img_width = round(new_img_width * resize)
        lines = [
            [(x * resize, y * resize) for (x, y) in line]
            for line in lines
        ]

    if crop:
        CROP_TOP = crop["TOP"]
        CROP_RIGHT = crop["RIGHT"]
        CROP_BOTTOM = crop["BOTTOM"]
        CROP_LEFT = crop["LEFT"]
        cropped_lines = []
        cropped_labels = []
        for line, lab in zip(lines, labels):
            clipped = [
                (x - CROP_LEFT, y - CROP_TOP)
                for x, y in line
                if (
                    (CROP_LEFT <= x <= (new_img_width - CROP_RIGHT))
                    and (CROP_TOP <= y <= (new_img_height - CROP_BOTTOM))
                )
            ]
            if len(clipped) >= 2:
                cropped_lines.append(clipped)
                cropped_labels.append(lab)
        lines = cropped_lines
        labels = cropped_labels
        new_img_height -= CROP_TOP + CROP_BOTTOM
        new_img_width -= CROP_LEFT + CROP_RIGHT

    if len(lines) < 1:
        if verbose:
            warnings.warn(
                f"Parsing {anno_path}: no lines left after cropping. Skipping this frame."
            )
        return None

    lanes_by_class = {c: [] for c in LANE_CLASSES}
    for line, lab in zip(lines, labels):
        if lab not in LANE_CLASS_TO_ID:
            lab = "invisible_line"
        lanes_by_class[lab].append(line)

    mask = build_semantic_lane_mask(lines, labels, new_img_width, new_img_height)

    anno_data = {
        "lanes_by_class": {
            c: [
                normalizeCoords(line, new_img_width, new_img_height)
                for line in lanes_by_class[c]
            ]
            for c in LANE_CLASSES
        },
        "mask": mask,
    }

    return anno_data


def parse_annotated_lane_classes(anno_path: str) -> list:
    """Extract unique lane class names present in one annotation file."""
    with open(anno_path, "r") as f:
        payload = json.load(f)

    read_data = payload.get("Lines", [])
    if len(read_data) < 1:
        return []

    present_class_names = []
    seen = set()
    for i, _ in enumerate(read_data):
        lab = _resolve_line_label(i, payload)
        if lab not in LANE_CLASS_TO_ID:
            lab = "invisible_line"
        if lab not in seen:
            seen.add(lab)
            present_class_names.append(lab)

    return present_class_names


# ============================== Size presets ============================== #

# (width, height) -> (resize factor or None, crop dict or None).
# Every preset ends at a size the training augmentations handle directly.
# Images with any other size are written unchanged.
CROP_BEEG = {"TOP": 56, "RIGHT": 128, "BOTTOM": 24, "LEFT": 128}      # 1280x720 -> 1024x640
CROP_WEIRD = {"TOP": 10, "RIGHT": 273, "BOTTOM": 10, "LEFT": 273}     # 1570x660 -> 1024x640
CROP_GOPRO = {"TOP": 240, "RIGHT": 0, "BOTTOM": 120, "LEFT": 0}       # 1920x1440 -> 1920x1080
SIZE_PRESETS = {
    (2560, 1440): (0.5, CROP_BEEG),     # resize to 1280x720, crop to 1024x640
    (1280, 720): (None, CROP_BEEG),     # crop to 1024x640
    (1570, 660): (None, CROP_WEIRD),    # crop to 1024x640
    (1920, 1080): (None, None),         # unchanged
    (2704, 2028): (0.71, CROP_GOPRO),   # GoPro: resize to 1920x1440, crop to 1920x1080
}


def label_path_for(dataset_dir, split, list_entry, img_dir="images", label_dir="labels"):
    """
    `list_entry` is a line of <split>.txt, e.g. "images/xxx.jpg". The label lives at
    <dataset_dir>/<split>/labels/xxx.lines.json. Only the entry is rewritten, never the
    dataset path, so directories whose names contain "images" are safe.
    """
    rel = list_entry.strip()
    rel_dir, fname = os.path.split(rel)
    if os.path.basename(rel_dir) == img_dir:
        rel_dir = os.path.join(os.path.dirname(rel_dir), label_dir)
    stem = os.path.splitext(fname)[0]
    img_path = os.path.join(dataset_dir, split, rel)
    anno_path = os.path.join(dataset_dir, split, rel_dir, stem + ".lines.json")
    return img_path, anno_path


def iter_split_entries(dataset_dir, splits, sampling_step=1, early_stopping=None):
    """
    Yield (index, split, img_path, anno_path) for every sampled entry, numbering the entries
    with one counter across splits (train first, then valid). The index is the output name.
    """
    index = -1
    for split in splits:
        list_path = os.path.join(dataset_dir, split, f"{split}.txt")
        with open(list_path, "r") as f:
            entries = [line for line in f.read().splitlines() if line.strip()]
        sampled = entries[::sampling_step]
        if early_stopping:
            sampled = sampled[:early_stopping]
        for entry in sampled:
            index += 1
            img_path, anno_path = label_path_for(dataset_dir, split, entry)
            yield index, split, img_path, anno_path


def present_classes(lanes_by_class):
    """Class names that still have at least one polyline after resize/crop."""
    return [c for c in LANE_CLASSES if len(lanes_by_class.get(c, [])) > 0]


if __name__ == "__main__":

    LIST_SPLITS = ["train", "valid"]

    # ============================== Parsing args ============================== #

    parser = argparse.ArgumentParser(
        description = (
            "Process a CurveLanes-format dataset (output of convert_labelme_to_curvelanes.py) "
            "into the layout EgoLanesLite training reads."
        )
    )
    parser.add_argument(
        "--dataset_dir", 
        "-d",
        type = str, 
        help = "CurveLanes-format directory containing train/ and valid/ (with <split>.txt, images/, labels/)",
        required = True
    )
    parser.add_argument(
        "--output_dir", 
        "-o",
        type = str,
        help = "Output directory; set dataset.curvelanes_root in the training config to this path",
        required = True
    )
    parser.add_argument(
        "--sampling_step",
        "-s",
        type = int,
        default = 1,
        help = "Keep every s-th entry of each split (default 1 = every image)",
    )
    parser.add_argument(
        "--metadata_only",
        action = "store_true",
        help = "Only write annotated_lane_classes.json (no images/masks; not enough for training)",
    )
    parser.add_argument(
        "--no_visualization",
        action = "store_true",
        help = "Skip the mask-over-image visualizations in CURVELANES/visualization/",
    )
    parser.add_argument(
        "--overwrite",
        action = "store_true",
        help = "Delete an existing <output_dir>/CURVELANES/ before writing",
    )
    # For debugging only
    parser.add_argument(
        "--early_stopping",
        "-e",
        type = int,
        help = "Process at most N entries per split, instead of the whole set.",
        required = False
    )
    args = parser.parse_args()

    dataset_dir = args.dataset_dir
    output_dir = args.output_dir
    sampling_step = max(1, int(args.sampling_step))
    print(f"Sampling step set to {sampling_step}.")
    if args.early_stopping:
        print(f"Early stopping set, each split stops after {args.early_stopping} files.")

    # Generate output structure
    """
    --output_dir
        |----annotated_lane_classes.json   (key "NNNNNN.jpg" -> lane classes present)
        |----splits.json                   ({"train": [...], "valid": [...]}: the converter's
        |                                   split of each image, used by CurveLanesDataset)
        |----CURVELANES
               |----image/NNNNNN.jpg
               |----mask/NNNNNN.png          (RGB, one colour per lane class)
               |----visualization/NNNNNN.jpg
    """
    os.makedirs(output_dir, exist_ok=True)
    curvelanes_out = os.path.join(output_dir, "CURVELANES")
    out_dirs = {k: os.path.join(curvelanes_out, k) for k in ("image", "mask", "visualization")}

    if not args.metadata_only:
        existing = os.path.isdir(out_dirs["image"]) and len(os.listdir(out_dirs["image"])) > 0
        if existing and not args.overwrite:
            raise SystemExit(
                f"{curvelanes_out} already contains images. Pass --overwrite to replace it, "
                "or choose another --output_dir."
            )
        if existing:
            print(f"Removing existing {curvelanes_out}")
            shutil.rmtree(curvelanes_out)
        for key, path in out_dirs.items():
            if key == "visualization" and args.no_visualization:
                continue
            os.makedirs(path, exist_ok=True)

    # ============================== Parsing annotations ============================== #

    annotated_lane_classes = {}
    image_splits = {split: [] for split in LIST_SPLITS}
    stats = {"seen": 0, "written": 0, "no_lines": 0, "unknown_size": {}}

    entries = list(iter_split_entries(dataset_dir, LIST_SPLITS, sampling_step, args.early_stopping))
    for index, split, img_path, anno_path in tqdm(entries, desc = "Processing images: ", colour = "green"):
        stats["seen"] += 1
        image_name = f"{index:06d}.jpg"

        if args.metadata_only:
            class_names = parse_annotated_lane_classes(anno_path)
            if len(class_names) > 0:
                annotated_lane_classes[image_name] = class_names
            image_splits[split].append(image_name)
            continue

        raw_img = Image.open(img_path).convert("RGB")
        img_width, img_height = raw_img.size
        if (img_width, img_height) in SIZE_PRESETS:
            resize, crop = SIZE_PRESETS[(img_width, img_height)]
        else:
            resize, crop = None, None
            key = f"{img_width}x{img_height}"
            stats["unknown_size"][key] = stats["unknown_size"].get(key, 0) + 1

        this_data = parseAnnotations(
            anno_path = anno_path,
            init_img_width = img_width,
            init_img_height = img_height,
            resize = resize,
            crop = crop,
        )
        if this_data is None:
            stats["no_lines"] += 1
            continue

        annotateGT(
            raw_img = raw_img,
            anno_entry = this_data,
            raw_dir = out_dirs["image"],
            mask_dir = out_dirs["mask"],
            visualization_dir = out_dirs["visualization"],
            init_img_width = img_width,
            init_img_height = img_height,
            resize = resize,
            crop = crop,
            save_name = f"{index:06d}",
            save_visualization = not args.no_visualization,
        )
        class_names = present_classes(this_data["lanes_by_class"])
        if len(class_names) > 0:
            annotated_lane_classes[image_name] = class_names
        image_splits[split].append(image_name)
        stats["written"] += 1

    with open(os.path.join(output_dir, "annotated_lane_classes.json"), "w") as f:
        json.dump(annotated_lane_classes, f, indent=4)
    # Keep the converter's train/valid assignment (e.g. the session split) for training.
    with open(os.path.join(output_dir, "splits.json"), "w") as f:
        json.dump(image_splits, f, indent=1)

    print(f"\nEntries processed        : {stats['seen']}")
    if args.metadata_only:
        print(f"Metadata entries written : {len(annotated_lane_classes)} (metadata only, no images/masks)")
    else:
        print(f"Image/mask pairs written : {stats['written']} -> {curvelanes_out}")
        print(f"Skipped (no lines left)  : {stats['no_lines']}")
        if stats["unknown_size"]:
            print(f"Sizes without a preset (written unchanged): {stats['unknown_size']}")
    print(f"Metadata                 : {os.path.join(output_dir, 'annotated_lane_classes.json')}")
    print(f"Split assignment         : {os.path.join(output_dir, 'splits.json')} "
          + ", ".join(f"{k}={len(v)}" for k, v in image_splits.items()))
