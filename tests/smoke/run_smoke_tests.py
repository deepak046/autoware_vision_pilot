#!/usr/bin/env python3
"""
End-to-end smoke tests for the EgoLanesLite pipeline (README_sapios.md).

Runs every stage on small synthetic fixtures, through the real command-line
entry points where the README documents one:

  0. environment      requirements, byte-compilation, imports
  1. fixtures         synthetic raw sessions (images/ + Annotations/), images, video
  2. convert          raw -> LabelMe sessions -> CurveLanes (8-class/3-class, session/stratified)
  3. process          CurveLanes -> CURVELANES/image+mask + annotated_lane_classes.json
  4. train            dataset/dataloader, 1-epoch training, resume
  5. export/eval      ONNX + TorchScript, numerical parity, evaluation (checkpoint + ONNX)
  6. inference        standalone (ONNX/TorchScript, images/video/benchmark), torch inference
  7. auxiliary        legacy EgoLanes export, helper CLIs

Usage (from the repository root):

    python tests/smoke/run_smoke_tests.py [--workdir DIR] [--keep] [--cpu]

Commands marked "README N.M" are read from README_sapios.md itself (placeholder
paths are replaced by fixture paths), so the suite fails if the README drifts.

Exit code is 0 only if no check FAILs. A results table and results.json are
written to the work directory; per-stage logs go to <workdir>/logs/.
"""

import argparse
import copy
import importlib
import importlib.util
import json
import math
import os
import py_compile
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from collections import Counter, OrderedDict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fixtures  # noqa: E402

PY = sys.executable
LANE_CLASSES_8 = fixtures.LANE_CLASSES_8
PALETTE_8 = [
    (240, 240, 240), (0, 255, 255), (200, 200, 200), (220, 220, 220),
    (0, 220, 255), (0, 140, 255), (0, 0, 255), (128, 128, 128),
]


class CheckFailed(Exception):
    pass


class Warn(Exception):
    """Non-blocking observation: recorded as WARN, does not fail the run."""


def check(cond, msg):
    if not cond:
        raise CheckFailed(msg)


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #

class Runner:
    def __init__(self, workdir: Path, device: str):
        self.work = workdir
        self.logs = workdir / "logs"
        self.logs.mkdir(parents=True, exist_ok=True)
        self.device = device
        self.results = OrderedDict()
        self.ctx = {}
        self.subs = {}  # README placeholder -> fixture path
        self.env = dict(os.environ, WANDB_MODE="disabled", PYTHONUNBUFFERED="1")
        if device == "cpu":
            self.env["CUDA_VISIBLE_DEVICES"] = ""

    def run(self, sid, title, fn, requires=()):
        missing = [r for r in requires if self.results.get(r, {}).get("status") not in ("PASS", "WARN")]
        if missing:
            self._record(sid, title, "SKIP", f"prerequisite(s) not met: {', '.join(missing)}", 0.0)
            return
        t0 = time.time()
        try:
            note = fn() or ""
            status = "PASS"
        except Warn as e:
            status, note = "WARN", str(e)
        except CheckFailed as e:
            status, note = "FAIL", str(e)
        except Exception as e:  # unexpected crash inside the check itself
            status = "FAIL"
            note = f"{type(e).__name__}: {e}"
            with open(self.logs / f"{sid}_traceback.log", "w") as f:
                f.write(traceback.format_exc())
        self._record(sid, title, status, note, time.time() - t0)

    def _record(self, sid, title, status, note, dt):
        self.results[sid] = {"title": title, "status": status, "note": note, "seconds": round(dt, 1)}
        print(f"[{status:4}] {sid:5} {title} ({dt:.1f}s)" + (f"\n         {note}" if note else ""), flush=True)

    def sh(self, sid, args, timeout=1800, expect_ok=True, cwd=REPO):
        """Run a command from the repo root; log output; optionally require exit 0."""
        proc = subprocess.run(
            [str(a) for a in args], cwd=cwd, env=self.env,
            capture_output=True, text=True, timeout=timeout,
        )
        log = self.logs / f"{sid}.log"
        with open(log, "a") as f:
            f.write(f"$ {' '.join(str(a) for a in args)}\n[exit {proc.returncode}]\n")
            f.write("---- stdout ----\n" + proc.stdout + "\n---- stderr ----\n" + proc.stderr + "\n\n")
        if expect_ok and proc.returncode != 0:
            tail = (proc.stderr.strip() or proc.stdout.strip()).splitlines()[-3:]
            raise CheckFailed(f"exit {proc.returncode}: {' | '.join(tail)} (log: {log})")
        return proc


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_yaml(path):
    import yaml
    with open(path) as f:
        return yaml.safe_load(f)


def dump_yaml(cfg, path):
    import yaml
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return path


# --------------------------------------------------------------------------- #
# Stage 0: environment
# --------------------------------------------------------------------------- #

PIP_NAME = {
    "cv2": "opencv-python", "PIL": "pillow", "yaml": "pyyaml",
    "segmentation_models_pytorch": "segmentation-models-pytorch",
    "sklearn": "scikit-learn",
}
LOCAL_TOP = {"Models", "utils", "model_components", "inference", "image_visualization",
             "process_curvelanes", "convert_labelme_to_curvelanes", "helpers", "fixtures"}


def s0_requirements_cover_imports(r: Runner):
    req_file = REPO / "requirements.txt"
    if not req_file.is_file():
        req_file = REPO / "Models" / "requirements.txt"
    reqs = set()
    for line in req_file.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            reqs.add(re.split(r"[<>=!~\[ ]", line)[0].lower().replace("_", "-"))
    reqs |= {"opencv-python"} if "opencv-python-headless" in reqs else set()

    imported = Counter()
    pattern = re.compile(r"^\s*(?:from|import)\s+([A-Za-z_][A-Za-z0-9_]*)", re.M)
    for py in (REPO / "Models").rglob("*.py"):
        for m in pattern.findall(py.read_text(errors="ignore")):
            imported[m] += 1
    optional = {"inplace_abn"}  # guarded by try/except in lite_models/modules.py
    third_party = {m for m in imported if m not in sys.stdlib_module_names and m not in LOCAL_TOP | optional}
    missing = sorted(
        m for m in third_party
        if PIP_NAME.get(m, m).lower().replace("_", "-") not in reqs
    )
    # numpy pin vs installed
    import numpy
    pin_note = ""
    pin = re.search(r"numpy[^\n]*<\s*2", req_file.read_text())
    if pin and int(numpy.__version__.split(".")[0]) >= 2:
        pin_note = f"; requirements pin numpy<2.0 but the working venv has numpy {numpy.__version__}"
    if missing:
        raise CheckFailed(f"imported by Models/ but not in {req_file.relative_to(REPO)}: {', '.join(missing)}{pin_note}")
    if pin_note:
        raise Warn(pin_note.lstrip("; "))


def s0_byte_compile(r: Runner):
    bad = []
    files = sorted((REPO / "Models").rglob("*.py")) + sorted((REPO / "tests").rglob("*.py"))
    cdir = Path(tempfile.mkdtemp(dir=r.work))
    for i, py in enumerate(files):
        try:
            py_compile.compile(str(py), cfile=str(cdir / f"{i}.pyc"), doraise=True)
        except py_compile.PyCompileError as e:
            bad.append(f"{py.relative_to(REPO)}: {e.msg.strip().splitlines()[-1]}")
    check(not bad, "syntax errors: " + "; ".join(bad))
    return f"{len(files)} files compile"


PIPELINE_MODULES = [
    "Models.training.train_ego_lanes_lite",
    "Models.training.ego_lanes_lite_trainer",
    "Models.training.lite_trainer_base",
    "Models.data_utils.lite_models.helpers.training",
    "Models.data_utils.lite_models.helpers.lanes",
    "Models.data_utils.lite_models.helpers.loss",
    "Models.data_utils.lite_models.helpers.optimizer",
    "Models.data_utils.lite_models.dataloaders.CurveLanesDataset",
    "Models.data_utils.lite_models.dataloaders.TUSimpleDataset",
    "Models.model_components.lite_models.UnetPlusPlus",
    "Models.model_components.lite_models.DeepLabv3Plus",
    "Models.model_components.ego_lanes_network",
    "Models.exports.convert_pytorch_to_onnx",
    "Models.exports.trace_pytorch_model",
    "Models.exports.lite_models.eval_egolaneslite",
    "Models.inference.ego_lanes_lite_infer",
    "Models.inference.ego_lanes_lite_infer_standalone",
    "Models.data_parsing.lite_models.curvelanes.convert_labelme_to_curvelanes",
    "Models.data_parsing.lite_models.curvelanes.process_curvelanes",
    "Models.data_parsing.lite_models.curvelanes.complete_labelwise",
    "Models.data_parsing.lite_models.curvelanes.copy_session_folders",
]


def s0_imports(r: Runner):
    code = (
        "import importlib, sys, traceback\n"
        f"mods = {PIPELINE_MODULES!r}\n"
        "bad = []\n"
        "for m in mods:\n"
        "    try: importlib.import_module(m)\n"
        "    except Exception as e: bad.append(f'{m}: {type(e).__name__}: {e}')\n"
        "print('\\n'.join(bad)); sys.exit(1 if bad else 0)\n"
    )
    p = r.sh("s0.4", [PY, "-c", code], expect_ok=False)
    check(p.returncode == 0, "import failures: " + p.stdout.strip().replace("\n", "; "))
    return f"{len(PIPELINE_MODULES)} pipeline modules import"


def s0_device(r: Runner):
    import torch
    if r.device == "cpu":
        return "forced CPU"
    check(torch.cuda.is_available(), "CUDA not available (rerun with --cpu)")
    return f"torch {torch.__version__}, {torch.cuda.get_device_name(0)}"


# --------------------------------------------------------------------------- #
# README command extraction
# --------------------------------------------------------------------------- #

README = REPO / "README_sapios.md"


def readme_sections():
    """{"2.3": [bash block, ...], ...} keyed by the '### N.M' heading the block sits under."""
    sections, cur, in_block, buf = {}, None, False, []
    for line in README.read_text().splitlines():
        if in_block:
            if line.strip().startswith("```"):
                in_block = False
                sections.setdefault(cur, []).append("\n".join(buf))
            else:
                buf.append(line)
            continue
        m = re.match(r"^###\s+(\d+\.\d+)\b", line)
        if m:
            cur = m.group(1)
        elif line.strip().startswith("```bash"):
            in_block, buf = True, []
    return sections


def readme_cmd(r, section, contains):
    """The README command in `section` containing `contains`, with placeholders swapped for fixtures."""
    blocks = [b for b in readme_sections().get(section, []) if contains in b]
    check(blocks, f"README section {section} has no bash block containing '{contains}'")
    text = blocks[0].replace("\\\n", " ")
    for key in sorted(r.subs, key=len, reverse=True):
        text = text.replace(key, str(r.subs[key]))
    check("/path/to" not in text and "TODO" not in text,
          f"README {section}: placeholder without a fixture mapping in: {' '.join(text.split())}")
    argv = shlex.split(text)
    if argv and argv[0] in ("python", "python3"):
        argv[0] = PY
    return argv


def s0_requirements_path(r: Runner):
    blocks = readme_sections().get("1.2", [])
    m = re.search(r"pip install -r (\S+)", "\n".join(blocks))
    check(m, "README 1.2 has no `pip install -r <file>` line")
    check((REPO / m.group(1)).is_file(), f"README 1.2 installs from {m.group(1)}, which does not exist")
    return f"README installs {m.group(1)}"


# --------------------------------------------------------------------------- #
# Stage 1: fixtures
# --------------------------------------------------------------------------- #

def s1_fixtures(r: Runner):
    raw = r.work / "raw_sessions"
    stats = fixtures.make_labelme_sessions(str(raw), n_sessions=6, images_per_session=6, gopro_sessions=1)
    r.ctx["raw_stats"] = stats
    r.ctx["infer_images"] = Path(fixtures.make_image_dir(str(r.work / "infer_images"), n=3))
    r.ctx["video"] = Path(fixtures.make_video(str(r.work / "video" / "drive.mp4"), n_frames=12))
    import cv2
    cap = cv2.VideoCapture(str(r.ctx["video"]))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    check(n == 12, f"fixture video has {n} frames, expected 12")
    r.subs.update({
        "/path/to/raw_sessions": raw,
        "/path/to/labelme_sessions": r.work / "labelme_sessions",
        "/path/to/CurveLanes": r.work / "CurveLanes",
        "/path/to/exports": r.work / "exports",
        "/path/to/images": r.ctx["infer_images"],
        "/path/to/video.mp4": r.ctx["video"],
        "/path/to/sample.jpg": sorted(r.ctx["infer_images"].iterdir())[0],
        "runs/inference/": f"{r.work / 'inference'}/readme_",
    })
    (r.work / "exports").mkdir(exist_ok=True)
    return (f"{stats['sessions']} raw sessions (images/ + Annotations/), {stats['valid_images']} annotated images "
            f"({stats['gopro_images']} at 2704x2028) + 3 edge cases; 3 images; 12-frame video")


# --------------------------------------------------------------------------- #
# Stage 2: raw sessions -> LabelMe sessions -> CurveLanes
# --------------------------------------------------------------------------- #

CONVERTER = "Models/data_parsing/lite_models/curvelanes/convert_labelme_to_curvelanes.py"


def s2_copy_sessions_readme(r: Runner):
    r.sh("s2.1", readme_cmd(r, "2.1", "copy_session_folders.py"))
    out = r.work / "labelme_sessions"
    sessions = sorted(p.parent for p in out.rglob("labels") if (p.parent / "images").is_dir())
    check(len(sessions) == r.ctx["raw_stats"]["sessions"],
          f"{len(sessions)} sessions with images/ + labels/, expected {r.ctx['raw_stats']['sessions']}")
    orphans = 0
    for sess in sessions:
        stems = {p.stem for p in (sess / "images").iterdir()}
        for js in (sess / "labels").glob("*.json"):
            orphans += int(js.stem not in stems)
    r.ctx["orphan_labels"] = orphans
    return f"{len(sessions)} sessions copied to images/ + labels/ ({orphans} label(s) without image kept)"


def _read_split(out: Path, split: str):
    lst = out / split / f"{split}.txt"
    check(lst.is_file(), f"missing {lst}")
    entries = [l.strip() for l in lst.read_text().splitlines() if l.strip()]
    for e in entries:
        check((out / split / e).is_file(), f"{split}.txt lists {e} but the image is missing")
        lbl = out / split / e.replace("images/", "labels/").replace(".jpg", ".lines.json")
        check(lbl.is_file(), f"label missing for {e}")
    return entries


def _parse_stat(stdout: str, label: str) -> int:
    m = re.search(re.escape(label) + r"\s*:\s*(\d+)", stdout)
    return int(m.group(1)) if m else -1


def s2_convert_readme(r: Runner):
    out = r.work / "CurveLanes"
    p = r.sh("s2.2", readme_cmd(r, "2.3", "convert_labelme_to_curvelanes.py"))
    splits = {s: _read_split(out, s) for s in ("train", "valid", "test")}
    n = {s: len(v) for s, v in splits.items()}
    check(n["train"] > 0 and n["valid"] > 0 and n["test"] > 0, f"empty split: {n}")
    all_names = [e for v in splits.values() for e in v]
    check(len(all_names) == len(set(all_names)), "same image appears in more than one split")
    check(any("gopro" in e for e in all_names), "GoPro session missing from the converted dataset")

    seen_ids = Counter()
    for split, entries in splits.items():
        for e in entries:
            lbl = json.loads((out / split / e.replace("images/", "labels/").replace(".jpg", ".lines.json")).read_text())
            for k in ("Lines", "LineLabels", "LineClassIds", "LaneClassMap"):
                check(k in lbl, f"{e}: label JSON missing '{k}'")
            check(len(lbl["Lines"]) == len(lbl["LineLabels"]) == len(lbl["LineClassIds"]), f"{e}: field length mismatch")
            check(lbl["LaneClassMap"] == {c: i for i, c in enumerate(LANE_CLASSES_8)}, f"{e}: unexpected LaneClassMap")
            for lab, cid in zip(lbl["LineLabels"], lbl["LineClassIds"]):
                check(LANE_CLASSES_8[cid] == lab, f"{e}: label {lab} has class id {cid}")
                seen_ids[cid] += 1
            for line in lbl["Lines"]:
                check(all(set(pt) == {"x", "y"} for pt in line), f"{e}: bad point format")
    check(set(seen_ids) == set(range(8)), f"not all 8 classes survived conversion: {sorted(seen_ids)}")

    check(_parse_stat(p.stdout, "Missing image file") == r.ctx["orphan_labels"],
          "labels without an image are not counted as missing images")
    check(_parse_stat(p.stdout, "Empty shapes list") == r.ctx["raw_stats"]["empty_shapes"],
          "edge case 'empty shapes' not counted")
    notes = _check_session_split(out, splits)
    check(not any("edge_single" in e for e in all_names), "single-shape image not filtered")
    check(_parse_stat(p.stdout, "Fewer than 2 raw shapes") == r.ctx["raw_stats"]["single_shape"],
          "single-shape edge case not reported")
    r.ctx["curvelanes"] = out
    r.ctx["splits"] = n
    r.ctx["split_images"] = {s: sorted(v) for s, v in splits.items()}
    return (f"train/valid/test = {n['train']}/{n['valid']}/{n['test']}; all 8 classes present; "
            f"stop lines kept; {notes}")


def _check_session_split(out: Path, splits):
    """Session mode: no session in two splits, and split_summary.json agrees with the lists."""
    sess = {s: {e.split("/")[-1].rsplit("_frame", 1)[0].rsplit("_edge", 1)[0] for e in v} for s, v in splits.items()}
    check(not (sess["train"] & sess["valid"]) and not (sess["train"] & sess["test"]) and not (sess["valid"] & sess["test"]),
          f"session leaked across splits: {sess}")
    summary_path = out / "split_summary.json"
    check(summary_path.is_file(), "split_summary.json not written")
    summary = json.loads(summary_path.read_text())
    check(summary.get("split_mode") == "session", f"split_summary.json split_mode={summary.get('split_mode')}")
    listed = {s: set(summary["splits"][s]["sessions"]) for s in splits}
    check(not (listed["train"] & listed["valid"]) and not (listed["train"] & listed["test"])
          and not (listed["valid"] & listed["test"]), f"split_summary.json lists a session in two splits: {listed}")
    for s, entries in splits.items():
        check(summary["splits"][s]["images"] == len(entries),
              f"split_summary.json says {summary['splits'][s]['images']} {s} images, {s}.txt has {len(entries)}")
        flat = {re.sub(r"[^A-Za-z0-9._-]", "_", x) for x in listed[s]}
        for e in entries:
            name = e.split("/")[-1]
            check(any(name.startswith(f + "_") for f in flat), f"{e} is in {s} but its session is not listed there")
    train_cls = summary["splits"]["train"]["images_per_class"]
    check(set(train_cls) == set(LANE_CLASSES_8), f"train split lacks classes: {sorted(set(LANE_CLASSES_8) - set(train_cls))}")
    return "sessions per split " + "/".join(str(len(listed[s])) for s in ("train", "valid", "test"))


def s2_convert_stratified(r: Runner):
    out = r.work / "CurveLanes_stratified"
    p = r.sh("s2.3", [PY, CONVERTER, "--input-dir", r.work / "labelme_sessions", "--output-dir", out,
                      "--split-mode", "stratified", "--include-stop-lines"])
    splits = {s: _read_split(out, s) for s in ("train", "valid", "test")}
    n = {s: len(v) for s, v in splits.items()}
    check(all(n.values()), f"empty split: {n}")
    all_names = [e for v in splits.values() for e in v]
    check(len(all_names) == len(set(all_names)), "same image appears in more than one split")
    check(not any("edge_single" in e for e in all_names), "single-shape image not filtered")
    check(_parse_stat(p.stdout, "Fewer than 2 raw shapes") == r.ctx["raw_stats"]["single_shape"],
          "single-shape edge case not reported")
    summary = json.loads((out / "split_summary.json").read_text())
    check(summary.get("split_mode") == "stratified", f"split_summary.json split_mode={summary.get('split_mode')}")
    r.ctx["split_images_stratified"] = {s: sorted(v) for s, v in splits.items()}
    return f"train/valid/test = {n['train']}/{n['valid']}/{n['test']}"


def s2_filter_consistency(r: Runner):
    a = {e for v in r.ctx["split_images"].values() for e in v}
    b = {e for v in r.ctx["split_images_stratified"].values() for e in v}
    check(a == b, f"session and stratified modes keep different images: only session {sorted(a - b)[:3]}, "
                  f"only stratified {sorted(b - a)[:3]}")
    return f"both split modes keep the same {len(a)} images"


def s2_convert_3class(r: Runner):
    out = r.work / "CurveLanes_3class"
    r.sh("s2.5", [PY, CONVERTER, "--input-dir", r.work / "labelme_sessions", "--output-dir", out,
                  "--class-mode", "3", "--split-mode", "stratified"])
    ids = Counter()
    for lbl in (out / "train" / "labels").glob("*.lines.json"):
        d = json.loads(lbl.read_text())
        ids.update(d["LineClassIds"])
        check("stop_line" not in d["LineLabels"], "stop_line kept although --include-stop-lines was not passed")
    check(set(ids) <= {0, 1, 2} and {0, 1} <= set(ids), f"unexpected 3-class ids: {dict(ids)}")
    return f"class-id histogram {dict(sorted(ids.items()))}"


# --------------------------------------------------------------------------- #
# Stage 3: process CurveLanes
# --------------------------------------------------------------------------- #

PROCESSOR = "Models/data_parsing/lite_models/curvelanes/process_curvelanes.py"


def _mask_classes(mask_path):
    import cv2
    import numpy as np
    bgr = cv2.imread(str(mask_path))
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.int32)
    codes = np.unique((rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2])
    colours = {((c >> 16) & 255, (c >> 8) & 255, c & 255) for c in codes.tolist()} - {(0, 0, 0)}
    return colours, rgb.shape[1], rgb.shape[0]


def s3_process_readme(r: Runner):
    from PIL import Image
    cl = r.ctx["curvelanes"]
    processed = cl / "processed"
    r.sh("s3.1", readme_cmd(r, "3.1", "process_curvelanes.py"))
    meta_path = processed / "annotated_lane_classes.json"
    check(meta_path.is_file(), "annotated_lane_classes.json not written")
    meta = json.loads(meta_path.read_text())
    img_dir, mask_dir = processed / "CURVELANES" / "image", processed / "CURVELANES" / "mask"
    check(img_dir.is_dir() and mask_dir.is_dir(),
          f"processed dir has {sorted(p.name for p in processed.iterdir())}, no CURVELANES/image + mask")
    images = sorted(p.name for p in img_dir.glob("*.jpg"))
    masks = sorted(p.stem for p in mask_dir.glob("*.png"))
    n_expected = r.ctx["splits"]["train"] + r.ctx["splits"]["valid"]
    check(len(images) == n_expected, f"{len(images)} images, expected train+valid = {n_expected}")
    check([Path(i).stem for i in images] == masks, "image and mask names differ")
    check(sorted(meta) == images, "annotated_lane_classes.json keys differ from the image names")

    sizes, mismatches = Counter(), []
    for name in images:
        w, h = Image.open(img_dir / name).size
        colours, mw, mh = _mask_classes(mask_dir / (Path(name).stem + ".png"))
        check((mw, mh) == (w, h), f"{name}: mask {mw}x{mh} vs image {w}x{h}")
        check(colours <= set(PALETTE_8), f"{name}: mask colours outside the 8-class palette")
        sizes[f"{w}x{h}"] += 1
        in_mask = {LANE_CLASSES_8[PALETTE_8.index(c)] for c in colours}
        if in_mask != set(meta[name]):
            mismatches.append(f"{name}: mask={sorted(in_mask)} meta={sorted(meta[name])}")
    check(not mismatches, "mask/metadata class mismatch: " + "; ".join(mismatches[:3]))
    check(set(sizes) == {"1920x1080"}, f"output sizes {dict(sizes)}; the GoPro preset should give 1920x1080")

    # splits.json: processed images keep the converter's train/valid assignment (train numbered first)
    splits_path = processed / "splits.json"
    check(splits_path.is_file(), "splits.json not written")
    splits = json.loads(splits_path.read_text())
    n_tr, n_va = r.ctx["splits"]["train"], r.ctx["splits"]["valid"]
    check(splits.get("train") == images[:n_tr] and splits.get("valid") == images[n_tr:n_tr + n_va],
          f"splits.json does not follow the converter's lists: train={len(splits.get('train', []))} "
          f"(expected {n_tr}), valid={len(splits.get('valid', []))} (expected {n_va})")
    r.ctx["processed"] = processed
    r.ctx["train_root"] = processed
    r.ctx["meta"] = meta
    r.ctx["processed_splits"] = splits
    return (f"{len(images)} image/mask pairs, all 1920x1080 (GoPro preset applied); masks match metadata; "
            f"splits.json train/valid = {n_tr}/{n_va}")


def s3_no_silent_overwrite(r: Runner):
    img_dir = r.ctx["processed"] / "CURVELANES" / "image"
    before = {p.name: p.stat().st_mtime_ns for p in img_dir.iterdir()}
    p = r.sh("s3.2", readme_cmd(r, "3.1", "process_curvelanes.py"), expect_ok=False)
    after = {p.name: p.stat().st_mtime_ns for p in img_dir.iterdir()}
    check(p.returncode != 0 and "--overwrite" in (p.stdout + p.stderr),
          "re-running into an existing output dir did not refuse with a hint about --overwrite")
    check(before == after, "existing images were modified")
    return "second run refuses without --overwrite; existing output untouched"


def s3_metadata_only(r: Runner):
    out = r.work / "processed_meta_only"
    r.sh("s3.3", [PY, PROCESSOR, "--dataset_dir", r.ctx["curvelanes"], "--output_dir", out, "--metadata_only"])
    meta = json.loads((out / "annotated_lane_classes.json").read_text())
    check(not (out / "CURVELANES").exists(), "--metadata_only wrote images")
    diff = [k for k in set(meta) | set(r.ctx["meta"]) if set(meta.get(k, [])) != set(r.ctx["meta"].get(k, []))]
    check(not diff, f"--metadata_only disagrees with the full run on {len(diff)} image(s), e.g. {sorted(diff)[:3]}")
    return f"{len(meta)} entries, identical to the full run"


def s3_path_with_images_substring(r: Runner):
    alt = r.work / "my_images_store" / "CurveLanes"
    shutil.copytree(r.ctx["curvelanes"], alt, ignore=shutil.ignore_patterns("processed", "debug_vis"))
    p = r.sh("s3.4", [PY, PROCESSOR, "--dataset_dir", alt, "--output_dir", alt / "processed",
                      "--no_visualization"], expect_ok=False)
    tail = (p.stderr.strip().splitlines() or ["?"])[-1]
    check(p.returncode == 0, f"fails when the dataset path contains 'images': {tail}")
    n = len(list((alt / "processed" / "CURVELANES" / "image").glob("*.jpg")))
    check(n == len(r.ctx["meta"]), f"{n} images written, expected {len(r.ctx['meta'])}")
    check(not (alt / "processed" / "CURVELANES" / "visualization").exists(), "--no_visualization still wrote previews")
    return "works under .../my_images_store/...; --no_visualization honoured"


# --------------------------------------------------------------------------- #
# Stage 4: dataset + training
# --------------------------------------------------------------------------- #

def smoke_cfg(r: Runner, base: str, name: str, wandb=True, **over):
    """
    wandb=True keeps experiment.wandb.enabled as shipped; the runner sets WANDB_MODE=disabled,
    so nothing is uploaded but the logger object exists (as in real training runs).
    """
    cfg = load_yaml(REPO / base)
    cfg["experiment"].update(name=name, output_dir=str(r.work / "runs"), device="cuda" if r.device != "cpu" else "cpu")
    cfg["experiment"]["wandb"]["enabled"] = bool(wandb)
    cfg["dataset"]["curvelanes_root"] = str(r.ctx["train_root"])
    cfg["dataloader"].update(batch_size=2, num_workers=2, prefetch_factor=2, persistent_workers=False)
    cfg["training"]["max_epochs"] = over.pop("max_epochs", 1)
    for k, v in over.items():
        node = cfg
        *path, last = k.split(".")
        for p in path:
            node = node.setdefault(p, {})
        node[last] = v
    return cfg


def s4_dataset(r: Runner):
    import numpy as np
    from Models.data_utils.lite_models.helpers.training import build_single_dataset
    cfg = load_yaml(REPO / "Models/config/EgoLanesLite.yaml")
    aug = cfg["dataset"]["augmentations"]
    out, out_shapes = [], []
    for mode in ("train", "val"):
        ds = build_single_dataset("curvelanes", str(r.ctx["train_root"]), aug_cfg=aug, mode=mode, data_type="LANE_DETECTION")
        check(len(ds) > 0, f"{mode}: empty")
        expected = r.ctx["processed_splits"]["train" if mode == "train" else "valid"]
        got = [Path(img).name for img, _ in ds.samples]
        check(got == expected, f"{mode}: dataset has {len(got)} images, not the {len(expected)} of splits.json "
                               f"(converter split not used)")
        s = ds[0]
        if mode == "train":
            H, W = aug["rescaling"]["height"], aug["rescaling"]["width"]
        else:  # validation keeps the source resolution, padded to a multiple of 32
            H, W = s["image"].shape[1:]
            check(H % 32 == 0 and W % 32 == 0, f"val: image {H}x{W} not divisible by 32")
        check(s["image"].shape == (3, H, W), f"{mode}: image shape {s['image'].shape}")
        check(s["gt"].shape == (aug["output_channels"], H, W), f"{mode}: gt shape {s['gt'].shape}")
        out_shapes.append(f"{mode} {W}x{H}")
        check(set(np.unique(s["gt"])) <= {0.0, 1.0}, f"{mode}: gt not binary")
        if mode == "train":
            # random_crop takes 800x416 windows at ~native scale, so some crops contain no lane at all
            n = min(16, len(ds))
            empty = sum(int(ds[i]["gt"].sum() == 0) for i in range(n))
            check(empty < n, f"train: all {n} augmented samples have an empty gt")
            out_shapes.append(f"{empty}/{n} train crops without lane pixels")
        else:
            check(s["gt"].sum() > 0, "val: gt is empty")
        out.append(f"{mode}={len(ds)}")
        if mode == "train":
            w = ds.build_sample_weights(cfg["dataloader"]["weighted_sampler"]["class_weights"],
                                        cfg["dataloader"]["weighted_sampler"]["min_weight"])
            floor = cfg["dataloader"]["weighted_sampler"]["min_weight"] / sum(cfg["dataloader"]["weighted_sampler"]["class_weights"].values())
            check(len(w) == len(ds), "weight count != dataset length")
            check(any(abs(x - floor) > 1e-12 for x in w), "every sample got the floor weight: metadata keys not matched")
    total = sum(int(x.split("=")[1]) for x in out)
    check(total == len(r.ctx["meta"]), f"{', '.join(out)} does not cover the {len(r.ctx['meta'])} processed images")
    return ", ".join(out) + f" samples ({', '.join(out_shapes)}); train/val follow the converter's session split"


def s4_scheduler_accum(r: Runner):
    import torch
    from Models.data_utils.lite_models.helpers.optimizer import build_scheduler
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([p], lr=1e-4)
    sched = build_scheduler({"type": "warmup_cosine", "warmup_steps": 0, "min_lr": 1e-6}, opt,
                            {"mode": "epoch", "max_epochs": 1, "grad_accum_steps": 2}, steps_per_epoch=100)
    # The trainer steps the scheduler once per optimizer update = 100 / grad_accum_steps.
    for _ in range(50):
        opt.step()
        sched.step()
    lr = opt.param_groups[0]["lr"]
    check(lr <= 1.5e-6,
          f"with grad_accum_steps=2 the cosine schedule ends at lr={lr:.2e} (~{lr/1e-4:.0%} of base) instead of "
          "min_lr=1e-6: build_scheduler counts micro-batches (len(train_loader)) but the scheduler steps once per "
          "optimizer update")


def s4_aug_config_applied(r: Runner):
    import warnings
    import albumentations as A
    import numpy as np
    from Models.data_utils.lite_models.augmentation.factory import build_aug

    def geometry(aug_cfg):
        aug = build_aug(data_type="LANE_DETECTION", cfg=aug_cfg, mode="train", pseudo_labeling=False)
        names = {"HorizontalFlip", "Affine", "Perspective", "RandomGridShuffle", "ShiftScaleRotate"}
        return [t for t in aug.transform.transforms if type(t).__name__ in names]

    warnings.filterwarnings("ignore")
    base = load_yaml(REPO / "Models/config/EgoLanesLite.yaml")["dataset"]["augmentations"]

    # 1) shipped values reach the transforms
    g = {type(t).__name__: t for t in geometry(base)}
    a, pz = base["affine_aug"], base["perspective_aug"]
    check(set(g) == {"HorizontalFlip", "Affine", "Perspective"}, f"geometric transforms {sorted(g)}")
    check(g["HorizontalFlip"].p == base["flip_prob"], "flip_prob not applied")
    aff = g["Affine"]
    check(aff.p == a["prob"] and tuple(aff.rotate) == tuple(a["rotate_deg"])
          and tuple(aff.scale["x"]) == tuple(a["scale_range"])
          and tuple(aff.translate_percent["x"]) == (-a["translate_percent"][0], a["translate_percent"][0])
          and tuple(aff.translate_percent["y"]) == (-a["translate_percent"][1], a["translate_percent"][1]),
          f"affine_aug not applied: p={aff.p} rotate={aff.rotate} scale={aff.scale} translate={aff.translate_percent}")
    check(g["Perspective"].p == pz["prob"] and tuple(g["Perspective"].scale) == (0.0, pz["distortion_scale"]),
          f"perspective_aug not applied: p={g['Perspective'].p} scale={g['Perspective'].scale}")

    # 2) switches work
    cfg = copy.deepcopy(base)
    cfg["flip_prob"] = 0.0
    cfg["affine_aug"]["enabled"] = False
    cfg["perspective_aug"]["enabled"] = False
    cfg["random_grid_shuffle"]["enabled"] = True
    g = [type(t).__name__ for t in geometry(cfg)]
    check(g == ["RandomGridShuffle"], f"after disabling flip/affine/perspective and enabling grid shuffle: {g}")

    # 3) typos are rejected instead of silently ignored
    cfg = copy.deepcopy(base)
    cfg["affine_aug"]["rotate"] = [-5, 5]
    try:
        geometry(cfg)
        raise CheckFailed("unknown field affine_aug.rotate was accepted silently")
    except ValueError:
        pass

    # 4) without the keys the pipeline is the one that used to be hard-coded
    cfg = {k: v for k, v in base.items() if k not in ("flip_prob", "affine_aug", "perspective_aug", "random_grid_shuffle")}
    old = [A.HorizontalFlip(p=0.5),
           A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.15, rotate_limit=3, border_mode=0, p=0.4),
           A.Perspective(scale=(0.02, 0.06), p=0.3)]
    names = [type(t).__name__ for t in geometry(cfg)]
    check(names == ["HorizontalFlip", "Affine", "Perspective"], f"default geometry {names}")
    # fresh instances: transforms owned by a ReplayCompose cannot be reused in a plain Compose
    new = build_aug(data_type="LANE_DETECTION", cfg=cfg, mode="train", pseudo_labeling=False)._build_geometric_transforms()
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (208, 400, 3), dtype=np.uint8)
    mask = np.zeros_like(img)
    mask[:, 150:155] = (240, 240, 240)
    for seed in range(100):
        x = A.Compose(old, seed=seed)(image=img, mask=mask)
        y = A.Compose(new, seed=seed)(image=img, mask=mask)
        check(np.array_equal(x["image"], y["image"]) and np.array_equal(x["mask"], y["mask"]),
              f"defaults differ from the previous hard-coded geometry (seed {seed})")

    # 5) no augmentation key in the shipped configs is ignored
    code = "\n".join(p.read_text() for p in (REPO / "Models" / "data_utils").rglob("*.py"))
    dead = sorted({k for name in ("EgoLanesLite.yaml", "EgoLanesLite_best_8class.yaml")
                   for k in load_yaml(REPO / "Models/config" / name)["dataset"]["augmentations"]
                   if f'"{k}"' not in code and f"'{k}'" not in code})
    check(not dead, f"augmentation keys no code reads: {dead}")
    return ("YAML values reach Flip/Affine/Perspective; switches, typo rejection ok; "
            "omitted keys reproduce the old pipeline on 100 seeds")


def _ckpt_dir(r: Runner, name):
    return r.work / "runs" / name / "checkpoints"


def _train(r: Runner, sid, cfg, name, argv=None):
    path = dump_yaml(cfg, r.work / "configs" / f"{name}.yaml")
    if argv is None:
        argv = [PY, "-m", "Models.training.train_ego_lanes_lite", "--config", path]
    p = r.sh(sid, argv, timeout=3600)
    losses = [float(x) for x in re.findall(r"\[VAL:curvelanes\] loss=([-\w.]+)", p.stdout)]
    check(losses, "no validation line in output")
    check(all(math.isfinite(x) for x in losses), f"non-finite validation loss {losses}")
    check("Training complete." in p.stdout, "trainer did not report completion")
    return p, losses


def s4_train_no_wandb(r: Runner):
    name = "smoke_nowandb"
    cfg = smoke_cfg(r, "Models/config/EgoLanesLite.yaml", name, wandb=False)
    _, losses = _train(r, "s4.3", cfg, name)
    check((_ckpt_dir(r, name) / "best.pth").is_file(), "best.pth missing")
    return f"1 epoch without W&B, val loss {losses[-1]:.4f}"


def s4_train_main(r: Runner):
    name = "smoke_main"
    cfg = smoke_cfg(r, "Models/config/EgoLanesLite.yaml", name)
    cfg_path = r.work / "configs" / f"{name}.yaml"
    dump_yaml(cfg, cfg_path)
    r.subs["Models/config/EgoLanesLite.yaml"] = cfg_path
    p, losses = _train(r, "s4.4", cfg, name, argv=readme_cmd(r, "4.2", "train_ego_lanes_lite"))
    ck = _ckpt_dir(r, name)
    check((ck / "best.pth").is_file() and (ck / "last.pth").is_file(), f"checkpoints missing in {ck}")
    check("[WeightedSampler]" in p.stdout, "weighted sampler not built although enabled")
    import torch
    c = torch.load(ck / "last.pth", map_location="cpu", weights_only=False)
    check({"model_state", "optimizer_state", "epoch", "step"} <= set(c), f"checkpoint keys {sorted(c)}")
    r.ctx["cfg_path"] = r.work / "configs" / f"{name}.yaml"
    r.ctx["best"] = ck / "best.pth"
    r.ctx["last"] = ck / "last.pth"
    r.ctx["train_stdout"] = p.stdout
    r.subs["/path/to/checkpoints/best.pth"] = ck / "best.pth"
    return f"1 epoch, val loss {losses[-1]:.4f}, {c['step']} optimizer steps, weighted sampler on"


def s4_train_alt_config(r: Runner):
    name = "smoke_best8"
    cfg = smoke_cfg(r, "Models/config/EgoLanesLite_best_8class.yaml", name)
    _, losses = _train(r, "s4.5", cfg, name)
    check((_ckpt_dir(r, name) / "best.pth").is_file(), "best.pth missing")
    return f"EgoLanesLite_best_8class.yaml: 1 epoch, val loss {losses[-1]:.4f}"


def s4_resume(r: Runner):
    name = "smoke_resume"
    cfg = smoke_cfg(r, "Models/config/EgoLanesLite.yaml", name, max_epochs=2,
                    **{"checkpoint.load_from": str(r.ctx["last"])})
    p, _ = _train(r, "s4.6", cfg, name)
    check("Resuming optimizer" in p.stdout, "did not resume optimizer/scheduler")
    check("Epoch 2/2" in p.stdout and "Epoch 1/2" not in p.stdout, "epoch counter not restored")
    check("Restored best mean mIoU" in p.stdout, "best mIoU not restored from the checkpoint")
    import torch
    before = float(torch.load(r.ctx["last"], map_location="cpu", weights_only=False)["best_metric"])
    after = float(torch.load(_ckpt_dir(r, name) / "last.pth", map_location="cpu", weights_only=False)["best_metric"])
    check(after >= before, f"best_metric went down on resume: {before} -> {after}")
    return f"resumed at epoch 2 with best mIoU {before:.4f} (now {after:.4f})"


def s4_best_metric_persisted(r: Runner):
    import torch
    c = torch.load(r.ctx["best"], map_location="cpu", weights_only=False)
    check("best_metric" in c, f"best.pth has no best_metric (keys {sorted(c)})")
    logged = [float(x) for x in re.findall(r"Mean mIoU across datasets = ([\d.]+)", r.ctx["train_stdout"])]
    check(logged, "no mean mIoU in the training log")
    check(abs(float(c["best_metric"]) - max(logged)) < 1e-4,
          f"best.pth best_metric={c['best_metric']} but the best logged mean mIoU is {max(logged)}")
    return f"best_metric {float(c['best_metric']):.4f} matches the log"


# --------------------------------------------------------------------------- #
# Stage 5: export
# --------------------------------------------------------------------------- #

def s5_onnx(r: Runner):
    out = r.work / "exports" / "ego_lanes_lite.onnx"
    r.sh("s5.1", readme_cmd(r, "5.1", "convert_pytorch_to_onnx"))
    check(out.is_file(), "ONNX file not written")
    import onnx
    m = onnx.load(str(out))
    onnx.checker.check_model(m)
    dims = [d.dim_value or d.dim_param for d in m.graph.output[0].type.tensor_type.shape.dim]
    r.ctx["onnx"] = out
    opset = {o.domain: o.version for o in m.opset_import}.get("", None)
    check(opset == 18, f"output dims {dims}, but the model is opset {opset}; expected 18 (the opset of the "
                       "trained exports under runs/training/)")
    return f"output dims {dims}, opset {opset}"


def s5_trace(r: Runner):
    out = r.work / "exports" / "ego_lanes_lite.pt"
    r.sh("s5.2", readme_cmd(r, "5.2", "trace_pytorch_model"))
    check(out.is_file(), "TorchScript file not written")
    r.ctx["ts"] = out


def s5_parity(r: Runner):
    import numpy as np
    import onnxruntime as ort
    import torch
    from Models.inference.ego_lanes_lite_infer import EgoLanesLiteInferModel
    cfg = load_yaml(r.ctx["cfg_path"])
    ref = EgoLanesLiteInferModel(cfg, str(r.ctx["best"]), device="cpu").model.eval()
    x = torch.randn(1, 3, 416, 800, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        y = ref(x)
        y = y[0] if isinstance(y, tuple) else y
    y = y.numpy()
    notes = [f"output {tuple(y.shape)}"]
    check(y.shape == (1, 8, 416, 800), f"PyTorch output shape {y.shape}, expected (1, 8, 416, 800)")

    sess = ort.InferenceSession(str(r.ctx["onnx"]), providers=["CPUExecutionProvider"])
    yo = sess.run(None, {sess.get_inputs()[0].name: x.numpy()})[0]
    d = float(np.abs(yo - y).max())
    agree = float(((yo > 0) == (y > 0)).mean())
    check(d < 1e-2 and agree > 0.999, f"ONNX vs PyTorch: max|diff|={d:.2e}, sign agreement {agree:.5f}")
    notes.append(f"ONNX max|diff| {d:.1e}")

    # batch>1 through the dynamic batch axis
    yo2 = sess.run(None, {sess.get_inputs()[0].name: np.concatenate([x.numpy()] * 2)})[0]
    check(yo2.shape[0] == 2, f"dynamic batch axis broken: {yo2.shape}")

    if "ts" in r.ctx:
        for dev in (["cpu", "cuda"] if r.device != "cpu" else ["cpu"]):
            try:
                ts = torch.jit.load(str(r.ctx["ts"]), map_location=dev).eval()
                with torch.no_grad():
                    yt = ts(x.to(dev))
                yt = (yt[0] if isinstance(yt, tuple) else yt).float().cpu().numpy()
            except Exception as e:
                raise CheckFailed(f"TorchScript on {dev} fails: {type(e).__name__}: {str(e).splitlines()[0]}")
            d = float(np.abs(yt - y).max())
            check(d < 5e-2, f"TorchScript ({dev}) vs PyTorch max|diff|={d:.2e}")
            notes.append(f"TorchScript/{dev} max|diff| {d:.1e}")
    return "; ".join(notes)


def s5_eval_readme(r: Runner):
    r.subs["runs/eval/"] = f"{r.work / 'eval'}/"
    p = r.sh("s5.4", readme_cmd(r, "5.3", "eval_egolaneslite"), timeout=900)
    m = re.search(r"=== Overall ===\s+Mean IoU\s*:\s*([\d.]+)\s+Pixel Acc\s*:\s*([\d.]+)\s+Val Loss\s*:\s*([\d.]+)", p.stdout)
    check(m, "no overall metrics printed")
    miou, loss = float(m.group(1)), float(m.group(3))
    t = re.findall(r"\[VAL:curvelanes\] loss=([\d.]+) \| mIoU=([\d.]+)", r.ctx["train_stdout"])
    check(t, "no validation line in the training log")
    t_loss, t_miou = float(t[-1][0]), float(t[-1][1])
    check(abs(loss - t_loss) < 1e-3 and abs(miou - t_miou) < 1e-3,
          f"eval (loss {loss}, mIoU {miou}) differs from training validation (loss {t_loss}, mIoU {t_miou})")
    vis = list((r.work / "eval" / "egolaneslite").glob("*.png"))
    check(vis, "no visualisations saved")
    return f"loss {loss:.4f}, mIoU {miou:.4f}: identical to the trainer's validation; {len(vis)} overlays"


def s5_eval_onnx(r: Runner):
    p = r.sh("s5.5", [PY, "-m", "Models.exports.lite_models.eval_egolaneslite", "--config", r.ctx["cfg_path"],
                      "--onnx", r.ctx["onnx"], "--out_dir", r.work / "eval" / "onnx", "--viz", "1"], timeout=900)
    check("validation images are resized" in p.stdout, "ONNX input size not applied to validation")
    m = re.search(r"=== Overall ===\s+Mean IoU\s*:\s*([\d.]+)", p.stdout)
    check(m, "no overall metrics printed")
    return f"mIoU {float(m.group(1)):.4f} at the ONNX input size"


# --------------------------------------------------------------------------- #
# Stage 6: inference
# --------------------------------------------------------------------------- #

STANDALONE = "Models.inference.ego_lanes_lite_infer_standalone"


def _check_image_outputs(r: Runner, out: Path):
    n_in = len(list(r.ctx["infer_images"].iterdir()))
    vis = list(out.glob("*_vis.png"))
    check(len(vis) == n_in, f"{len(vis)} visualisations for {n_in} images")
    lines = (out / "frame_lane_classes.jsonl").read_text().splitlines()
    check(len(lines) == n_in, f"{len(lines)} JSONL records for {n_in} images")
    return json.loads(lines[0])


def s6_images_readme(r: Runner):
    r.sh("s6.1", readme_cmd(r, "6.1", STANDALONE))
    rec = _check_image_outputs(r, r.work / "inference" / "readme_egolaneslite_images")
    return f"JSONL keys {sorted(rec)}"


def s6_images_render_modes(r: Runner):
    for render in ("mask", "both"):
        out = r.work / "inference" / f"images_onnx_{render}"
        r.sh("s6.2", [PY, "-m", STANDALONE, "--model", r.ctx["onnx"], "--backend", "onnx",
                      "--input_dir", r.ctx["infer_images"], "--output_dir", out, "--render", render])
        _check_image_outputs(r, out)
    return "render mask/both ok"


def s6_images_torchscript_cpu(r: Runner):
    out = r.work / "inference" / "images_ts_cpu"
    r.sh("s6.3", [PY, "-m", STANDALONE, "--model", r.ctx["ts"], "--backend", "torchscript", "--torch_device", "cpu",
                  "--input_dir", r.ctx["infer_images"], "--output_dir", out])
    _check_image_outputs(r, out)


def _video_frames(path):
    import cv2
    cap = cv2.VideoCapture(str(path))
    n = 0
    while cap.read()[0]:
        n += 1
    w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    cap.release()
    return n, (int(w), int(h))


def s6_video_readme(r: Runner):
    argv = readme_cmd(r, "6.2", STANDALONE)
    if r.device == "cpu" and "--torch_device" in argv:
        argv[argv.index("--torch_device") + 1] = "cpu"
    r.sh("s6.4", argv)
    out = r.work / "inference" / "readme_egolaneslite_video"
    vid = out / "drive_vis.mp4"
    check(vid.is_file(), f"no output video in {out}")
    n, size = _video_frames(vid)
    n_in, size_in = _video_frames(r.ctx["video"])
    check(n == n_in, f"output video has {n} frames, input {n_in}")
    check(size == size_in, f"output size {size}, expected source size {size_in}")
    recs = [json.loads(l) for l in (out / "drive_lane_classes.jsonl").read_text().splitlines()]
    check(len(recs) == n_in, f"{len(recs)} JSONL records for {n_in} frames")
    check("lane_lines" in recs[0], "--save_lane_lines_json did not add lane_lines")
    return f"TorchScript, {n} frames at {size[0]}x{size[1]}; JSONL keys {sorted(recs[0])}"


def s6_video_onnx(r: Runner):
    out = r.work / "inference" / "video_onnx"
    r.sh("s6.5", [PY, "-m", STANDALONE, "--model", r.ctx["onnx"], "--input_video", r.ctx["video"],
                  "--output_dir", out, "--save_resolution", "network"])
    n, size = _video_frames(out / "drive_vis.mp4")
    check(n == 12 and size == (800, 416), f"{n} frames at {size}, expected 12 at (800, 416)")
    return "auto backend from .onnx; --save_resolution network"


def s6_benchmark_readme(r: Runner):
    p = r.sh("s6.6", readme_cmd(r, "6.3", STANDALONE))
    lines = [l for l in p.stdout.splitlines() if "ms" in l.lower() or "fps" in l.lower()]
    check(lines, "benchmark printed no timing")
    return lines[-1].strip()[:120]


def s6_torch_infer(r: Runner):
    out = r.work / "inference" / "torch_infer"
    r.sh("s6.7", [PY, "-m", "Models.inference.ego_lanes_lite_infer", "-c", r.ctx["cfg_path"], "-k", r.ctx["best"],
                  "-i", r.ctx["infer_images"], "-o", out])
    files = list(out.iterdir()) if out.is_dir() else []
    check(files, "no outputs written")
    return f"{len(files)} files written"


# --------------------------------------------------------------------------- #
# Stage 7: auxiliary
# --------------------------------------------------------------------------- #

def s7_legacy_egolanes_export(r: Runner):
    import torch
    from Models.model_components.ego_lanes_network import EgoLanesNetwork
    ck = r.work / "exports" / "egolanes_random.pth"
    ck.parent.mkdir(parents=True, exist_ok=True)
    torch.save(EgoLanesNetwork().state_dict(), ck)
    out = r.work / "exports" / "egolanes.onnx"
    r.sh("s7.1", [PY, "-m", "Models.exports.convert_pytorch_to_onnx", "-n", "EgoLanes", "-p", ck, "-o", out])
    check(out.is_file(), "EgoLanes ONNX not written")
    ts_out = r.work / "exports" / "egolanes.pt"
    r.sh("s7.1", [PY, "-m", "Models.exports.trace_pytorch_model", "-n", "EgoLanes", "-p", ck, "-o", ts_out])
    check(ts_out.is_file(), "EgoLanes TorchScript not written")
    ref = EgoLanesNetwork()
    ref.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
    ref.eval()
    x = torch.randn(1, 3, 320, 640, generator=torch.Generator().manual_seed(0))
    ts = torch.jit.load(str(ts_out), map_location="cpu").eval()
    with torch.no_grad():
        d = float((ts(x) - ref(x)).abs().max())
    check(d < 1e-3, f"EgoLanes TorchScript vs EgoLanesNetwork max|diff|={d:.2e}")
    return f"ONNX + TorchScript (TorchScript max|diff| {d:.1e})"


def s7_cli_help(r: Runner):
    scripts = [
        "Models/data_parsing/lite_models/curvelanes/complete_labelwise.py",
        "Models/data_parsing/lite_models/curvelanes/create_annotations_labelme.py",
        "Models/data_parsing/lite_models/curvelanes/copy_session_folders.py",
    ]
    bad = []
    for s in scripts:
        p = r.sh("s7.2", [PY, s, "--help"], expect_ok=False)
        if p.returncode != 0:
            bad.append(f"{s}: {(p.stderr.strip().splitlines() or ['?'])[-1]}")
    check(not bad, "; ".join(bad))
    return f"{len(scripts)} helper CLIs parse --help"


# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workdir", default=None, help="Where fixtures and outputs go (default: a new temp dir)")
    ap.add_argument("--keep", action="store_true", help="Keep the work directory")
    ap.add_argument("--cpu", action="store_true", help="Force CPU")
    args = ap.parse_args()

    work = Path(args.workdir or tempfile.mkdtemp(prefix="egolanes_smoke_")).resolve()
    if work.exists() and any(work.iterdir()):
        sys.exit(f"work directory {work} is not empty")
    work.mkdir(parents=True, exist_ok=True)
    print(f"Repository : {REPO}\nWork dir   : {work}\nPython     : {PY}\n", flush=True)

    r = Runner(work, "cpu" if args.cpu else "cuda")
    R = r.run
    R("s0.1", "README 1.2 requirements file exists", lambda: s0_requirements_path(r))
    R("s0.2", "requirements cover third-party imports", lambda: s0_requirements_cover_imports(r))
    R("s0.3", "byte-compile Models/ and tests/", lambda: s0_byte_compile(r))
    R("s0.4", "import pipeline modules", lambda: s0_imports(r))
    R("s0.5", "compute device", lambda: s0_device(r))

    R("s1", "generate fixtures", lambda: s1_fixtures(r))

    R("s2.1", "README 2.1: copy raw sessions to images/ + labels/", lambda: s2_copy_sessions_readme(r), ["s1"])
    R("s2.2", "README 2.3: convert (8-class, session split, stop lines)", lambda: s2_convert_readme(r), ["s2.1"])
    R("s2.3", "convert: --split-mode stratified", lambda: s2_convert_stratified(r), ["s2.1"])
    R("s2.4", "convert: same images kept in session and stratified modes",
      lambda: s2_filter_consistency(r), ["s2.2", "s2.3"])
    R("s2.5", "convert: --class-mode 3", lambda: s2_convert_3class(r), ["s2.1"])

    R("s3.1", "README 3.1: process -> CURVELANES/image+mask + metadata", lambda: s3_process_readme(r), ["s2.2"])
    R("s3.2", "process: refuses to overwrite without --overwrite", lambda: s3_no_silent_overwrite(r), ["s3.1"])
    R("s3.3", "process: --metadata_only matches the full run", lambda: s3_metadata_only(r), ["s3.1"])
    R("s3.4", "process: dataset path containing 'images'", lambda: s3_path_with_images_substring(r), ["s3.1"])

    R("s4.1", "dataset + augmentations + weighted-sampler weights", lambda: s4_dataset(r), ["s3.1"])
    R("s4.2", "LR schedule length with grad accumulation", lambda: s4_scheduler_accum(r))
    R("s4.3", "train: wandb.enabled=false, 1 epoch (CLI)", lambda: s4_train_no_wandb(r), ["s3.1"])
    R("s4.4", "README 4.2: train EgoLanesLite.yaml (W&B offline), 1 epoch", lambda: s4_train_main(r), ["s3.1"])
    R("s4.5", "train: EgoLanesLite_best_8class.yaml, 1 epoch (CLI)", lambda: s4_train_alt_config(r), ["s3.1"])
    R("s4.6", "train: resume from last.pth", lambda: s4_resume(r), ["s4.4"])
    R("s4.7", "checkpoint stores the best metric", lambda: s4_best_metric_persisted(r), ["s4.4"])
    R("s4.8", "augmentation settings from the YAML are applied", lambda: s4_aug_config_applied(r))

    R("s5.1", "README 5.1: ONNX export", lambda: s5_onnx(r), ["s4.4"])
    R("s5.2", "README 5.2: TorchScript export", lambda: s5_trace(r), ["s4.4"])
    R("s5.3", "export: ONNX/TorchScript numerical parity", lambda: s5_parity(r), ["s5.1"])
    R("s5.4", "README 5.3: evaluate the checkpoint with --config", lambda: s5_eval_readme(r), ["s4.4"])
    R("s5.5", "evaluate the ONNX export with --config", lambda: s5_eval_onnx(r), ["s5.1"])

    R("s6.1", "README 6.1: ONNX inference on an image dir", lambda: s6_images_readme(r), ["s5.1"])
    R("s6.2", "infer: render mask / both", lambda: s6_images_render_modes(r), ["s5.1"])
    R("s6.3", "infer: TorchScript on CPU, image dir", lambda: s6_images_torchscript_cpu(r), ["s5.2"])
    R("s6.4", "README 6.2: TorchScript video inference + lane JSON", lambda: s6_video_readme(r), ["s5.2"])
    R("s6.5", "infer: ONNX video, network resolution", lambda: s6_video_onnx(r), ["s5.1"])
    R("s6.6", "README 6.3: benchmark", lambda: s6_benchmark_readme(r), ["s5.1"])
    R("s6.7", "infer: PyTorch checkpoint inference (ego_lanes_lite_infer)", lambda: s6_torch_infer(r), ["s4.4"])

    R("s7.1", "aux: legacy EgoLanes ONNX/TorchScript export", lambda: s7_legacy_egolanes_export(r))
    R("s7.2", "aux: data-parsing helper CLIs", lambda: s7_cli_help(r))

    counts = Counter(v["status"] for v in r.results.values())
    print("\n" + "=" * 78)
    for sid, v in r.results.items():
        print(f"{v['status']:4}  {sid:5}  {v['title']}")
    print("=" * 78)
    print("  ".join(f"{k}={counts.get(k, 0)}" for k in ("PASS", "FAIL", "WARN", "SKIP")))
    with open(work / "results.json", "w") as f:
        json.dump(r.results, f, indent=2)
    print(f"results: {work / 'results.json'}   logs: {r.logs}")

    if not args.keep and not args.workdir:
        shutil.rmtree(work, ignore_errors=True)
    sys.exit(1 if counts.get("FAIL") else 0)


if __name__ == "__main__":
    main()
