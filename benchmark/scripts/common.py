"""Paths, scene discovery and class scheme shared by the benchmark scripts.

DTE_DATA is the curated dataset root; DTE_BENCH_WORK holds every benchmark output
(default: DTE_DATA/baselines)."""

from __future__ import annotations

import json
import os
from pathlib import Path

DATA_ROOT = Path(os.environ["DTE_DATA"]) if os.environ.get("DTE_DATA") else None
BASE = Path(os.environ.get("DTE_BENCH_WORK") or (DATA_ROOT / "baselines" if DATA_ROOT else "."))
SPLIT_DIR = Path(__file__).resolve().parents[1] / "split"
MANIFESTS = BASE / "manifests"
YOLO_ROOT = BASE / "yolo"
HLOC_ROOT = BASE / "hloc"
HLOC_STAGE = BASE / "hloc_stage"
SPLAT_ROOT = BASE / "splat"
RESULTS = BASE / "results"

REGIMES = ("physical", "heuristic")
SPLITS = ("train", "test")
ROBUSTNESS_TAGS = ("dist1.5x", "dist2x", "t+3mo", "t+6mo")

CAMERAS = ("chaser", "hilmi_vbar_fwd", "hilmi_vbar_aft", "hilmi_hbar_pos", "hilmi_hbar_neg")

CLASS_NAMES = ["antenna", "body", "instrument", "solar", "startracker", "thruster"]
CLASS_INDEX = {n: i for i, n in enumerate(CLASS_NAMES)}


def scene_meta(scene_dir: Path) -> dict:
    meta = json.loads((scene_dir / "run_metadata.json").read_text())
    orbit = meta.get("orbit", {})
    render = meta.get("render", {})
    mode = str(orbit.get("rso_attitude_mode", "lvlh")).lower()
    if mode == "tumble":
        rate = max(abs(float(orbit.get(f"rso_tumble_rate_{a}_deg_min", 0) or 0)) for a in "xyz")
        attitude = f"tumble{rate:g}dpm"
    else:
        attitude = mode
    return {
        "scene": scene_dir.name,
        "rso": orbit.get("RSO_name", scene_dir.name.split("_")[0]),
        "orbit": orbit.get("inspection_orbit", ""),
        "attitude": attitude,
        "dx_m": orbit.get("delta_x_m", orbit.get("delta_x", "")),
        "start_time": orbit.get("start_time", ""),
        "regime": "physical" if render.get("use_brdf", False) else "heuristic",
    }


def camera_dirs(scene_dir: Path, cam: str) -> tuple[Path, Path]:
    return scene_dir / f"{cam}_images", scene_dir / f"{cam}_annotations"


def scene_complete(scene_dir: Path) -> tuple[bool, str]:
    if not (scene_dir / "run_metadata.json").is_file():
        return False, "no run_metadata.json"
    for cam in CAMERAS:
        img, ann = camera_dirs(scene_dir, cam)
        if not img.is_dir() or not any(img.glob("*.png")):
            return False, f"{cam}: no images"
        if not (ann / "classes_grouped.txt").is_file():
            return False, f"{cam}: no classes_grouped.txt"
        if not (ann / "labels_det_grouped").is_dir() or not (ann / "labels_seg_grouped").is_dir():
            return False, f"{cam}: no grouped labels"
    if not (scene_dir / "transforms_body.json").is_file():
        return False, "no transforms_body.json"
    return True, "ok"


def _data_root() -> Path:
    if DATA_ROOT is None:
        raise SystemExit("set DTE_DATA to the curated dataset root")
    return DATA_ROOT


def split_scenes(name: str) -> list[str]:
    return [l.strip() for l in (SPLIT_DIR / f"{name}.txt").read_text().splitlines() if l.strip()]


def list_scene_dirs(regime: str | None = None, split: str | None = None, robustness: bool = False) -> list[Path]:
    if robustness:
        roots = [_data_root() / "robustness" / t for t in ROBUSTNESS_TAGS]
    else:
        roots = [_data_root() / r / s for r in (REGIMES if regime is None else (regime,))
                 for s in (SPLITS if split is None else (split,))]
    out = []
    for root in roots:
        if root.is_dir():
            out.extend(sorted(p for p in root.iterdir() if p.is_dir()))
    return out


def class_remap(ann_dir: Path) -> dict:
    names = [n.strip() for n in (ann_dir / "classes_grouped.txt").read_text().splitlines() if n.strip()]
    return {i: CLASS_INDEX.get(n) for i, n in enumerate(names)}


def read_manifest(path: Path) -> list[Path]:
    return [Path(l.strip()) for l in Path(path).read_text().splitlines() if l.strip()]


_COCO_CACHE: dict = {}


def component_annotations(ann_dir: Path) -> dict:
    """Per-image component instances from annotations_coco.json, grouped classes.

    Returns {image_stem: [(class_index, rle_dict, bbox_xywh), ...]} with one entry per
    CAD component (the COCO annotation), classes mapped through class_groups.csv onto
    CLASS_NAMES; components whose group is outside CLASS_NAMES are dropped.
    """
    key = str(ann_dir)
    if key in _COCO_CACHE:
        return _COCO_CACHE[key]
    import csv as _csv
    groups = {}
    with open(Path(ann_dir) / "class_groups.csv") as f:
        for r in _csv.DictReader(f):
            groups[int(r["category_id"])] = CLASS_INDEX.get(r["group_name"].strip())
    coco = json.loads((Path(ann_dir) / "annotations_coco.json").read_text())
    stems = {im["id"]: Path(im["file_name"]).stem for im in coco["images"]}
    out: dict = {s: [] for s in stems.values()}
    for a in coco["annotations"]:
        cls = groups.get(a["category_id"])
        seg = a.get("segmentation")
        if cls is None or not isinstance(seg, dict):
            continue
        out[stems[a["image_id"]]].append((cls, seg, a["bbox"]))
    _COCO_CACHE.clear()
    _COCO_CACHE[key] = out
    return out
