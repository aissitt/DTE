#!/usr/bin/env python3
"""Build YOLO det and seg datasets for the dte_curated_v1 official split.

Adapted from benchmark_rev2/scripts/build_yolo_data.py. Differences:
  - training data is every frame of every train-split scene of one regime
    (Jason-1, Clementine, ICESatB, ICESat-2), pooling the chaser and the four HILMI
    monitoring cameras; no splatting split is involved;
  - YOLO val is a contiguous 10% block per (scene, camera) sequence, seed 7;
  - class scheme is the six training classes of labeling_tools/component_classes.json
    (common.CLASS_NAMES); groups outside it are dropped;
  - seg_component is an alternative seg dataset with one polygon per CAD component built
    from annotations_coco.json (the grouped seg labels hold one line per mask fragment);
  - test images are not copied: a test index CSV lists every test / robustness
    image with its label paths, camera, scene and scenario metadata, and
    eval_yolo.py reads labels from the dataset directly.

Output (under --out, default baselines/yolo):
    <regime>/<task>/{train,val}/{images,labels}/ and <regime>/<task>/data.yaml
    test_index.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

from common import (CAMERAS, CLASS_NAMES, MANIFESTS, YOLO_ROOT, camera_dirs, class_remap,
                            component_annotations, read_manifest, scene_meta)

SEED = 7
VAL_FRAC = 0.10
TASKS = {"det": "labels_det_grouped", "seg": "labels_seg_grouped", "seg_component": None}


def component_label(ann_dir: Path, stem: str) -> str:
    """One YOLO seg line per CAD component: all contours of the component's COCO RLE mask
    joined into a single polygon with ultralytics' merge_multi_segment."""
    import cv2
    from pycocotools import mask as mask_utils
    from ultralytics.data.converter import merge_multi_segment
    out = []
    for cls, seg, _ in component_annotations(ann_dir).get(stem, []):
        rle = mask_utils.frPyObjects(seg, *seg["size"]) if isinstance(seg["counts"], list) else seg
        m = mask_utils.decode(rle).astype(np.uint8)
        H, W = m.shape
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        segs = [c.reshape(-1, 2).astype(float) for c in contours if len(c) >= 3]
        if not segs:
            continue
        if len(segs) > 1:
            segs = [np.concatenate(merge_multi_segment([s.reshape(-1).tolist() for s in segs]), axis=0)]
        pts = segs[0] / np.array([W, H])
        out.append(f"{cls} " + " ".join(f"{v:.6f}" for v in pts.reshape(-1)))
    return "\n".join(out) + "\n" if out else ""


def contiguous_val_split(names: list, val_frac: float, seed: int):
    n = len(names)
    if n < 2:
        return names, []
    val_size = max(1, int(n * val_frac))
    rng = np.random.RandomState(seed)
    start = rng.randint(0, n - val_size)
    val = set(names[start:start + val_size])
    return [f for f in names if f not in val], [f for f in names if f in val]


def remap_label_file(src: Path, remap: dict) -> str:
    if not src.is_file():
        return ""
    out = []
    for line in src.read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        new_cls = remap.get(int(parts[0]))
        if new_cls is None:
            continue
        out.append(f"{new_cls} {' '.join(parts[1:])}")
    return "\n".join(out) + "\n" if out else ""


def build_train(regime: str, scenes: list, out: Path, stats: dict, tasks: list):
    for task in tasks:
        label_subdir = TASKS[task]
        ydir = out / regime / task
        for split in ("train", "val"):
            (ydir / split / "images").mkdir(parents=True, exist_ok=True)
            (ydir / split / "labels").mkdir(parents=True, exist_ok=True)
        for scene_dir in scenes:
            for cam in CAMERAS:
                img_dir, ann_dir = camera_dirs(scene_dir, cam)
                remap = class_remap(ann_dir)
                names = sorted(p.name for p in img_dir.glob("*.png"))
                tr, va = contiguous_val_split(names, VAL_FRAC, SEED)
                for split, frames in (("train", tr), ("val", va)):
                    for fname in frames:
                        stem = Path(fname).stem
                        dst = f"{scene_dir.name}__{cam}__{stem}"
                        os.symlink(img_dir / fname, ydir / split / "images" / f"{dst}.png")
                        content = (component_label(ann_dir, stem) if label_subdir is None else
                                   remap_label_file(ann_dir / label_subdir / f"{stem}.txt", remap))
                        if content:
                            (ydir / split / "labels" / f"{dst}.txt").write_text(content)
                            stats[(regime, task, split, "labeled")] += 1
                        stats[(regime, task, split, "images")] += 1
        names_yaml = "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASS_NAMES))
        (ydir / "data.yaml").write_text(
            f"path: {ydir}\ntrain: train/images\nval: val/images\nnc: {len(CLASS_NAMES)}\nnames:\n{names_yaml}")


def write_test_index(test_sets: dict, out: Path, stats: dict):
    path = out / "test_index.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "scene", "rso", "orbit", "attitude", "dx_m", "start_time", "regime", "camera",
                    "viewpoint", "frame", "image", "det_label", "seg_label", "ann_dir"])
        for set_name, scenes in test_sets.items():
            for scene_dir in scenes:
                m = scene_meta(scene_dir)
                set_label = set_name
                if set_name == "robustness":
                    set_label = f"robustness_{scene_dir.parent.name}"
                for cam in CAMERAS:
                    img_dir, ann_dir = camera_dirs(scene_dir, cam)
                    for img in sorted(img_dir.glob("*.png")):
                        w.writerow([set_label, scene_dir.name, m["rso"], m["orbit"], m["attitude"], m["dx_m"],
                                    m["start_time"], m["regime"], cam,
                                    "chaser" if cam == "chaser" else "hilmi", img.stem, img,
                                    ann_dir / "labels_det_grouped" / f"{img.stem}.txt",
                                    ann_dir / "labels_seg_grouped" / f"{img.stem}.txt", ann_dir])
                        stats[(set_label, "test_images")] += 1
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=YOLO_ROOT)
    ap.add_argument("--train", nargs="*", default=None,
                    help="regime=manifest pairs; default both regimes' train manifests")
    ap.add_argument("--test", nargs="*", default=None,
                    help="set=manifest pairs; default physical_test, heuristic_test, robustness")
    ap.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS))
    args = ap.parse_args()

    train = dict(t.split("=", 1) for t in args.train) if args.train is not None else {
        r: str(MANIFESTS / f"scenes_{r}_train.txt") for r in ("physical", "heuristic")}
    test = dict(t.split("=", 1) for t in args.test) if args.test is not None else {
        "physical_test": str(MANIFESTS / "scenes_physical_test.txt"),
        "heuristic_test": str(MANIFESTS / "scenes_heuristic_test.txt"),
        "robustness": str(MANIFESTS / "robustness.txt")}

    if args.out.exists():
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True)
    stats = defaultdict(int)
    for regime, mf in train.items():
        scenes = read_manifest(mf)
        print(f"[train] {regime}: {len(scenes)} scenes from {mf}")
        build_train(regime, scenes, args.out, stats, args.tasks)
    test_sets = {k: read_manifest(v) for k, v in test.items() if Path(v).is_file()}
    idx = write_test_index(test_sets, args.out, stats)
    print(f"[test] index -> {idx}")
    for k in sorted(stats):
        print(f"  {'/'.join(k)}: {stats[k]}")


if __name__ == "__main__":
    main()
