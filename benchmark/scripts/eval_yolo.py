#!/usr/bin/env python3
"""Evaluate YOLO det / seg weights on the curated test and robustness images.

Adapted from benchmark_rev2/scripts/eval_perception.py (same pycocotools protocol,
conf=0.001, iou=0.6, maxDets=100). Differences: inference runs on the rendered test
images themselves (no splatting renders), images come from build_yolo_data.py's
test_index.csv, image sizes are read per image, segmentation predictions are scored
as full-resolution RLE masks, and metrics are reported for every subset of the
index (all, viewpoint, camera, orbit, attitude, scene and their combinations)
with per-class AP@0.5.

Output: one CSV row per (set, group_by, group_value) in --out, and the raw
predictions in --pred-out (JSON) so that further subsets can be scored offline
with --from-preds.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from common import CLASS_NAMES, class_remap, component_annotations

GROUPINGS = [
    (),
    ("viewpoint",),
    ("camera",),
    ("orbit",),
    ("attitude",),
    ("orbit", "attitude"),
    ("orbit", "attitude", "viewpoint"),
    ("scene",),
]


def load_index(path: Path, sets: list | None) -> list[dict]:
    rows = list(csv.DictReader(open(path)))
    if sets:
        rows = [r for r in rows if r["set"] in sets]
    return rows


def load_gt(rows: list[dict], task: str, seg_gt: str = "grouped"):
    remaps = {}
    images, anns = [], []
    for iid, r in enumerate(rows):
        with Image.open(r["image"]) as im:
            W, H = im.size
        images.append({"id": iid, "width": W, "height": H})
        ann_dir = r["ann_dir"]
        if task == "seg" and seg_gt == "component":
            for cls, seg, _ in component_annotations(Path(ann_dir)).get(r["frame"], []):
                rle = mask_utils.frPyObjects(seg, *seg["size"]) if isinstance(seg["counts"], list) else dict(seg)
                area = float(mask_utils.area(rle))
                if area <= 0:
                    continue
                if isinstance(rle["counts"], bytes):
                    rle["counts"] = rle["counts"].decode("ascii")
                anns.append({"image_id": iid, "category_id": cls, "segmentation": rle,
                             "bbox": mask_utils.toBbox(rle).tolist(), "area": area, "iscrowd": 0})
            continue
        if ann_dir not in remaps:
            remaps[ann_dir] = class_remap(Path(ann_dir))
        remap = remaps[ann_dir]
        lbl = Path(r["det_label"] if task == "det" else r["seg_label"])
        if not lbl.is_file():
            continue
        for line in lbl.read_text().splitlines():
            parts = line.split()
            if not parts:
                continue
            cls = remap.get(int(parts[0]))
            if cls is None:
                continue
            v = list(map(float, parts[1:]))
            if task == "det":
                cx, cy, w, h = v[:4]
                bw, bh = w * W, h * H
                if bw <= 0 or bh <= 0:
                    continue
                anns.append({"image_id": iid, "category_id": cls, "bbox": [(cx - w / 2) * W, (cy - h / 2) * H, bw, bh],
                             "area": bw * bh, "iscrowd": 0})
            else:
                poly = []
                for j in range(0, len(v) - 1, 2):
                    poly.extend([v[j] * W, v[j + 1] * H])
                if len(poly) < 6:
                    continue
                rle = mask_utils.merge(mask_utils.frPyObjects([poly], H, W))
                area = float(mask_utils.area(rle))
                if area <= 0:
                    continue
                x, y, bw, bh = mask_utils.toBbox(rle).tolist()
                anns.append({"image_id": iid, "category_id": cls, "segmentation": [poly], "bbox": [x, y, bw, bh],
                             "area": area, "iscrowd": 0})
    return images, anns


def predict(weights: str, rows: list[dict], task: str, conf: float, iou: float, batch: int, imgsz: int):
    from ultralytics import YOLO
    model = YOLO(weights)
    dets = []
    chunk = 512
    for s in range(0, len(rows), chunk):
        paths = [r["image"] for r in rows[s:s + chunk]]
        results = (res for b in range(0, len(paths), batch)
                   for res in model.predict(source=paths[b:b + batch], conf=conf, iou=iou, imgsz=imgsz,
                                            batch=batch, max_det=300, retina_masks=(task == "seg"),
                                            verbose=False, save=False, stream=True))
        for k, res in enumerate(results):
            iid = s + k
            boxes = res.boxes
            if boxes is None or len(boxes) == 0:
                continue
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            masks = None
            if task == "seg" and res.masks is not None:
                masks = res.masks.data.cpu().numpy().astype(np.uint8)
            for j in range(len(xyxy)):
                x1, y1, x2, y2 = map(float, xyxy[j])
                d = {"image_id": iid, "category_id": int(clss[j]), "bbox": [x1, y1, x2 - x1, y2 - y1],
                     "score": float(confs[j])}
                if masks is not None and j < len(masks):
                    rle = mask_utils.encode(np.asfortranarray(masks[j]))
                    rle["counts"] = rle["counts"].decode("ascii")
                    d["segmentation"] = rle
                dets.append(d)
        import torch
        peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
        print(f"  predicted {min(s + chunk, len(rows))}/{len(rows)} images, {len(dets)} detections, peak {peak:.1f} GiB", flush=True)
    return dets


def coco_eval(images, anns, dets, image_ids, iou_type):
    ids = set(image_ids)
    gt = COCO()
    gt.dataset = {"images": [images[i] for i in image_ids],
                  "annotations": [dict(a, id=n + 1) for n, a in enumerate(x for x in anns if x["image_id"] in ids)],
                  "categories": [{"id": i, "name": n} for i, n in enumerate(CLASS_NAMES)]}
    with contextlib.redirect_stdout(io.StringIO()):
        gt.createIndex()
    n_gt = len(gt.dataset["annotations"])
    if n_gt == 0:
        return float("nan"), float("nan"), {}, 0
    sub = [d for d in dets if d["image_id"] in ids]
    if iou_type == "segm":
        sub = [d for d in sub if "segmentation" in d]
    if not sub:
        return 0.0, 0.0, {}, n_gt
    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(sub)
        ev = COCOeval(gt, dt, iou_type)
        ev.params.imgIds = sorted(ids)
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    prec = ev.eval["precision"]
    per_class = {}
    for k, cid in enumerate(ev.params.catIds):
        p = prec[0, :, k, 0, 2]
        p = p[p > -1]
        if p.size:
            per_class[CLASS_NAMES[cid]] = float(p.mean())
    return float(ev.stats[1]), float(ev.stats[0]), per_class, n_gt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=None)
    ap.add_argument("--from-preds", default=None, help="score a saved prediction JSON instead of running inference")
    ap.add_argument("--task", choices=["det", "seg"], required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--sets", nargs="*", default=None)
    ap.add_argument("--model-tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pred-out", default=None)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.6)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--seg-gt", nargs="+", default=["grouped", "component"], choices=["grouped", "component"],
                    help="seg ground truth: grouped = labels_seg_grouped polygons (one instance per polygon), "
                         "component = annotations_coco.json RLE (one instance per CAD component)")
    args = ap.parse_args()

    rows = load_index(Path(args.index), args.sets)
    print(f"[eval] {args.model_tag} {args.task}: {len(rows)} images, sets={sorted(set(r['set'] for r in rows))}")
    gt_variants = ["grouped"] if args.task == "det" else args.seg_gt
    gts = {}
    for g in gt_variants:
        gts[g] = load_gt(rows, args.task, g)
        print(f"[eval] gt={g}: {len(gts[g][1])} GT instances")
    if args.from_preds:
        dets = json.load(open(args.from_preds))
    else:
        dets = predict(args.weights, rows, args.task, args.conf, args.iou, args.batch, args.imgsz)
        if args.pred_out:
            Path(args.pred_out).parent.mkdir(parents=True, exist_ok=True)
            json.dump(dets, open(args.pred_out, "w"))

    iou_type = "bbox" if args.task == "det" else "segm"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "task", "gt", "set", "group_by", "group_value", "n_images", "n_gt", "map50", "map50_95"]
                   + [f"ap50_{c}" for c in CLASS_NAMES])
        by_set = defaultdict(list)
        for iid, r in enumerate(rows):
            by_set[r["set"]].append(iid)
        for (gname, (images, anns)), (set_name, set_ids) in [(g, s) for g in gts.items() for s in sorted(by_set.items())]:
            for keys in GROUPINGS:
                groups = defaultdict(list)
                for iid in set_ids:
                    groups[tuple(rows[iid][k] for k in keys)].append(iid)
                for gval, ids in sorted(groups.items()):
                    m50, m5095, pc, n_gt = coco_eval(images, anns, dets, ids, iou_type)
                    w.writerow([args.model_tag, args.task, gname, set_name, "+".join(keys) or "all", "+".join(gval) or "all",
                                len(ids), n_gt, f"{m50:.4f}", f"{m5095:.4f}"]
                               + [f"{pc[c]:.4f}" if c in pc else "" for c in CLASS_NAMES])
                    if not keys:
                        print(f"[result] {args.model_tag} gt={gname} {set_name}: mAP50={m50:.4f} mAP50-95={m5095:.4f} "
                              f"n_img={len(ids)} n_gt={n_gt}")
    print(f"[eval] wrote {args.out}")


if __name__ == "__main__":
    main()
