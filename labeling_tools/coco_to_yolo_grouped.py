#!/usr/bin/env python3
"""Convert COCO annotations in images/<SEQ>/ to YOLO labels, merging classes into groups.

Outputs per sequence:
  - labels_det_grouped/<stem>.txt : "group_cls cx cy w h"        (YOLOv8 detection)
  - labels_seg_grouped/<stem>.txt : "group_cls x1 y1 x2 y2 ..."  (YOLOv8 segmentation)
  - classes_grouped.txt           : one group name per line, in index order
  - class_groups.csv              : original category_id/name -> (group_name, group_idx), then the full metadata

Which label each component gets is set by --class-set; see component_classes.py. The default merges instruments mounted
on the body into body. Re-run with another class set to relabel an existing COCO file without rendering again.

RLE segmentations are polygonized via pycocotools when available; otherwise only bbox is emitted.
"""

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Dict, List, Optional

from component_classes import CLASS_SETS, DEFAULT_CLASS_SET, META_FIELDS, label_for, box_group

# --- Optional pycocotools (for RLE -> polygons) ---
try:
    from pycocotools import mask as maskUtils  # type: ignore
    HAVE_COCO = True
except Exception:
    HAVE_COCO = False


# ---------------------- Helpers ----------------------

def _norm_bbox_xywh_to_yolo(x, y, w, h, W, H):
    cx = (x + w / 2.0) / W
    cy = (y + h / 2.0) / H
    return cx, cy, w / W, h / H

def _normalize_polygon_pixels_to_yolo(poly_xy: List[float], W: int, H: int) -> List[float]:
    # poly_xy in pixels [x1,y1,x2,y2,...] -> normalized [0,1]
    out = []
    for i, v in enumerate(poly_xy):
        out.append(v / (W if (i % 2 == 0) else H))
    return out

def _load_coco(p: Path) -> dict:
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)

def _merge_cocos(json_files: List[Path]) -> dict:
    cats_by_id, imgs_by_id, anns = {}, {}, []
    for jf in json_files:
        coco = _load_coco(jf)
        for c in coco.get("categories", []):
            cats_by_id[c["id"]] = c
        for im in coco.get("images", []):
            imgs_by_id[im["id"]] = im
        anns.extend(coco.get("annotations", []))
    return {
        "categories": sorted(cats_by_id.values(), key=lambda c: c["id"]),
        "images": list(imgs_by_id.values()),
        "annotations": anns,
    }

def _anns_by_image(coco: dict) -> Dict[int, List[dict]]:
    out: Dict[int, List[dict]] = {}
    for a in coco.get("annotations", []):
        out.setdefault(a["image_id"], []).append(a)
    return out

def _get_track_id(ann: dict) -> Optional[int]:
    for k in ("track_id", "instance_id", "identity", "id_in_video"):
        if k in ann:
            try:
                return int(ann[k])
            except Exception:
                try:
                    return int(str(ann[k]))
                except Exception:
                    return None
    return None

def _frame_key(im: dict):
    # prefer frame_id/frame_index, else natural-sort the filename
    import re
    if "frame_id" in im:
        try: return int(im["frame_id"])
        except Exception: pass
    if "frame_index" in im:
        try: return int(im["frame_index"])
        except Exception: pass
    s = im.get("file_name", "")
    return [int(t) if t.isdigit() else t.lower() for t in re.findall(r"\d+|\D+", s)]

# --- RLE -> polygons (approx) using pycocotools contours ---
def _rle_to_polygons(seg_rle: dict) -> List[List[float]]:
    """
    Convert a single RLE (compressed or uncompressed) or a list of RLEs into
    a list of polygon coordinate lists [x1,y1,x2,y2,...] in PIXELS.
    """
    if not HAVE_COCO:
        return []

    def _to_rle_obj(seg):
        if isinstance(seg, list):
            rles = [_to_rle_obj(s) for s in seg]
            return maskUtils.merge(rles, intersect=False)
        counts = seg.get("counts")
        size = seg.get("size")
        if isinstance(counts, list):
            h, w = int(size[0]), int(size[1])
            return maskUtils.frPyObjects(seg, h, w)
        else:
            return seg

    import cv2
    import numpy as np

    try:
        rle_obj = _to_rle_obj(seg_rle)
        m = maskUtils.decode(rle_obj)  # (H,W) or (H,W,N)
    except Exception:
        # malformed RLE counts etc; just emit no polygons
        return []
    if m.ndim == 3:
        m = (m.sum(axis=2) > 0).astype("uint8")
    else:
        m = (m > 0).astype("uint8")
    m = np.ascontiguousarray(m, dtype="uint8")
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    polys: List[List[float]] = []
    for cnt in contours:
        if cnt is None or len(cnt) < 3:
            continue
        cnt = cnt.squeeze(axis=1)  # (N,2)
        xy = cnt.astype(float).reshape(-1).tolist()  # flatten to [x1,y1,...]
        if len(xy) >= 6 and len(xy) % 2 == 0:
            polys.append(xy)
    return polys

# ---------------------- Core exporter ----------------------

def export_sequence_with_grouping(
    seq_dir: Path,
    rgb_dirname: str = "rgb",
    det_out_dirname: str = "labels_det_grouped",
    seg_out_dirname: str = "labels_seg_grouped",
    convert_rle_to_poly: bool = True,   # requires pycocotools
    coco_jsons: Optional[List[Path]] = None,
    output_dir: Optional[Path] = None,
    class_set: str = DEFAULT_CLASS_SET,
):
    rgb_dir = seq_dir / rgb_dirname
    if not rgb_dir.is_dir():
        return

    json_files = [Path(p) for p in (coco_jsons or [])]
    if not json_files:
        json_files = sorted(seq_dir.glob("*.json"))
    if not json_files:
        return

    coco = _merge_cocos(json_files)
    anns_by_img = _anns_by_image(coco)

    # group mapping: original cat -> group_name -> group_idx
    cat_id_to_name = {c["id"]: c.get("name", f"cat_{c['id']}") for c in coco.get("categories", [])}
    cat_by_id = {c["id"]: c for c in coco.get("categories", [])}
    group_name_for_cat = {cid: label_for(name, cat_by_id[cid], class_set) for cid, name in cat_id_to_name.items()}
    # deterministic group order (sorted by name)
    all_group_names = sorted(set(group_name_for_cat.values()))
    group_index = {g: i for i, g in enumerate(all_group_names)}

    # write classes_grouped.txt and class_groups.csv
    out_base = output_dir if output_dir is not None else seq_dir
    (out_base / det_out_dirname).mkdir(parents=True, exist_ok=True)
    (out_base / seg_out_dirname).mkdir(parents=True, exist_ok=True)
    (out_base / "classes_grouped.txt").write_text("\n".join(all_group_names) + "\n", encoding="utf-8")

    with (out_base / "class_groups.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        # Consumers read the first four columns by position, so new columns only go after them.
        w.writerow(["category_id", "class_name", "group_name", "group_index", *META_FIELDS])
        for cid, cname in sorted(cat_id_to_name.items()):
            gname = group_name_for_cat[cid]
            w.writerow([cid, cname, gname, group_index[gname], *[cat_by_id[cid].get(k, "") for k in META_FIELDS]])

    # stem -> path, so we can match images even when file_name doesn't line up exactly
    image_exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
    stem2img: Dict[str, Path] = {}
    for p in rgb_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in image_exts:
            stem2img[p.stem.lower()] = p

    images = {im["id"]: im for im in coco.get("images", [])}
    ordered_images = sorted(images.values(), key=_frame_key)

    num_det, num_seg = 0, 0
    for im in ordered_images:
        image_id = im["id"]
        file_name = im.get("file_name", "")
        W = int(im.get("width", 0)); H = int(im.get("height", 0))
        if W <= 0 or H <= 0 or not file_name:
            continue

        img_path = rgb_dir / file_name
        if not img_path.exists():
            alt = stem2img.get(Path(file_name).stem.lower())
            if alt is None:
                continue
            img_path = alt

        det_out = (out_base / det_out_dirname / img_path.name).with_suffix(".txt")
        seg_out = (out_base / seg_out_dirname / img_path.name).with_suffix(".txt")

        det_lines: List[str] = []
        seg_lines: List[str] = []

        for ann in _merge_box_groups(anns_by_img.get(image_id, []), cat_by_id, group_name_for_cat, class_set):
            cid = ann.get("category_id")
            if cid not in cat_id_to_name:
                continue
            gname = group_name_for_cat[cid]
            gidx = group_index[gname]

            # --- segmentation (prefer polygons; optionally convert RLE) ---
            seg = ann.get("segmentation")
            if isinstance(seg, list) and seg and all(isinstance(p, list) for p in seg):
                for poly in seg:
                    if len(poly) >= 6 and len(poly) % 2 == 0:
                        npoly_norm = _normalize_polygon_pixels_to_yolo(poly, W, H)
                        seg_lines.append(" ".join([str(gidx)] + [f"{v:.6f}" for v in npoly_norm]))
            elif convert_rle_to_poly and isinstance(seg, dict) and "counts" in seg and "size" in seg and HAVE_COCO:
                polys = _rle_to_polygons(seg)
                for poly_xy in polys:
                    if len(poly_xy) >= 6 and len(poly_xy) % 2 == 0:
                        npoly_norm = _normalize_polygon_pixels_to_yolo(poly_xy, W, H)
                        seg_lines.append(" ".join([str(gidx)] + [f"{v:.6f}" for v in npoly_norm]))
            # else: no usable segmentation

            # --- detection (bbox) ---
            bbox = ann.get("bbox")
            if bbox and len(bbox) == 4:
                cx, cy, nw, nh = _norm_bbox_xywh_to_yolo(*bbox, W, H)
                cx = min(max(cx, 0.0), 1.0); cy = min(max(cy, 0.0), 1.0)
                nw = min(max(nw, 0.0), 1.0); nh = min(max(nh, 0.0), 1.0)
                det_lines.append(f"{gidx} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        det_out.write_text("\n".join(det_lines), encoding="utf-8")
        seg_out.write_text("\n".join(seg_lines), encoding="utf-8")
        num_det += 1
        num_seg += 1

    print(f"[{seq_dir.name}] wrote grouped labels: det={num_det} files, seg={num_seg} files")
    if convert_rle_to_poly and not HAVE_COCO:
        print(f"[{seq_dir.name}] NOTE: pycocotools not found; RLE masks (if any) were not converted to polygons.")


# ---------------------- Shared boxes ----------------------

def _merge_box_groups(anns, cat_by_id, group_name_for_cat, class_set):
    """Turn the components of one shared box into a single annotation.

    Each component has its own mask colour, so a telescope fused into body would otherwise still get its own "body" box.
    component_classes.box_group decides what shares a box: the bus under fused and full, and fused_group under fused. Every
    other component stays one annotation, which is what makes each solar wing its own detection. kind and component keep
    every part apart. Satellites in one frame stay apart through the category's "target" field
    (Scene/labeling_pass.py multi_target_label_map).
    """
    kept, groups = [], {}
    for ann in anns:
        cid = ann.get("category_id")
        group = box_group(group_name_for_cat.get(cid), cat_by_id.get(cid), class_set)
        if group is None:
            kept.append(ann)
        else:
            groups.setdefault((cat_by_id[cid].get("target", 0), group), []).append(ann)
    for parts in groups.values():
        if len(parts) == 1:
            kept.append(parts[0])
            continue
        boxes = [p["bbox"] for p in parts if p.get("bbox") and len(p["bbox"]) == 4]
        merged = {**parts[0], "segmentation": _merge_segmentations([p.get("segmentation") for p in parts])}
        if boxes:
            x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
            x1, y1 = max(b[0] + b[2] for b in boxes), max(b[1] + b[3] for b in boxes)
            merged["bbox"] = [x0, y0, x1 - x0, y1 - y0]
        kept.append(merged)
    return kept


def _merge_segmentations(segs):
    """One mask from several: RLEs are unioned, polygon lists joined. None when they can't combine (no pycocotools, mixed)."""
    segs = [s for s in segs if s]
    if segs and all(isinstance(s, list) for s in segs):
        return [poly for s in segs for poly in s]
    if segs and all(isinstance(s, dict) and "counts" in s for s in segs) and HAVE_COCO:
        rles = [maskUtils.frPyObjects(s, *s["size"]) if isinstance(s["counts"], list) else s for s in segs]
        return maskUtils.merge(rles)
    return None


# ---------------------- CLI ----------------------

def main():
    ap = argparse.ArgumentParser(description="COCO â†’ YOLO with class merging (grouped indices, preserve orig_cid, track_id last).")
    ap.add_argument("--root", type=str, default="images", help="Parent folder containing sequence subfolders.")
    ap.add_argument("--coco", type=str, default=None, help="Path to a COCO json file to convert (single sequence).")
    ap.add_argument("--images-dir", type=str, default=None, help="Path to images folder (used with --coco).")
    ap.add_argument("--output-dir", type=str, default=None, help="Directory to write YOLO labels/classes into.")
    ap.add_argument("--rgb-dirname", type=str, default="rgb", help="RGB images subdir name.")
    ap.add_argument("--class-set", choices=CLASS_SETS, default=DEFAULT_CLASS_SET,
                    help="Which classes to label with. See component_classes.py.")
    ap.add_argument("--no-rle", action="store_true", help="Do NOT convert RLE masks to polygons (skip RLE segs).")
    args = ap.parse_args()

    if args.coco:
        coco_path = Path(args.coco)
        if not coco_path.exists():
            raise FileNotFoundError(f"COCO file not found: {coco_path}")
        img_dir = Path(args.images_dir) if args.images_dir else (coco_path.parent / args.rgb_dirname)
        if not img_dir.is_dir():
            raise FileNotFoundError(f"Images dir not found: {img_dir}")
        seq_dir = Path(args.root)
        out_dir = Path(args.output_dir) if args.output_dir else None
        export_sequence_with_grouping(
            seq_dir=seq_dir,
            rgb_dirname=img_dir.name,
            convert_rle_to_poly=(not args.no_rle),
            coco_jsons=[coco_path],
            output_dir=out_dir,
            class_set=args.class_set,
        )
        return

    root = Path(args.root)
    for seq_dir in sorted([p for p in root.iterdir() if p.is_dir()]):
        out_dir = Path(args.output_dir) if args.output_dir else None
        export_sequence_with_grouping(
            seq_dir=seq_dir,
            rgb_dirname=args.rgb_dirname,
            convert_rle_to_poly=(not args.no_rle),
            output_dir=out_dir,
            class_set=args.class_set,
        )

if __name__ == "__main__":
    main()
