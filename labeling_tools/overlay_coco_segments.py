#!/usr/bin/env python3
"""
Overlay COCO segmentations (polygons AND RLE) + optional MOT GT boxes
for every sequence under images/, writing <seq>_overlay_seg.mp4 per sequence.
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import cv2
import numpy as np

from common import color_for_id, load_mot_gt, put_label

# ---------- helpers ----------

def load_all_coco(seq_dir: Path) -> dict:
    merged = {"images": [], "annotations": [], "categories": []}
    cats_by_id, imgs_by_id = {}, {}
    for jf in sorted(seq_dir.glob("*.json")):
        with jf.open("r", encoding="utf-8") as f:
            coco = json.load(f)
        for c in coco.get("categories", []):
            cats_by_id[c["id"]] = c
        for im in coco.get("images", []):
            imgs_by_id[im["id"]] = im
        merged["annotations"].extend(coco.get("annotations", []))
    merged["categories"] = sorted(cats_by_id.values(), key=lambda c: c["id"])
    merged["images"] = list(imgs_by_id.values())
    return merged

def anns_by_image(coco: dict) -> Dict[int, List[dict]]:
    out: Dict[int, List[dict]] = {}
    for a in coco.get("annotations", []):
        out.setdefault(a["image_id"], []).append(a)
    return out

def natural_key(s: str):
    import re
    return [int(t) if t.isdigit() else t.lower() for t in re.findall(r"\d+|\D+", s)]

def frame_sort_key(im: dict):
    for k in ("frame_id", "frame_index"):
        if k in im:
            try:
                return int(im[k])
            except Exception:
                pass
    return natural_key(im.get("file_name", ""))

def get_track_id(ann: dict) -> Optional[int]:
    for k in ("track_id", "instance_id", "identity", "id_in_video"):
        if k in ann:
            try:
                return int(ann[k])
            except Exception:
                return None
    return None

def draw_mask_from_rle(img, rle, color, alpha=0.35, edge=2):
    """Decode COCO RLE (compressed, uncompressed, or list of RLEs) and draw it
    filled + contour onto the BGR img in place. color is (B,G,R), alpha the fill
    transparency, edge the outline thickness."""
    try:
        from pycocotools import mask as maskUtils
    except Exception as e:
        raise RuntimeError(
            "pycocotools is required for decoding RLE masks. "
            "Install with: pip install pycocotools"
        ) from e

    def _to_rle_obj(seg):
        # seg is a single RLE dict or a list of them
        if isinstance(seg, list):
            rles = [_to_rle_obj(s) for s in seg]
            return maskUtils.merge(rles, intersect=False)
        counts = seg.get("counts")
        size = seg.get("size")
        if isinstance(counts, list):  # uncompressed RLE
            h, w = int(size[0]), int(size[1])
            return maskUtils.frPyObjects(seg, h, w)
        else:  # compressed RLE
            return seg

    rle_obj = _to_rle_obj(rle)
    m = maskUtils.decode(rle_obj)  # (H,W) or (H,W,N)

    if m.ndim == 3:
        m = (m.sum(axis=2) > 0).astype(np.uint8)
    else:
        m = m.astype(np.uint8)

    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return

    overlay = img.copy()
    cv2.drawContours(overlay, contours, -1, color, thickness=cv2.FILLED)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, dst=img)
    cv2.drawContours(img, contours, -1, color, thickness=edge)

def draw_polygon(img: np.ndarray, poly: List[float], color: Tuple[int,int,int], W: int, H: int, alpha: float=0.35, edge: int=2):
    # poly: [x1,y1,...] already in pixels
    if len(poly) < 6 or len(poly) % 2 != 0:
        return
    xs = np.array(poly[0::2], dtype=np.float32)
    ys = np.array(poly[1::2], dtype=np.float32)
    pts = np.stack([xs, ys], axis=1).astype(np.int32)

    overlay = img.copy()
    cv2.fillPoly(overlay, [pts], color)
    cv2.addWeighted(overlay, alpha, img, 1-alpha, 0, dst=img)
    cv2.polylines(img, [pts], isClosed=True, color=color, thickness=edge)

def overlay_sequence_segments_from_coco(seq_dir: Path, fps: int = 10, draw_mot_gt: bool = True):
    rgb_dir = seq_dir / "rgb"
    frames = sorted([p for p in rgb_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
    if not frames:
        print(f"[{seq_dir.name}] no frames in {rgb_dir}")
        return

    coco = load_all_coco(seq_dir)
    by_img = anns_by_image(coco)
    images = {im["id"]: im for im in coco.get("images", [])}
    ordered = sorted(images.values(), key=frame_sort_key)
    id_to_frameidx = {im["id"]: i+1 for i, im in enumerate(ordered)}  # 1-based to match MOT

    # frame size from first image
    test = cv2.imread(str(frames[0]))
    if test is None:
        print(f"[{seq_dir.name}] cannot read first frame")
        return
    H, W = test.shape[:2]

    mot_gt = load_mot_gt(seq_dir / "MOT" / seq_dir.name / "gt" / "gt.txt") if draw_mot_gt else {}

    out_path = seq_dir / f"{seq_dir.name}_overlay_seg.mp4"
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    # filename stem -> path, for fallback lookup
    stem2path = {p.stem.lower(): p for p in frames}

    for im in ordered:
        file_name = im.get("file_name", "")
        img_path = rgb_dir / file_name
        if not img_path.exists():
            img_path = stem2path.get(Path(file_name).stem.lower())
            if img_path is None:
                continue

        img = cv2.imread(str(img_path))
        if img is None:
            continue

        # overlay COCO segmentations
        for ann in by_img.get(im["id"], []):
            tid = get_track_id(ann) or -1
            cls = ann.get("category_id", -1)
            # color by track id when present, else by class
            key = tid if tid >= 0 else cls
            color = color_for_id(int(key) if isinstance(key, int) else 0)

            seg = ann.get("segmentation")
            if isinstance(seg, list) and seg and all(isinstance(p, list) for p in seg):
                # polygon(s)
                for poly in seg:
                    draw_polygon(img, poly, color, W, H, alpha=0.35, edge=2)
                    x0 = int(poly[0]); y0 = int(poly[1])
                    tag = f"SEG:{cls}" + (f" ID={tid}" if tid >= 0 else "")
                    put_label(img, tag, x0, y0-6, color)
            elif isinstance(seg, dict) and "counts" in seg and "size" in seg:
                # RLE mask
                draw_mask_from_rle(img, seg, color, alpha=0.35, edge=2)
                # label at bbox corner if present
                if "bbox" in ann:
                    x, y, w, h = ann["bbox"]
                    tag = f"SEG:{cls}" + (f" ID={tid}" if tid >= 0 else "")
                    put_label(img, tag, int(x), int(y)-6, color)

        # optional MOT GT boxes (red)
        fidx = id_to_frameidx.get(im["id"], None)
        if draw_mot_gt and fidx is not None and fidx in mot_gt:
            for tid, x, y, w, h in mot_gt[fidx]:
                cv2.rectangle(img, (int(x), int(y)), (int(x+w), int(y+h)), (0,0,255), 2)
                put_label(img, f"GT ID={tid}", int(x), int(y)-6, (0,0,255))

        writer.write(img)

    writer.release()
    print(f"[{seq_dir.name}] video saved → {out_path}")

# ---------- main loop ----------

def main():
    root = Path("images")
    fps = 10
    for seq_dir in sorted(root.iterdir()):
        if str(seq_dir)[7] == '.': continue
        if seq_dir.is_dir():
            overlay_sequence_segments_from_coco(seq_dir, fps=fps, draw_mot_gt=True)

if __name__ == "__main__":
    main()
