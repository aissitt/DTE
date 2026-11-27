#!/usr/bin/env python3
"""
Overlay YOLO-seg polygons (labels_seg/*.txt) and optional MOT GT on all sequences in images/
and save per-sequence videos.

- Seg labels format (one line per polygon):
    class x1 y1 x2 y2 ... [track_id]
  (coords normalized to [0,1]; optional integer track_id is appended last)

- Output: <seq>/<seq>_overlay_seg.mp4
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple

from common import load_mot_gt, put_label

# ----------------- parsing & drawing -----------------

def load_yolo_seg_label_line(parts: List[str], W: int, H: int) -> Tuple[int, np.ndarray, int]:
    """
    parts: tokenized line from labels_seg file
    returns: (cls, polygon_points_int_xy, track_id_or_-1)
    """
    cls = int(parts[0])

    # tokens after class: 2n coords + optional track_id
    tokens = parts[1:]
    tid = -1
    # odd count -> trailing token is track_id
    if len(tokens) % 2 == 1:
        try:
            tid = int(round(float(tokens[-1])))
            tokens = tokens[:-1]
        except Exception:
            # not an int -> treat as coord
            pass

    # back to pixel coords
    coords = np.array(list(map(float, tokens)), dtype=np.float32)
    if coords.size < 6 or coords.size % 2 != 0:
        return cls, np.zeros((0, 2), dtype=np.int32), tid  # degenerate -> empty polygon

    xs = (coords[0::2] * W).astype(np.int32)
    ys = (coords[1::2] * H).astype(np.int32)
    poly = np.stack([xs, ys], axis=1)  # (N,2)

    return cls, poly, tid

def load_seg_file(seg_file: Path, W: int, H: int):
    """Load all polygons for one frame: returns list of (cls, poly_points, tid)."""
    out = []
    if not seg_file.exists():
        return out
    with seg_file.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            cls, poly, tid = load_yolo_seg_label_line(parts, W, H)
            if poly.shape[0] >= 3:  # at least a triangle
                out.append((cls, poly, tid))
    return out

def draw_transparent_polygon(img, poly: np.ndarray, fill_alpha: float = 0.3, edge_thickness: int = 2):
    """
    Draw a filled polygon with alpha and an outline on BGR image.
    """
    overlay = img.copy()
    # deterministic color hashed from vertex count
    color = (int((poly.shape[0]*37) % 256), int((poly.shape[0]*73) % 256), int((poly.shape[0]*131) % 256))

    cv2.fillPoly(overlay, [poly], color)
    cv2.addWeighted(overlay, fill_alpha, img, 1 - fill_alpha, 0, dst=img)
    cv2.polylines(img, [poly], isClosed=True, color=color, thickness=edge_thickness)
    return color

def make_video_for_sequence_segments(seq_dir: Path, fps: int = 10, draw_mot_gt: bool = True):
    rgb_dir = seq_dir / "rgb"
    seg_dir = seq_dir / "labels_seg"
    mot_gt_file = seq_dir / "MOT" / seq_dir.name / "gt" / "gt.txt"
    out_file = seq_dir / f"{seq_dir.name}_overlay_seg.mp4"

    frames = sorted([p for p in rgb_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
    if not frames:
        print(f"[{seq_dir.name}] no frames in {rgb_dir}")
        return

    # frame size + optional MOT GT
    first = cv2.imread(str(frames[0]))
    if first is None:
        print(f"[{seq_dir.name}] failed to read first frame: {frames[0]}")
        return
    H, W = first.shape[:2]
    mot_gt = load_mot_gt(mot_gt_file) if draw_mot_gt else {}

    writer = cv2.VideoWriter(str(out_file), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    for i, img_path in enumerate(frames, start=1):
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        # overlay segmentation polygons
        seg_file = seg_dir / (img_path.stem + ".txt")
        segs = load_seg_file(seg_file, W, H)
        for cls, poly, tid in segs:
            color = draw_transparent_polygon(img, poly, fill_alpha=0.35, edge_thickness=2)
            # label at the first vertex
            x0, y0 = int(poly[0, 0]), int(poly[0, 1])
            tag = f"SEG:{cls}"
            if tid >= 0:
                tag += f" ID={tid}"
            put_label(img, tag, x0, y0 - 6, color)

        # optional MOT GT boxes, in red
        if i in mot_gt:
            for tid, x, y, w, h in mot_gt[i]:
                x1, y1 = int(x), int(y)
                x2, y2 = int(x + w), int(y + h)
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
                put_label(img, f"GT ID={tid}", x1, y1 - 6, (0, 0, 255))

        writer.write(img)

    writer.release()
    print(f"[{seq_dir.name}] video saved → {out_file}")

# ----------------- main loop -----------------

def main():
    root = Path("images")
    fps = 10
    for seq_dir in sorted(root.iterdir()):
        if str(seq_dir)[7] == '.': continue
        if seq_dir.is_dir():
            make_video_for_sequence_segments(seq_dir, fps=fps, draw_mot_gt=True)

if __name__ == "__main__":
    main()
