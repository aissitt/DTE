"""Helpers shared by the overlay tools: one colour per id, one label style and one
MOT ground-truth reader, so the COCO, YOLO-seg and bbox overlays draw alike."""

from pathlib import Path
from typing import Dict, List, Tuple

import cv2


def color_for_id(identifier: int) -> Tuple[int, int, int]:
    """Deterministic BGR colour for an integer id."""
    return ((identifier * 47) % 256, (identifier * 97) % 256, (identifier * 149) % 256)


def put_label(img, text: str, x: int, y: int, color: Tuple[int, int, int]) -> None:
    cv2.putText(img, text, (int(x), max(0, int(y))), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


def load_mot_gt(mot_gt_file: Path) -> Dict[int, List[Tuple[int, float, float, float, float]]]:
    """MOT ground truth as {frame_idx (1-based): [(track_id, x, y, w, h), ...]}; {} when absent."""
    gt: Dict[int, List[Tuple[int, float, float, float, float]]] = {}
    if not Path(mot_gt_file).exists():
        return gt
    with open(mot_gt_file, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 6:
                continue
            try:
                frame, tid = int(parts[0]), int(parts[1])
                x, y, w, h = map(float, parts[2:6])
            except Exception:
                continue
            gt.setdefault(frame, []).append((tid, x, y, w, h))
    return gt
