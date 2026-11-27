#!/usr/bin/env python3
"""
Overlay YOLO detection + MOT ground truth on all sequences in images/
and save per-sequence videos.
"""

import cv2
from pathlib import Path

# ----------------- helpers -----------------

def load_yolo_labels(label_file: Path):
    """YOLO txt file → list of (cls, cx, cy, w, h, track_id)."""
    labels = []
    if not label_file.exists():
        return labels
    with open(label_file, "r") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            cls = int(parts[0])
            if len(parts) >= 6:  # trailing track_id present
                cx, cy, w, h = map(float, parts[1:5])
                tid = int(parts[5])
            else:
                cx, cy, w, h = map(float, parts[1:5])
                tid = -1
            labels.append((cls, cx, cy, w, h, tid))
    return labels

def overlay_labels(img, labels, W, H, color=(0,255,0), name="DET"):
    """Draw bounding boxes with IDs."""
    for cls, cx, cy, w, h, tid in labels:
        x1 = int((cx - w/2) * W)
        y1 = int((cy - h/2) * H)
        x2 = int((cx + w/2) * W)
        y2 = int((cy + h/2) * H)
        cv2.rectangle(img, (x1,y1), (x2,y2), color, 2)
        label = f"{name}:{cls}"
        if tid >= 0:
            label += f" ID={tid}"
        cv2.putText(img, label, (x1, max(0,y1-5)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, color, 1, cv2.LINE_AA)

def make_video_for_sequence(seq_dir: Path, fps=10):
    rgb_dir = seq_dir / "rgb"
    det_dir = seq_dir / "labels_det"
    mot_file = seq_dir / "MOT" / seq_dir.name / "gt" / "gt.txt"
    out_file = seq_dir / f"{seq_dir.name}_overlay.mp4"

    frames = sorted([p for p in rgb_dir.iterdir() if p.suffix.lower() in [".jpg",".png"]])
    if not frames:
        print(f"[{seq_dir.name}] no frames found in {rgb_dir}")
        return

    # load MOT GT if present
    mot_gt = {}
    if mot_file.exists():
        with open(mot_file, "r") as f:
            for line in f:
                frame, tid, x, y, w, h, *_ = line.strip().split(",")
                frame, tid = int(frame), int(tid)
                x,y,w,h = map(float, (x,y,w,h))
                mot_gt.setdefault(frame, []).append((tid, x,y,w,h))

    H, W = cv2.imread(str(frames[0])).shape[:2]
    writer = cv2.VideoWriter(str(out_file), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W,H))

    for i, img_path in enumerate(frames, start=1):
        img = cv2.imread(str(img_path))
        # detection boxes
        det_file = det_dir / (img_path.stem + ".txt")
        labels = load_yolo_labels(det_file)
        overlay_labels(img, labels, W, H, (0,255,0), "DET")

        # MOT GT
        # if i in mot_gt:
        #     for tid,x,y,w,h in mot_gt[i]:
        #         x1,y1 = int(x), int(y)
        #         x2,y2 = int(x+w), int(y+h)
        #         cv2.rectangle(img, (x1,y1), (x2,y2), (0,0,255), 2)
        #         cv2.putText(img, f"GT ID={tid}", (x1, max(0,y1-5)),
        #                     cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1, cv2.LINE_AA)

        writer.write(img)

    writer.release()
    print(f"[{seq_dir.name}] video saved → {out_file}")

# ----------------- main loop -----------------

def main():
    root = Path("images")
    for seq_dir in sorted(root.iterdir()):
        if str(seq_dir)[7] == '.': continue
        if seq_dir.is_dir():
            make_video_for_sequence(seq_dir, fps=10)

if __name__ == "__main__":
    main()
