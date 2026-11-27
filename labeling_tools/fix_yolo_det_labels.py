#!/usr/bin/env python3
"""Sanitize YOLO detection labels in a pooled dataset: clamp coords to [0,1],
drop malformed/degenerate boxes. Rewrites labels/{train,val,test} in place."""
import sys, math
from pathlib import Path

def is_finite(x):
    try:
        return math.isfinite(float(x))
    except Exception:
        return False

def clean_label_line(tokens):
    # need at least: class cx cy w h  (extra trailing track_id is dropped)
    if len(tokens) < 5:
        return None
    try:
        cls = int(float(tokens[0]))
        cx, cy, w, h = map(float, tokens[1:5])
    except Exception:
        return None
    # clamp to [0,1] and drop degenerate/non-finite boxes
    cx = min(max(cx, 0.0), 1.0)
    cy = min(max(cy, 0.0), 1.0)
    w  = min(max(w,  0.0), 1.0)
    h  = min(max(h,  0.0), 1.0)
    if w <= 0 or h <= 0:
        return None
    if not all(is_finite(v) for v in (cx, cy, w, h)):
        return None
    return f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"

def clean_label_file(p: Path):
    txt = p.read_text(encoding="utf-8", errors="ignore")
    lines_in  = [ln.strip() for ln in txt.splitlines()]
    lines_out = []
    dropped = 0
    for ln in lines_in:
        if not ln:
            continue
        toks = ln.split()
        cleaned = clean_label_line(toks)
        if cleaned is None:
            dropped += 1
        else:
            lines_out.append(cleaned)
    # empty file is a valid (all-negative) label
    p.write_text("\n".join(lines_out) + ("\n" if lines_out else ""), encoding="utf-8")
    return len(lines_in), len(lines_out), dropped

def main():
    if len(sys.argv) < 2:
        print("Usage: python fix_yolo_det_labels.py /path/to/yolo_dataset")
        sys.exit(1)
    root = Path(sys.argv[1]).resolve()
    if not root.exists():
        print(f"Not found: {root}")
        sys.exit(2)
    label_dirs = [root/"labels/train", root/"labels/val", root/"labels/test"]
    label_dirs = [d for d in label_dirs if d.exists()]
    total, kept, drop, files = 0, 0, 0, 0
    for d in label_dirs:
        for p in d.rglob("*.txt"):
            files += 1
            li, lo, ld = clean_label_file(p)
            total += li; kept += lo; drop += ld
    print(f"Scanned {files} label files → kept {kept} lines, dropped {drop} malformed (from {total} input lines).")
    print("Done.")
if __name__ == "__main__":
    main()
