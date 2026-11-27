#!/usr/bin/env python3
"""Per-image colour statistics on the Earth disk for EPIC vs DTE lookdev renders.

Prints, per image and averaged, the mean sRGB colour of the darkest 30% of disk
pixels (mostly ocean), the brightest 10% (cloud), the middle band, and the
centre-to-limb luminance ratio.
"""
import sys
import glob
import os
import numpy as np
from PIL import Image


def disk_stats(path, size=512):
    a = np.asarray(Image.open(path).convert("RGB").resize((size, size))).astype(np.float32)
    lum = a @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    mask = lum > 8
    ys, xs = np.nonzero(mask)
    cy, cx = ys.mean(), xs.mean()
    rad = np.sqrt(mask.sum() / np.pi)
    rr = np.hypot(*np.meshgrid(np.arange(size) - cx, np.arange(size) - cy)[::-1]) / rad
    v = lum[mask]
    px = a[mask]
    lo, hi = np.percentile(v, 30), np.percentile(v, 90)
    dark = px[v <= lo].mean(0)
    bright = px[v >= hi].mean(0)
    mid = px[(v > lo) & (v < hi)].mean(0)
    centre = lum[mask & (rr < 0.4)].mean()
    limb = lum[mask & (rr > 0.85) & (rr < 0.97)].mean()
    return dark, mid, bright, limb / max(centre, 1e-3)


def fmt(c):
    return "(%3.0f,%3.0f,%3.0f)" % tuple(c)


out, ref_dir = sys.argv[1], sys.argv[2]
rows = []
for p in sorted(glob.glob(os.path.join(out, "epic", "dte_lookdev_*.png"))):
    ident = os.path.basename(p)[len("dte_lookdev_"):-4]
    ref = glob.glob(os.path.join(ref_dir, f"*{ident}*"))[0]
    e, d = disk_stats(ref), disk_stats(p)
    rows.append((e, d))
    print(f"{ident}  EPIC dark {fmt(e[0])} mid {fmt(e[1])} bright {fmt(e[2])} limb/ctr {e[3]:.2f}")
    print(f"{'':14s}  DTE  dark {fmt(d[0])} mid {fmt(d[1])} bright {fmt(d[2])} limb/ctr {d[3]:.2f}")
for k, name in enumerate(("dark", "mid", "bright")):
    e = np.mean([r[0][k] for r in rows], 0)
    d = np.mean([r[1][k] for r in rows], 0)
    print(f"MEAN {name:6s} EPIC {fmt(e)}  DTE {fmt(d)}")
print("MEAN limb/ctr EPIC %.2f DTE %.2f" % (np.mean([r[0][3] for r in rows]), np.mean([r[1][3] for r in rows])))
