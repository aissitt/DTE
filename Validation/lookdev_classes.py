#!/usr/bin/env python3
"""Clear-ocean, clear-land and cloud colours: EPIC vs DTE lookdev renders.

Uses a mask render (render_earth_lookdev.py with Earth debug_mode=2, Atmo and clouds
hidden) for the land/ocean classes. EPIC is aligned on its own disk; the mask and the
render share a camera and are cropped with the mask's disk. Clear colour = mean of
pixels in the 10th-35th luminance percentile of the class; cloud = top 8% of disk;
desert = brighter-than-median land pixels with R > 1.35 B (clouds are neutral).
Each run also gets one exposure factor k, fitted on clear-ocean linear luminance
against EPIC, and its classes are shown again after scaling by k (EPIC's encoding
is treated as an unknown camera gain; the ocean channel ratios and the land and
cloud colours after scaling are the checks).

    python lookdev_classes.py <mask_dir> <ref_dir> <run_dir> [<run_dir> ...]
"""
import sys
import glob
import os
import numpy as np
from PIL import Image

S = 512


def disk_crop_box(a, margin=1.08):
    lum = a[..., :3].astype(np.float32) @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    ys, xs = np.nonzero(lum > 8.0)
    cy, cx = ys.mean(), xs.mean()
    h = margin * np.sqrt(len(ys) / np.pi)
    return (int(round(cx - h)), int(round(cy - h)), int(round(cx + h)), int(round(cy + h)))


def load(path, box=None):
    img = Image.open(path).convert("RGB")
    if box is None:
        box = disk_crop_box(np.asarray(img))
    return np.asarray(img.crop(box).resize((S, S), Image.BILINEAR)).astype(np.float32), box


def band(px, lo=10, hi=35):
    lum = px @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    a, b = np.percentile(lum, lo), np.percentile(lum, hi)
    return px[(lum >= a) & (lum <= b)].mean(0)


def classes(img, ocean, land, disk):
    lum = img @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    top = lum >= np.percentile(lum[disk], 92)
    red = land & (img[..., 0] > 1.35 * img[..., 2]) & (lum > np.percentile(lum[land], 50))
    desert = img[red].mean(0) if red.sum() > 50 else np.full(3, np.nan)
    return band(img[ocean]), band(img[land]), img[disk & top].mean(0), desert


mask_dir, ref_dir, runs = sys.argv[1], sys.argv[2], sys.argv[3:]
fmt = lambda c: "(%3.0f,%3.0f,%3.0f)" % tuple(c)
acc = {}
for mp in sorted(glob.glob(os.path.join(mask_dir, "epic", "dte_lookdev_*.png"))):
    ident = os.path.basename(mp)[len("dte_lookdev_"):-4]
    m, box = load(mp)
    disk_m = m[..., 2] > 128
    ocean = disk_m & (m[..., 0] > 128) & (m[..., 1] < 128)
    land = disk_m & (m[..., 0] < 64) & (m[..., 1] < 64)
    ref, _ = load(glob.glob(os.path.join(ref_dir, f"*{ident}*"))[0])
    acc.setdefault("EPIC", []).append(classes(ref, ocean, land, disk_m))
    for r in runs:
        p = os.path.join(r, "epic", f"dte_lookdev_{ident}.png")
        if os.path.exists(p):
            img, _ = load(p, box)
            acc.setdefault(os.path.basename(r.rstrip("/")), []).append(classes(img, ocean, land, disk_m))
def lin(c):
    c = np.asarray(c) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def srgb(c):
    c = np.clip(c, 0.0, 1.0)
    return 255.0 * np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


W = np.array([0.2126, 0.7152, 0.0722])
means = {k: [np.nanmean([x[i] for x in v], 0) for i in range(4)] for k, v in acc.items()}
e_lin = [lin(c) for c in means["EPIC"]]
print("%-26s %6s %-17s %-17s %-17s %-17s %s" % ("", "k", "clear ocean", "clear land", "cloud top8%", "desert", "ocean ratio R/G/B"))
for name, cls in means.items():
    d_lin = [lin(c) for c in cls]
    k = 1.0 if name == "EPIC" else float(e_lin[0] @ W / (d_lin[0] @ W))
    ratio = e_lin[0] / np.maximum(d_lin[0], 1e-6)
    print("%-26s %6.3f %-17s %-17s %-17s %-17s %s" % (name, k, *(fmt(srgb(k * c)) for c in d_lin),
                                               "/".join("%.2f" % r for r in ratio)))
