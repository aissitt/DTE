"""Depth preview video: the PNG16 depth maps colored with the depth range of the whole sequence,
near in warm colors, background black."""

import argparse
import glob
import os
import subprocess

import numpy as np


def depth_range(frames, lo_pct=1.0, hi_pct=99.0, max_samples=2_000_000):
    import cv2
    per_frame = max(1, max_samples // max(1, len(frames)))
    rng = np.random.default_rng(0)
    vals = []
    for f in frames:
        d = cv2.imread(f, cv2.IMREAD_UNCHANGED)
        if d is None:
            continue
        v = d[d > 0]
        if v.size > per_frame:
            v = rng.choice(v, per_frame, replace=False)
        vals.append(v)
    if not vals or not sum(v.size for v in vals):
        return None
    v = np.concatenate(vals).astype(np.float64)
    lo, hi = np.percentile(v, [lo_pct, hi_pct])
    if hi <= lo:
        hi = lo + 1.0
    return float(lo), float(hi)


def colorize(d, lo, hi):
    import cv2
    t = np.clip((hi - d.astype(np.float64)) / (hi - lo), 0.0, 1.0)
    rgb = cv2.applyColorMap((t * 255.0 + 0.5).astype(np.uint8), cv2.COLORMAP_TURBO)
    rgb[d == 0] = 0
    return rgb


def make_depth_video(depth_folder, out_path, fps=30, glob_prefix="depth_"):
    import cv2
    frames = sorted(glob.glob(os.path.join(str(depth_folder), f"{glob_prefix}*.png")))
    if not frames:
        print(f"[VIDEO] No depth frames in {depth_folder}, skipping.")
        return None
    r = depth_range(frames)
    if r is None:
        print(f"[VIDEO] No object pixels in {depth_folder}, skipping.")
        return None
    lo, hi = r
    first = cv2.imread(frames[0], cv2.IMREAD_UNCHANGED)
    h, w = first.shape[:2]
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
           "-framerate", str(fps), "-i", "-", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out_path)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for f in frames:
            d = cv2.imread(f, cv2.IMREAD_UNCHANGED)
            if d is None or d.shape[:2] != (h, w):
                continue
            if d.ndim == 3:
                d = d[..., 0]
            p.stdin.write(np.ascontiguousarray(colorize(d, lo, hi)).tobytes())
    finally:
        p.stdin.close()
        rc = p.wait()
    if rc != 0:
        print(f"[VIDEO] ffmpeg failed for {out_path} (rc={rc})")
        return None
    print(f"[VIDEO] Saved: {out_path} ({len(frames)} frames, PNG16 range {lo:.0f}-{hi:.0f})")
    return str(out_path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("depth_folder")
    ap.add_argument("out")
    ap.add_argument("--fps", type=int, default=30)
    a = ap.parse_args()
    make_depth_video(a.depth_folder, a.out, a.fps)


if __name__ == "__main__":
    main()
