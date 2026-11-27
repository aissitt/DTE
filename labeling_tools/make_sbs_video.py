#!/usr/bin/env python3
"""Side-by-side RGB + component-mask video, via Matplotlib.

Usage:
  python make_sbs_video.py \
    --rgb_dir images/rgb \
    --mask_dir images/mask_color \
    --out images/sbs.mp4 \
    --fps 30
"""

import os
import glob
import argparse
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter

def sorted_images(folder, pattern="*.png"):
    files = glob.glob(os.path.join(folder, pattern))
    files.sort()
    return files

def read_img(path):
    # uint8 HxWx3 RGB, dropping any alpha
    img = Image.open(path).convert("RGBA")
    rgba = np.array(img, dtype=np.uint8)
    if rgba.shape[2] == 4:
        rgb = rgba[..., :3]
    else:
        rgb = rgba
    return rgb

def resize_to_match(img, target_shape_wh):
    # img: HxWx3 numpy, target_shape_wh: (W, H)
    tgtW, tgtH = target_shape_wh
    h, w = img.shape[:2]
    if (w, h) == (tgtW, tgtH):
        return img
    pil = Image.fromarray(img)
    pil = pil.resize((tgtW, tgtH), resample=Image.NEAREST)  # NEAREST keeps mask colors exact
    return np.array(pil)

def main():
    ap = argparse.ArgumentParser(description="Side-by-side RGB + Mask video (Matplotlib)")
    ap.add_argument("--rgb_dir", default="images/rgb", help="Folder with rgb_####.png")
    ap.add_argument("--mask_dir", default="images/mask_color", help="Folder with mask_####.png")
    ap.add_argument("--out", default="images/sbs.mp4", help="Output MP4 file")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--rgb_glob", default="*.png", help="Glob for RGB frames (default: *.png)")
    ap.add_argument("--mask_glob", default="*.png", help="Glob for mask frames (default: *.png)")
    ap.add_argument("--dpi", type=int, default=100, help="Figure DPI (controls size)")
    ap.add_argument("--title", default="Satellite Render", help="Overall title")
    args = ap.parse_args()

    rgb_list = sorted_images(args.rgb_dir, args.rgb_glob)
    mask_list = sorted_images(args.mask_dir, args.mask_glob)

    if not rgb_list:
        raise SystemExit(f"No RGB frames found in {args.rgb_dir} (pattern {args.rgb_glob})")
    if not mask_list:
        raise SystemExit(f"No MASK frames found in {args.mask_dir} (pattern {args.mask_glob})")

    n = min(len(rgb_list), len(mask_list))
    rgb_list = rgb_list[:n]
    mask_list = mask_list[:n]
    print(f"[INFO] Using {n} frame pairs")

    # probe first frames for sizing
    rgb0 = read_img(rgb_list[0])
    mask0 = read_img(mask_list[0])
    H, W = rgb0.shape[:2]

    # two panels side-by-side, sized roughly to the pixel dimensions
    fig_w = max(4.0, 2 * W / args.dpi)
    fig_h = max(3.0, H / args.dpi)
    fig, (ax_rgb, ax_mask) = plt.subplots(1, 2, figsize=(fig_w, fig_h), dpi=args.dpi, constrained_layout=True)
    fig.suptitle(args.title, fontsize=14)

    ax_rgb.set_title("RGB Images")
    ax_mask.set_title("Component Masks")
    for ax in (ax_rgb, ax_mask):
        ax.axis("off")

    # match first mask frame to RGB size for the artist init
    mask0 = resize_to_match(mask0, (W, H))

    im_rgb = ax_rgb.imshow(rgb0)
    im_mask = ax_mask.imshow(mask0)

    # needs ffmpeg on PATH
    writer = FFMpegWriter(fps=args.fps, metadata={"title": args.title}, bitrate=-1)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    print(f"[INFO] Writing: {args.out} @ {args.fps} fps")

    with writer.saving(fig, args.out, dpi=args.dpi):
        for i, (rgb_path, mask_path) in enumerate(zip(rgb_list, mask_list), start=1):
            rgb = read_img(rgb_path)
            msk = read_img(mask_path)
            msk = resize_to_match(msk, (rgb.shape[1], rgb.shape[0]))

            im_rgb.set_data(rgb)
            im_mask.set_data(msk)

            # frame counter, transient so it doesn't accumulate across frames
            txt = fig.text(0.5, 0.02, f"Frame {i}/{n}", ha="center", va="bottom", fontsize=10)
            writer.grab_frame()
            txt.remove()

            if i % 50 == 0 or i == n:
                print(f"  - wrote frame {i}/{n}")

    plt.close(fig)
    print("[DONE] Saved", args.out)

if __name__ == "__main__":
    main()
