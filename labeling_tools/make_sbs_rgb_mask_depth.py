#!/usr/bin/env python3
"""RGB | MASK | DEPTH side-by-side video per scenario (folders <root>/<SAT>_*).

Bottom pane is a non-overlapping grid of components with per-frame bbox text.
Depth has fixed/auto/global mappings, optional masked percentile scan, gamma,
invert, background constant, and optional outline/colorbar.

Recommended run (nearest = red, stable across frames):
  python make_sbs_rgb_mask_depth.py \
    --root images --sat Jason-1 --labels labels_Jason-1.json \
    --fps 30 --out_name sbs3_labels.mp4 \
    --depth_dirname depth \
    --depth_vis global --depth_pcts 2 98 --depth_global_masked \
    --invert_depth --depth_bg_const 0.05 \
    --depth_gamma 0.9 --depth_cmap jet --outline_depth
"""

import json, argparse
from pathlib import Path
import numpy as np
from PIL import Image

import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
from matplotlib import patches as mpatches

# imageio + imageio-ffmpeg for MP4 writing
try:
    import imageio.v2 as imageio
    _HAS_IIO = True
except Exception:
    _HAS_IIO = False

# -------------------- CLI --------------------
def parse_args():
    ap = argparse.ArgumentParser(description="RGB|Mask|Depth + labels video per scenario")
    ap.add_argument("--root", required=True, help="Root images dir containing <SAT>_* folders")
    ap.add_argument("--sat", required=True, help="Satellite name (folders start with <SAT>_)")
    ap.add_argument("--labels", required=True, help="labels.json (HEX -> {name,...} or HEX -> name)")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--max_frames", type=int, default=0, help="Limit frames per scenario (0=all)")
    ap.add_argument("--out_name", default="sbs3_labels.mp4")
    ap.add_argument("--dpi", type=int, default=120)
    ap.add_argument("--label_font", type=int, default=11)
    ap.add_argument("--bbox_font", type=int, default=9)
    ap.add_argument("--bbox_lw", type=float, default=2.0)
    ap.add_argument("--min_area", type=int, default=16, help="Min pixels to consider component visible")
    ap.add_argument("--bbox_fmt", choices=["xyxy","xywh"], default="xyxy")
    ap.add_argument("--pad", type=float, default=0.02, help="Figure padding fraction")

    # Legend / label grid controls
    ap.add_argument("--legend_cols", type=int, default=0,
                    help="Number of columns in the label grid (0=auto)")
    ap.add_argument("--bottom_frac", type=float, default=0.42,
                    help="Fraction of image height used for the bottom label pane")
    ap.add_argument("--label_wrap_chars", type=int, default=16,
                    help="Trim long component names with ellipsis at this length")
    ap.add_argument("--dim_alpha", type=float, default=0.25,
                    help="Alpha for non-visible swatches")

    # Depth display controls
    ap.add_argument("--depth_dirname", default="depth", help="Folder name for depth frames (default: depth)")
    ap.add_argument("--depth_vis", choices=["fixed","auto","global"], default="global",
                    help="fixed: use depth 0..1; auto: per-frame percentiles; global: one mapping per scenario")
    ap.add_argument("--depth_pcts", type=float, nargs=2, default=[2.0, 98.0],
                    help="Low/High percentiles for 'auto'/'global' stretch")
    ap.add_argument("--invert_depth", action="store_true",
                    help="Invert after normalization (near bright/red with 'jet')")
    ap.add_argument("--depth_masked", action="store_true",
                    help="For --depth_vis auto, compute percentiles using only object pixels")
    ap.add_argument("--depth_global_masked", action="store_true",
                    help="For --depth_vis global, compute percentiles using only object pixels")
    ap.add_argument("--depth_scan_limit", type=int, default=0,
                    help="Max frames to sample when computing global bounds (0 = all)")
    ap.add_argument("--depth_gamma", type=float, default=0.9,
                    help="Gamma for depth display (e.g., 0.8–0.95 brightens midtones)")
    ap.add_argument("--depth_bg_const", type=float, default=0.05,
                    help="If >=0, set non-object background to this constant in [0..1]")
    ap.add_argument("--depth_cmap", default="jet",
                    help="Matplotlib colormap for depth (e.g., jet, magma, viridis, gray)")
    ap.add_argument("--outline_depth", action="store_true",
                    help="Overlay object outline on the depth panel")
    ap.add_argument("--depth_cbar", action="store_true",
                    help="Show a colorbar next to the depth panel")

    return ap.parse_args()

# -------------------- IO helpers --------------------
def load_labels(labels_path):
    """Ordered list of (name, hex, rgb255), JSON order preserved.

    Accepts HEX -> {"name":..., "id":...} or HEX -> name.
    """
    with open(labels_path, "r") as f:
        data = json.load(f)
    comps = []
    for hx, meta in data.items():
        name = meta.get("name") if isinstance(meta, dict) else str(meta)
        hx = hx.strip().lstrip("#").upper()
        rgb = tuple(int(hx[i:i+2], 16) for i in (0,2,4))
        comps.append((name, hx, rgb))
    return comps

def find_path_dirs(root, sat):
    root = Path(root)
    return sorted([p for p in root.glob(f"{sat}_*") if p.is_dir()])

def list_frames(dir_path: Path, prefix: str):
    return sorted(dir_path.glob(f"{prefix}_*.png"))

def imread_rgb(path: Path):
    return np.asarray(Image.open(path).convert("RGB"))

def imread_mask(path: Path):
    return np.asarray(Image.open(path).convert("RGB"))

# Depth readers
def imread_depth_png16(path: Path) -> np.ndarray:
    d16 = np.array(Image.open(path).convert("I;16"), dtype=np.uint16)
    return d16.astype(np.float32) / 65535.0

def imread_rgbd_alpha(path: Path) -> np.ndarray:
    rgba = np.asarray(Image.open(path).convert("RGBA"))
    a = rgba[..., 3]
    if a.dtype == np.uint8:   return a.astype(np.float32) / 255.0
    if a.dtype == np.uint16:  return a.astype(np.float32) / 65535.0
    return a.astype(np.float32)

def find_depth_mode(scenario_dir: Path, depth_dirname: str):
    ddir = scenario_dir / depth_dirname
    if ddir.exists():
        if list(ddir.glob("depth_*.png")): return "png16", ddir
        if list(ddir.glob("depth_*.exr")): return "exr", ddir  # read via imageio
    rgbd = scenario_dir / "rgbd"
    if rgbd.exists() and list(rgbd.glob("rgbd_*.png")):
        return "rgbd", rgbd
    return None, None

def load_depth_frame(scenario_dir: Path, idx: int, depth_dirname: str) -> np.ndarray | None:
    mode, ddir = find_depth_mode(scenario_dir, depth_dirname)
    if not mode:
        return None
    if mode == "png16":
        p = ddir / f"depth_{idx:04d}.png"
        if not p.exists(): return None
        return imread_depth_png16(p)
    if mode == "rgbd":
        p = ddir / f"rgbd_{idx:04d}.png"
        if not p.exists(): return None
        return imread_rgbd_alpha(p)
    if mode == "exr":
        try:
            import imageio.v2 as iio
            arr = iio.imread(str(ddir / f"depth_{idx:04d}.exr"))
            if arr.ndim == 2: d = arr.astype(np.float32)
            else: d = arr[..., 0].astype(np.float32)
            # raw distance; mapped to display range later
            return d
        except Exception:
            return None
    return None

# -------------------- mask / bbox --------------------
def vis_and_bbox(mask_img, comps_rgb, min_area=16, bbox_fmt="xyxy"):
    """
    Returns:
      visible_flags: [bool]*N
      bboxes_text:   [str]*N
      bb_rects:      [(x1,y1,x2,y2) or None]*N
    """
    H, W = mask_img.shape[:2]
    visible, bb_txt, bb_rects = [], [], []
    for rgb in comps_rgb:
        m = (mask_img[:,:,0]==rgb[0]) & (mask_img[:,:,1]==rgb[1]) & (mask_img[:,:,2]==rgb[2])
        count = int(np.count_nonzero(m))
        if count < min_area:
            visible.append(False); bb_txt.append("[-]"); bb_rects.append(None)
        else:
            ys, xs = np.nonzero(m)
            x1, y1 = int(xs.min()), int(ys.min())
            x2, y2 = int(xs.max()), int(ys.max())
            if bbox_fmt == "xywh":
                w = x2 - x1 + 1; h = y2 - y1 + 1
                bb_txt.append(f"[{x1},{y1},{w},{h}]")
            else:
                bb_txt.append(f"[{x1},{y1},{x2},{y2}]")
            visible.append(True); bb_rects.append((x1,y1,x2,y2))
    return visible, bb_txt, bb_rects

def union_mask_from_color(mask_img: np.ndarray) -> np.ndarray:
    # background is black (0,0,0); everything else is object
    return np.any(mask_img != 0, axis=2)

def mask_outline(binary_mask: np.ndarray) -> np.ndarray:
    # 4-neighbor 1px outline: mask & ~eroded(mask)
    m = binary_mask.astype(bool)
    if m.size == 0: return m
    inner = m.copy()
    inner[1:-1,1:-1] &= m[:-2,1:-1] & m[2:,1:-1] & m[1:-1,:-2] & m[1:-1,2:]
    return m & ~inner

# -------------------- figure / drawing --------------------
def build_figure(img_w, img_h, n_comps, dpi=120, pad=0.02, label_font=11, bottom_frac=0.42):
    """
    Layout:
      Row 0: [ RGB | MASK | DEPTH ]
      Row 1: [        labels       ]  (spans all columns)

    bottom_frac controls how much vertical space the labels get.
    """
    bottom_h = int(round(bottom_frac * img_h))
    fig_w = 3 * img_w
    fig_h = img_h + bottom_h

    fig = plt.figure(figsize=(fig_w/dpi, fig_h/dpi), dpi=dpi)
    gs = fig.add_gridspec(nrows=2, ncols=3,
                          height_ratios=[img_h, bottom_h],
                          width_ratios=[img_w, img_w, img_w])

    ax_rgb = fig.add_subplot(gs[0,0])
    ax_msk = fig.add_subplot(gs[0,1])
    ax_dpt = fig.add_subplot(gs[0,2])
    ax_lbl = fig.add_subplot(gs[1,:])

    for ax in (ax_rgb, ax_msk, ax_dpt, ax_lbl):
        ax.set_xticks([]); ax.set_yticks([])
        for s in ("left","right","top","bottom"): ax.spines[s].set_visible(False)

    ax_rgb.set_title("RGB Images",           fontsize=label_font+1, pad=6)
    ax_msk.set_title("Component Masks",      fontsize=label_font+1, pad=6)
    ax_dpt.set_title("Depth",                fontsize=label_font+1, pad=6)
    ax_lbl.set_xlim(0, 1); ax_lbl.set_ylim(0, 1)

    fig.subplots_adjust(left=pad, right=1-pad, top=1-pad, bottom=pad, wspace=0.02, hspace=0.06)
    return fig, ax_rgb, ax_msk, ax_dpt, ax_lbl

def _trim(s: str, max_chars: int) -> str:
    s = str(s)
    return s if len(s) <= max_chars else (s[:max_chars-1] + "…")

def draw_labels_panel(ax, comps, cols=0, label_font=11, bbox_font=9,
                      dim_alpha=0.25, wrap_chars=16):
    """
    Draw a grid of cells:
      ┌──────── cell ────────┐
      │ [color swatch]       │
      │  name                │   (static)
      │  bbox                │   (dynamic; smaller font)
      └──────────────────────┘

    Returns: artists dict { name: {"patch": rect, "name_text": t1, "text": t2} }
             'text' is the dynamic bbox text (kept for compatibility with updater).
    """
    import numpy as np
    ax.cla()
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlim(0,1); ax.set_ylim(0,1)
    for s in ("left","right","top","bottom"): ax.spines[s].set_visible(False)

    # Title above the grid, out of the way
    ax.text(0.01, 0.97, "Visible now (fixed order):",
            fontsize=label_font+1, va="top", ha="left")

    n = len(comps)
    if n == 0: return {}

    # auto columns: roughly sqrt of count
    if cols <= 0:
        cols = min(8, max(3, int(np.ceil(np.sqrt(n * 1.3)))))
    rows = int(np.ceil(n / cols))

    # Grid box (leave room for title at 0.97)
    left, right = 0.02, 0.98
    bottom, top = 0.06, 0.90
    hgap, vgap = 0.012, 0.025

    cell_w = (right - left - (cols-1)*hgap) / cols
    cell_h = (top - bottom - (rows-1)*vgap) / rows

    sw_h = cell_h * 0.35   # swatch height
    name_y_off = cell_h * 0.42
    bbox_y_off = cell_h * 0.18

    artists = {}
    for idx, (name, hx, rgb) in enumerate(comps):
        row = idx // cols
        col = idx % cols
        x0 = left + col * (cell_w + hgap)
        y0 = top  - (row+1)*cell_h - row*vgap

        color = tuple(c/255.0 for c in rgb)

        # swatch
        p = mpatches.Rectangle((x0, y0 + (cell_h - sw_h)), cell_w, sw_h,
                               facecolor=color, edgecolor="none", alpha=dim_alpha)
        ax.add_patch(p)

        # static name
        t_name = ax.text(x0 + cell_w/2, y0 + name_y_off,
                         _trim(name, wrap_chars),
                         fontsize=label_font, ha="center", va="center", alpha=0.95)

        # dynamic bbox
        t_bbox = ax.text(x0 + cell_w/2, y0 + bbox_y_off,
                         "[-]", fontsize=bbox_font, ha="center", va="center", alpha=0.9)

        artists[name] = {"patch": p, "name_text": t_name, "text": t_bbox}

    return artists

def update_dynamic_row(artists, comps, visible_flags, bbox_texts, dim_alpha=0.25):
    """
    Update alpha for swatch and the bbox text only (names stay put).
    """
    for (name, _, _), vis, bb in zip(comps, visible_flags, bbox_texts):
        h = artists.get(name)
        if not h:
            continue
        p = h["patch"]
        t_bbox = h["text"]
        p.set_alpha(0.95 if vis else dim_alpha)
        t_bbox.set_text(bb if vis else "[-]")
        t_bbox.set_fontweight("bold" if vis else "normal")
        t_bbox.set_alpha(1.0 if vis else 0.6)

def add_or_update_bbox_patches(ax_rgb, comps, comp_rgbs, bb_rects, existing, lw=2.0):
    """
    Draw/refresh one patch per component using its label color.
    existing: dict name -> patch
    """
    for name in list(existing.keys()):
        if name not in [c[0] for c in comps]:
            try: existing[name].remove()
            except Exception: pass
            existing.pop(name, None)

    for (name, _, _), rgb, rect in zip(comps, comp_rgbs, bb_rects):
        color = tuple(c/255.0 for c in rgb)
        if rect is None:
            if name in existing:
                existing[name].set_visible(False)
            continue
        x1,y1,x2,y2 = rect
        w = x2 - x1 + 1; h = y2 - y1 + 1
        if name not in existing:
            patch = mpatches.Rectangle((x1, y1), w, h, fill=False, edgecolor=color, linewidth=lw, alpha=0.95)
            ax_rgb.add_patch(patch); existing[name] = patch
        else:
            p = existing[name]
            p.set_xy((x1,y1)); p.set_width(w); p.set_height(h)
            p.set_edgecolor(color); p.set_linewidth(lw)
            p.set_visible(True)

# -------------------- Depth display --------------------
def resolve_cmap(name: str):
    try:
        return matplotlib.colormaps.get_cmap(name)
    except Exception:
        try:
            import matplotlib.cm as cm
            return cm.get_cmap(name)
        except Exception:
            return plt.get_cmap(name)

def depth_display(depth01: np.ndarray, mode="fixed", pcts=(2.0,98.0),
                  invert=False, mask: np.ndarray|None=None, gamma: float=1.0,
                  global_bounds: tuple[float,float]|None=None) -> np.ndarray:
    """
    Returns float32 0..1 image for display.
    - mode='global': use provided (lo,hi) for all frames in this scenario
    - mode='auto'  : compute per-frame percentiles (optionally on masked pixels)
    - mode='fixed' : clip to 0..1 as-is
    """
    d = np.array(depth01, dtype=np.float32)
    if mode == "global" and global_bounds is not None:
        lo, hi = global_bounds
        rng = max(1e-6, hi - lo)
        d = (d - lo) / rng
        d = np.clip(d, 0.0, 1.0)
    elif mode == "auto":
        if mask is not None and mask.any():
            vals = d[mask & np.isfinite(d)]
        else:
            vals = d[np.isfinite(d)]
        if vals.size == 0:
            d[:] = 0.0
        else:
            lo, hi = np.percentile(vals, [pcts[0], pcts[1]])
            if not np.isfinite(lo): lo = float(np.min(vals))
            if (not np.isfinite(hi)) or hi <= lo: hi = lo + 1e-6
            d = (d - lo) / (hi - lo)
            d = np.clip(d, 0.0, 1.0)
    else:
        d = np.clip(d, 0.0, 1.0)

    if invert:
        d = 1.0 - d
    if gamma != 1.0:
        g = max(1e-6, gamma)
        d = np.power(d, 1.0/g)  # gamma<1 brightens midtones
    return d

def compute_global_depth_bounds(path_dir: Path, depth_dirname: str, pcts=(2.0,98.0),
                                masked=False, scan_limit=0) -> tuple[float,float] | None:
    """
    Compute one (lo, hi) pair for the whole scenario using percentile stretch,
    optionally using only object pixels. Sampling up to scan_limit frames.
    """
    mode, ddir = find_depth_mode(path_dir, depth_dirname)
    if not mode or not ddir:
        return None
    if mode == "png16":
        frames = sorted(ddir.glob("depth_*.png"))
    elif mode == "exr":
        frames = sorted(ddir.glob("depth_*.exr"))
    else:  # rgbd
        frames = sorted(ddir.glob("rgbd_*.png"))
    if not frames:
        return None
    if scan_limit and scan_limit > 0:
        frames = frames[:scan_limit]

    vals = []
    for f in frames:
        try:
            idx = int(f.stem.split("_")[-1])
        except Exception:
            continue
        d = load_depth_frame(path_dir, idx, depth_dirname)
        if d is None: continue
        if masked:
            mpath = path_dir / "mask_color" / f"mask_{idx:04d}.png"
            if mpath.exists():
                m_img = np.asarray(Image.open(mpath).convert("RGB"))
                m = union_mask_from_color(m_img)
                cur = d[m & np.isfinite(d)] if m.any() else d[np.isfinite(d)]
            else:
                cur = d[np.isfinite(d)]
        else:
            cur = d[np.isfinite(d)]
        if cur.size:
            vals.append(cur)

    if not vals:
        return None
    a = np.concatenate(vals)
    lo, hi = np.percentile(a, [pcts[0], pcts[1]])
    if not np.isfinite(lo): lo = float(np.nanmin(a))
    if (not np.isfinite(hi)) or hi <= lo: hi = lo + 1e-6
    return float(lo), float(hi)

# -------------------- Writer --------------------
def get_writer(path, fps):
    if not _HAS_IIO:
        raise RuntimeError("imageio not available. Install: pip install imageio imageio-ffmpeg")
    return imageio.get_writer(str(path), fps=fps, codec="libx264", quality=8)

def np_frame_from_fig(fig):
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    if hasattr(fig.canvas, "tostring_rgb"):
        buf = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        return buf.reshape(h, w, 3)
    buf = np.frombuffer(fig.canvas.tostring_argb(), dtype=np.uint8).reshape(h, w, 4)
    return buf[:, :, 1:4]

# -------------------- Main --------------------
def main():
    a = parse_args()
    comps = load_labels(a.labels)
    comp_rgbs = [c[2] for c in comps]

    roots = find_path_dirs(a.root, a.sat)
    if not roots:
        print(f"[WARN] No folders like {a.root}/{a.sat}_* found.")
        return

    depth_cmap = resolve_cmap(a.depth_cmap)

    for path_dir in roots:
        rgb_dir = path_dir / "rgb"
        msk_dir = path_dir / "mask_color"
        if not rgb_dir.exists() or not msk_dir.exists():
            print(f"[skip] Missing dirs in {path_dir}")
            continue

        rgb_frames = list_frames(rgb_dir, "rgb")
        msk_frames = list_frames(msk_dir, "mask")
        if not rgb_frames or not msk_frames:
            print(f"[skip] No frames in {path_dir}")
            continue

        # depth mode & frame count
        d_mode, ddir = find_depth_mode(path_dir, a.depth_dirname)
        if d_mode == "png16":
            n_d = len(list(ddir.glob("depth_*.png")))
        elif d_mode == "exr":
            n_d = len(list(ddir.glob("depth_*.exr")))
        elif d_mode == "rgbd":
            n_d = len(list(ddir.glob("rgbd_*.png")))
        else:
            n_d = 0

        n = min(len(rgb_frames), len(msk_frames), n_d if n_d > 0 else len(rgb_frames))
        if n == 0:
            print(f"[skip] No depth frames found in {path_dir} (will still try RGB|MASK only)")
            n = min(len(rgb_frames), len(msk_frames))
            if n == 0:
                continue

        if a.max_frames > 0:
            n = min(n, a.max_frames)

        # probe first frames for sizing
        rgb0 = imread_rgb(rgb_frames[0])
        msk0 = imread_mask(msk_frames[0])
        H, W = rgb0.shape[:2]

        d0 = load_depth_frame(path_dir, 1, a.depth_dirname)
        if d0 is None:
            d0 = np.zeros((H, W), dtype=np.float32)

        # global bounds once per scenario, if requested
        global_bounds = None
        vis_mode = a.depth_vis  # falls back to 'fixed' if bounds fail
        if vis_mode == "global":
            gb = compute_global_depth_bounds(path_dir, a.depth_dirname,
                                             pcts=tuple(a.depth_pcts),
                                             masked=a.depth_global_masked,
                                             scan_limit=a.depth_scan_limit)
            if gb:
                print(f"[Depth] Global bounds for {path_dir.name}: lo={gb[0]:.6f}, hi={gb[1]:.6f}")
                global_bounds = gb
            else:
                print(f"[Depth] Global bounds failed for {path_dir.name}; falling back to fixed.")
                vis_mode = "fixed"

        fig, ax_rgb, ax_msk, ax_dpt, ax_lbl = build_figure(
            W, H, len(comps), dpi=a.dpi, pad=a.pad, label_font=a.label_font, bottom_frac=a.bottom_frac
        )
        im_rgb = ax_rgb.imshow(rgb0)
        im_msk = ax_msk.imshow(msk0)

        # depth display
        need_union0 = (vis_mode == "auto" and a.depth_masked) or (a.depth_bg_const >= 0) or a.outline_depth
        mask_union0 = union_mask_from_color(msk0) if need_union0 else None
        d0_disp = depth_display(d0, vis_mode, tuple(a.depth_pcts),
                                a.invert_depth,
                                mask=(mask_union0 if (vis_mode=="auto" and a.depth_masked) else None),
                                gamma=a.depth_gamma,
                                global_bounds=global_bounds)
        if a.depth_bg_const >= 0 and mask_union0 is not None:
            d0_disp = np.where(mask_union0, d0_disp, np.full_like(d0_disp, a.depth_bg_const, dtype=np.float32))
        im_dpt = ax_dpt.imshow(d0_disp, cmap=depth_cmap, vmin=0.0, vmax=1.0)

        # optional outline overlay & colorbar
        ol_img = None
        if a.outline_depth and mask_union0 is not None:
            outline0 = mask_outline(mask_union0).astype(np.float32)
            ol_img = ax_dpt.imshow(outline0, cmap="gray", vmin=0.0, vmax=1.0, alpha=0.85)

        cbar = None
        if a.depth_cbar:
            cbar = plt.colorbar(im_dpt, ax=ax_dpt, fraction=0.046, pad=0.04)
            cbar.set_label("Depth (normalized)", rotation=270, labelpad=12)

        # labels row & initial bboxes
        artists = draw_labels_panel(
            ax_lbl, comps,
            cols=a.legend_cols,
            label_font=a.label_font,
            bbox_font=a.bbox_font,
            dim_alpha=a.dim_alpha,
            wrap_chars=a.label_wrap_chars
        )
        vis0, bb0, bb_rects0 = vis_and_bbox(msk0, comp_rgbs, a.min_area, a.bbox_fmt)
        update_dynamic_row(artists, comps, vis0, bb0, dim_alpha=a.dim_alpha)

        bbox_patches = {}
        add_or_update_bbox_patches(ax_rgb, comps, comp_rgbs, bb_rects0, bbox_patches, lw=a.bbox_lw)

        out_path = path_dir / a.out_name
        with get_writer(out_path, a.fps) as wtr:
            wtr.append_data(np_frame_from_fig(fig))
            for i in range(1, n):
                rgb = imread_rgb(rgb_frames[i])
                msk = imread_mask(msk_frames[i])
                im_rgb.set_data(rgb)
                im_msk.set_data(msk)

                d = load_depth_frame(path_dir, i+1, a.depth_dirname)
                if d is None:
                    d = np.zeros((H, W), dtype=np.float32)

                need_union = (vis_mode == "auto" and a.depth_masked) or (a.depth_bg_const >= 0) or a.outline_depth
                mask_union = union_mask_from_color(msk) if need_union else None
                d_disp = depth_display(d, vis_mode, tuple(a.depth_pcts),
                                       a.invert_depth,
                                       mask=(mask_union if (vis_mode=="auto" and a.depth_masked) else None),
                                       gamma=a.depth_gamma,
                                       global_bounds=global_bounds)
                if a.depth_bg_const >= 0 and mask_union is not None:
                    d_disp = np.where(mask_union, d_disp, np.full_like(d_disp, a.depth_bg_const, dtype=np.float32))
                im_dpt.set_data(d_disp)
                if a.depth_cbar and cbar is not None:
                    im_dpt.set_clim(0.0, 1.0)
                    cbar.update_normal(im_dpt)

                if ol_img is not None and mask_union is not None:
                    ol_img.set_data(mask_outline(mask_union).astype(np.float32))

                vis, bb, bb_rects = vis_and_bbox(msk, comp_rgbs, a.min_area, a.bbox_fmt)
                update_dynamic_row(artists, comps, vis, bb, dim_alpha=a.dim_alpha)
                add_or_update_bbox_patches(ax_rgb, comps, comp_rgbs, bb_rects, bbox_patches, lw=a.bbox_lw)

                wtr.append_data(np_frame_from_fig(fig))

        plt.close(fig)
        print(f"[OK] {out_path}  (frames: {n}, depth_mode: {d_mode or 'none'})")

if __name__ == "__main__":
    main()
