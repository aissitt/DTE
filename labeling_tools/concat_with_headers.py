#!/usr/bin/env python3
"""Chain scenario videos into one, with a title header bar above each segment.

  input clips: images/<SAT>_*/sbs3_labels.mp4
  output:      <out>

Example:
  python concat_with_headers.py \
    --root images --sat Jason-1 \
    --out images/Jason-1_all.mp4 \
    --clip_name sbs3_labels.mp4 \
    --fps 30 \
    --header_frac 0.12 \
    --font_size 36
"""

from pathlib import Path
import argparse, re
import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    import imageio.v2 as imageio
except Exception as e:
    raise SystemExit("Please `pip install imageio imageio-ffmpeg`") from e


# ---------------- CLI ----------------
def parse_args():
    ap = argparse.ArgumentParser(description="Concat scenario videos and add a header text per segment")
    ap.add_argument("--root", required=True, help="Root images dir (contains <SAT>_* folders)")
    ap.add_argument("--sat", required=True, help="Satellite name (prefix of scenario folders)")
    ap.add_argument("--out", required=True, help="Output MP4 path")
    ap.add_argument("--clip_name", default="sbs3_labels.mp4", help="Filename of each scenario clip")
    ap.add_argument("--fps", type=int, default=0, help="Output FPS (0 = use first clip fps)")
    ap.add_argument("--header_frac", type=float, default=0.12, help="Header height as fraction of frame height")
    ap.add_argument("--font", default="", help="Optional path to a .ttf/.otf font")
    ap.add_argument("--font_size", type=int, default=36, help="Base font size for header text")
    ap.add_argument("--pad", type=int, default=18, help="Horizontal padding in header (px)")
    ap.add_argument("--bg_alpha", type=float, default=0.9, help="Header background alpha (0..1)")
    ap.add_argument("--text", default="", help="Override the header text (otherwise auto from folder)")
    return ap.parse_args()


# -------------- Helpers --------------
def find_clips(root: Path, sat: str, clip_name: str):
    return sorted((root).glob(f"{sat}_*/{clip_name}"))

def scenario_title_from_folder(folder_name: str, sat: str) -> str:
    """Folder name -> readable title, e.g.
    'Jason-1_orbit_deg360_el20_az45_dist2' -> 'orbit (deg=360, el=20, az=45, dist=2)'.
    Falls back to the post-'<SAT>_' part with underscores turned to spaces.
    """
    if folder_name.startswith(sat + "_"):
        rest = folder_name[len(sat)+1:]
    else:
        rest = folder_name

    # tokens: base + keyval...
    toks = rest.split("_")
    if not toks:
        return rest.replace("_", " ")

    base = toks[0]
    kvs  = []
    for t in toks[1:]:
        m = re.match(r"^([A-Za-z]+)(-?\d+(?:\.\d+)?)$", t)
        if m:
            k, v = m.groups()
            kvs.append(f"{k}={v}")
        else:
            # plain key+int like 'el0'
            m2 = re.match(r"^([A-Za-z]+)(\d+)$", t)
            if m2:
                k, v = m2.groups()
                kvs.append(f"{k}={v}")
            else:
                kvs.append(t)

    if kvs:
        return f"{base} ({', '.join(kvs)})"
    return base.replace("_", " ")

def load_font(font_path: str, size: int):
    if font_path:
        try:
            return ImageFont.truetype(font_path, size=size)
        except Exception:
            pass
    # fallback: DejaVuSans ships with many PIL installs
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size=size)
    except Exception:
        return ImageFont.load_default()

def render_header(w: int, h_header: int, text: str, font, pad: int, bg_alpha: float) -> np.ndarray:
    """Build an RGBA header bar: semi-opaque black background, white centered text."""
    hdr = Image.new("RGBA", (w, h_header), (0,0,0,0))
    draw = ImageDraw.Draw(hdr)

    alpha = int(max(0, min(1, bg_alpha)) * 255)
    draw.rectangle([0,0,w,h_header], fill=(0,0,0,alpha))

    text_w, text_h = draw.textbbox((0,0), text, font=font)[2:]
    cur_font = font
    cur_size = getattr(font, "size", 24)

    # shrink font until the text fits within the padded width
    max_w = w - 2*pad
    if text_w > max_w and isinstance(font, ImageFont.FreeTypeFont):
        fs = cur_size
        while fs > 8:
            fs -= 2
            f2 = ImageFont.truetype(font.path, size=fs) if hasattr(font, "path") else font
            tw, th = draw.textbbox((0,0), text, font=f2)[2:]
            if tw <= max_w:
                cur_font, text_w, text_h = f2, tw, th
                break

    # center it
    x = (w - text_w)//2
    y = (h_header - text_h)//2
    draw.text((x, y), text, fill=(255,255,255,255), font=cur_font)

    return np.asarray(hdr, dtype=np.uint8)

def ensure_rgb(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        frame = np.stack([frame]*3, axis=-1)
    if frame.shape[2] == 4:
        # premultiply alpha over black
        rgb = frame[:,:,:3].astype(np.float32)
        a   = frame[:,:,3:4].astype(np.float32)/255.0
        return np.clip(rgb * a + 0*(1-a), 0, 255).astype(np.uint8)
    return frame

def alpha_over(bg_rgb: np.ndarray, fg_rgba: np.ndarray, y_off: int, x_off: int=0) -> np.ndarray:
    """Composite fg_rgba onto bg_rgb at (x_off, y_off); mutates and returns bg_rgb."""
    H, W = bg_rgb.shape[:2]
    fh, fw = fg_rgba.shape[:2]
    y1, y2 = y_off, min(H, y_off+fh)
    x1, x2 = x_off, min(W, x_off+fw)
    if y1 >= y2 or x1 >= x2: return bg_rgb

    # crop fg/bg to the overlapping region
    fg = fg_rgba[:(y2-y1), :(x2-x1), :]
    bg = bg_rgb[y1:y2, x1:x2, :]

    alpha = fg[:,:,3:4].astype(np.float32)/255.0
    fg_rgb = fg[:,:,:3].astype(np.float32)
    bg_rgbf= bg.astype(np.float32)

    out = (fg_rgb * alpha + bg_rgbf * (1.0 - alpha)).astype(np.uint8)
    bg_rgb[y1:y2, x1:x2, :] = out
    return bg_rgb


# -------------- Main concat --------------
def main():
    a = parse_args()
    root = Path(a.root)
    out  = Path(a.out)
    clips = find_clips(root, a.sat, a.clip_name)
    if not clips:
        raise SystemExit(f"No clips found at {root}/{a.sat}_*/{a.clip_name}")

    # first clip sets the output size/fps
    r0 = imageio.get_reader(str(clips[0]))
    meta0 = r0.get_meta_data()
    base_fps = a.fps or int(round(meta0.get("fps", 30)))
    first_frame = r0.get_next_data()
    r0.close()

    H, W = first_frame.shape[0], first_frame.shape[1]
    header_h = max(1, int(round(a.header_frac * H)))

    writer = imageio.get_writer(str(out), fps=base_fps, codec="libx264", quality=8)
    font = load_font(a.font, a.font_size)

    total_frames = 0
    for clip_path in clips:
        scenario_dir = clip_path.parent
        title = a.text or scenario_title_from_folder(scenario_dir.name, a.sat)

        header_rgba = render_header(W, header_h, title, font, a.pad, a.bg_alpha)

        reader = imageio.get_reader(str(clip_path))

        # everything written at base_fps; off-size frames are resized to (H, W)
        for frame in reader:
            frame = ensure_rgb(frame)
            fh, fw = frame.shape[0], frame.shape[1]
            if (fh, fw) != (H, W):
                frame = np.asarray(Image.fromarray(frame).resize((W, H), Image.BILINEAR))

            # taller canvas: header band on top, frame below
            canvas = np.zeros((H + header_h, W, 3), dtype=np.uint8)
            canvas[header_h:header_h+H, :, :] = frame
            canvas = alpha_over(canvas, header_rgba, y_off=0)

            writer.append_data(canvas)
            total_frames += 1

        reader.close()
        print(f"[OK] added: {scenario_dir.name}  ({title})")

    writer.close()
    print(f"[DONE] {out}  | fps={base_fps}  | frames={total_frames}")

if __name__ == "__main__":
    main()
