#!/usr/bin/env python3
"""Probe EXR/PNG16 depth frames for nonzero values and dynamic range."""
import argparse, sys
from pathlib import Path
import numpy as np

def read_exr_openexr(path: Path):
    import OpenEXR, Imath
    exr = OpenEXR.InputFile(str(path))
    hdr = exr.header()
    channels = list(hdr['channels'].keys())
    dw = hdr['dataWindow']
    w = dw.max.x - dw.min.x + 1
    h = dw.max.y - dw.min.y + 1
    pt = Imath.PixelType(Imath.PixelType.FLOAT)

    # pick a canonical depth channel if present, else first
    for pref in ("Z", "DEPTH", "Y", "R", "G", "B"):
        if pref in channels:
            ch = pref
            break
    else:
        ch = channels[0]

    arr = np.frombuffer(exr.channel(ch, pt), dtype=np.float32).reshape(h, w)
    exr.close()
    return arr, channels

def read_exr_imageio(path: Path):
    import imageio.v2 as iio
    # quiet noisy warnings (e.g. "loading color model V as Y")
    try:
        iio.core.util.get_logger().setLevel('error')
    except Exception:
        pass
    arr = iio.imread(str(path))
    arr = np.asarray(arr)
    # imageio returns HxW or HxWxC; take first channel
    if arr.ndim == 3:
        arr = arr[..., 0]
    return arr.astype(np.float32), None

def read_depth_any(path: Path):
    # OpenEXR if available, else imageio
    try:
        arr, chans = read_exr_openexr(path)
        src = "OpenEXR"
    except Exception:
        arr, chans = read_exr_imageio(path)
        src = "imageio"
    return arr, src, chans

def robust_stats(arr: np.ndarray):
    a = np.asarray(arr, dtype=np.float32)
    finite = np.isfinite(a)
    if not np.any(finite):
        return dict(min=np.nan, max=np.nan, mean=np.nan, std=np.nan,
                    p1=np.nan, p50=np.nan, p99=np.nan,
                    zero_pct=np.nan, nan_pct=100.0)
    af = a[finite]
    mn = float(af.min())
    mx = float(af.max())
    mean = float(af.mean())
    std = float(af.std())
    p1, p50, p99 = np.percentile(af, [1, 50, 99]).astype(np.float32).tolist()
    zero_pct = float(100.0 * np.mean(af == 0.0))
    nan_pct = float(100.0 * np.mean(~finite))
    return dict(min=mn, max=mx, mean=mean, std=std,
                p1=p1, p50=p50, p99=p99,
                zero_pct=zero_pct, nan_pct=nan_pct)

def write_preview_png(out_path: Path, arr: np.ndarray, mode="auto", pcts=(1.0, 99.0)):
    """Save a viewable 16-bit PNG.

    mode='fixed' expects depth already in [0,1]; mode='auto' stretches to pcts.
    """
    from PIL import Image
    x = np.array(arr, dtype=np.float32)
    x = np.where(np.isfinite(x), x, 0.0)
    if mode == "auto":
        lo, hi = np.percentile(x, pcts)
        if not np.isfinite(lo): lo = 0.0
        if not np.isfinite(hi) or hi <= lo: hi = lo + 1e-6
        x = (x - lo) / (hi - lo)
    else:
        x = np.clip(x, 0.0, 1.0)
    x = (np.clip(x, 0.0, 1.0) * 65535.0 + 0.5).astype(np.uint16)
    Image.fromarray(x, mode="I;16").save(str(out_path))

def main():
    ap = argparse.ArgumentParser(description="Probe EXR depth frames for nonzero values/dynamic range.")
    ap.add_argument("--dir", required=True, help="Folder containing depth_*.exr (or .png from png16 mode)")
    ap.add_argument("--limit", type=int, default=10, help="Max files to probe (0=all)")
    ap.add_argument("--previews", action="store_true", help="Write preview PNGs next to inputs (depth_preview_*.png)")
    ap.add_argument("--stretch", choices=["fixed","auto"], default="auto",
                    help="Preview stretch: fixed assumes [0,1]; auto uses robust percentiles")
    ap.add_argument("--pcts", type=float, nargs=2, default=[1.0, 99.0], help="Low/High percentiles for auto stretch")
    args = ap.parse_args()

    d = Path(args.dir)
    assert d.exists() and d.is_dir(), f"Not a directory: {d}"

    files = sorted(list(d.glob("depth_*.exr")))
    if not files:
        # fall back to png16 output
        files = sorted(list(d.glob("depth_*.png")))
        if not files:
            print(f"[ERR] No depth_*.exr or depth_*.png found in {d}")
            sys.exit(1)

    if args.limit > 0:
        files = files[:args.limit]

    print(f"[Probe] {len(files)} file(s) in {d}")
    any_nonzero = False
    for i, f in enumerate(files, 1):
        arr, src, chans = read_depth_any(f)
        st = robust_stats(arr)
        flat = (np.isfinite(arr).sum() == 0) or (st["max"] - st["min"] < 1e-12)

        print(f"{i:03d}. {f.name} | src={src}"
              + (f" | chans={list(chans)}" if chans else "")
              + f" | min={st['min']:.6g} max={st['max']:.6g} mean={st['mean']:.6g} std={st['std']:.6g} "
                f"| p1={st['p1']:.6g} p50={st['p50']:.6g} p99={st['p99']:.6g} "
                f"| zero%={st['zero_pct']:.2f} nan%={st['nan_pct']:.2f}"
              + (" | ALL-ZERO/FLAT" if flat else "")
        )

        if st["max"] > 0.0 and not flat:
            any_nonzero = True

        if args.previews:
            outp = f.with_name("depth_preview_"+f.name.rsplit(".",1)[0].split("depth_")[-1]+".png")
            write_preview_png(outp, arr, mode=args.stretch, pcts=tuple(args.pcts))

    if not any_nonzero:
        print("\n[RESULT] All probed frames appear flat/zero. Depth pipeline is likely not mapping values correctly.")
        print("         Check camera clip_start/clip_end and the compositor MapRange in render_multi_paths.py.")
    else:
        print("\n[RESULT] Non-zero depth detected in at least one frame. If plots still look black,")
        print("         use autoscaled display (--depth_vis auto) or tighten camera clipping further.")

if __name__ == "__main__":
    main()
