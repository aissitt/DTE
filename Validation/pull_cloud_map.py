#!/usr/bin/env python3
"""Download daily cloud opacity maps from NASA GIBS.

Composites VIIRS + MODIS Terra + Aqua true-color reflectance, then extracts cloud
opacity as the min-channel (whiteness) above a clear-sky reference: the min channel
of the cloud-free true-color Earth texture on land, a constant on ocean. Ice sheets
(bright in the albedo map) get no cloud, since visible true color cannot separate
cloud from ice. Output is an equirectangular grayscale PNG for use as the cloud
opacity texture in the render pipeline. An existing truecolor_<date>.jpg is reused
instead of downloading again.

GIBS daily mosaics are built from passes near local late morning and early
afternoon, so the clouds are not time-matched to any one instant.

Usage:
    python pull_cloud_map.py --dates 2024-02-18 2024-08-15 --output_dir epic_cache/clouds/
"""

import argparse
from pathlib import Path
from io import BytesIO

import numpy as np
from PIL import Image

TEXTURES = Path(__file__).resolve().parents[1] / "Textures"
GIBS_WMS = "https://gibs.earthdata.nasa.gov/wms/epsg4326/best/wms.cgi"

# Layers in priority order (VIIRS has widest swath, fewest gaps)
TRUE_COLOR_LAYERS = [
    "VIIRS_SNPP_CorrectedReflectance_TrueColor",
    "MODIS_Terra_CorrectedReflectance_TrueColor",
    "MODIS_Aqua_CorrectedReflectance_TrueColor",
]


def _download_gibs_wms(layer, date_str, width, height, bbox="-180,-90,180,90",
                        fmt="image/jpeg", timeout=120):
    """Download a single WMS image from GIBS. Returns PIL Image or None."""
    import requests
    params = {
        "SERVICE": "WMS",
        "REQUEST": "GetMap",
        "VERSION": "1.1.1",
        "LAYERS": layer,
        "FORMAT": fmt,
        "WIDTH": str(width),
        "HEIGHT": str(height),
        "SRS": "EPSG:4326",
        "BBOX": bbox,
        "TIME": date_str,
    }
    try:
        resp = requests.get(GIBS_WMS, params=params, timeout=timeout)
        resp.raise_for_status()
        content_type = resp.headers.get("Content-Type", "")
        if "image" not in content_type:
            print(f"    [WARN] {layer}: got {content_type}, not image")
            return None
        return Image.open(BytesIO(resp.content))
    except Exception as e:
        print(f"    [WARN] {layer}: {e}")
        return None


def download_composite_truecolor(date_str, width=4096, height=2048):
    """Download and composite true-color imagery across satellites.

    Priority VIIRS (widest swath) > MODIS Terra > Aqua; first source with data wins.
    No-data areas (black in all sources) stay zero. Returns (H, W, 3) uint8, or None
    if all downloads failed.
    """
    composite = None
    nodata_mask = None

    for layer in TRUE_COLOR_LAYERS:
        short_name = layer.split("_")[0]
        print(f"    Fetching {short_name}...", end=" ", flush=True)
        img = _download_gibs_wms(layer, date_str, width, height)
        if img is None:
            print("failed")
            continue

        arr = np.array(img.convert("RGB")).astype(np.uint8)
        # no-data: all channels very dark
        has_data = arr.max(axis=2) > 5
        print(f"coverage {has_data.mean()*100:.1f}%")

        if composite is None:
            composite = arr.copy()
            nodata_mask = ~has_data
        else:
            # fill composite gaps with this layer's data
            fill = nodata_mask & has_data
            composite[fill] = arr[fill]
            nodata_mask = nodata_mask & ~has_data

    if composite is None:
        return None

    remaining_gaps = nodata_mask.mean() * 100
    if remaining_gaps > 0.1:
        print(f"    Remaining gaps after composite: {remaining_gaps:.1f}%")

    return composite


def load_clear_sky_reference(width, height, baseline=35, ice_albedo=200):
    """Clear-sky whiteness reference and ice mask on the GIBS grid.

    Land uses the min channel of the cloud-free true-color texture (so deserts are
    not read as cloud); ocean uses the constant baseline (the albedo map stores
    ocean as white). Ice is land whose albedo is at least ice_albedo.
    Returns (ref (H, W) float32, ice (H, W) bool).
    """
    Image.MAX_IMAGE_PIXELS = None

    def _load(name, mode):
        img = Image.open(TEXTURES / name).convert(mode).resize((width, height), Image.BILINEAR)
        return np.asarray(img).astype(np.float32)

    color_min = _load("earth_color_10K.tif", "RGB").min(axis=2)
    land = _load("earth_landocean_8K_gray.png", "L") < 128
    albedo = _load("albedo.jpg", "L")
    ref = np.where(land, np.maximum(color_min, baseline), baseline).astype(np.float32)
    ice = land & (albedo >= ice_albedo)
    return ref, ice


def extract_cloud_opacity(rgb_array, baseline=35, gamma=0.85, ref=None, ice=None):
    """Extract cloud opacity from true-color RGB.

    min(R,G,B) captures the achromatic (white) component: clouds are white (high
    min-channel), surfaces have color (low min-channel).

    baseline: whiteness of a clear dark surface (clear ocean ~10-30, thin haze
      ~30-60, thick cloud 200+); used everywhere when ref is None.
    ref: per-pixel clear-sky whiteness (load_clear_sky_reference); opacity is the
      whiteness above it, scaled to the headroom left above it.
    ice: pixels forced to zero opacity.
    gamma: contrast curve (< 1 = more contrast).
    Returns (H, W) uint8, 0=clear, 255=thick cloud.
    """
    arr = rgb_array.astype(np.float32)
    whiteness = arr.min(axis=2)

    nodata = arr.max(axis=2) < 5

    floor = np.full_like(whiteness, baseline) if ref is None else ref
    cloud = np.clip((whiteness - floor) / np.maximum(255.0 - floor, 1.0), 0.0, 1.0)

    if gamma != 1.0:
        cloud = np.power(cloud, gamma)

    cloud[nodata] = 0.0
    if ice is not None:
        cloud[ice] = 0.0

    return (cloud * 255).astype(np.uint8)


def inpaint_small_gaps(cloud_map, nodata_threshold=3, kernel_size=5):
    """Fill small no-data gaps with a box-filter average of neighbors.

    Only fills zero pixels surrounded by non-zero ones, so thin swath gap lines get
    filled without touching ocean/clear sky.
    """
    from scipy.ndimage import uniform_filter, binary_dilation, generate_binary_structure

    mask = cloud_map < nodata_threshold
    if mask.sum() == 0:
        return cloud_map

    # dilation finds gap pixels adjacent to data (thin gaps, surrounded on most sides)
    struct = generate_binary_structure(2, 1)
    dilated_data = binary_dilation(~mask, structure=struct, iterations=kernel_size)
    fill_mask = mask & dilated_data

    if fill_mask.sum() == 0:
        return cloud_map

    # local mean, excluding zeros
    filled = cloud_map.astype(np.float32)
    count = uniform_filter((~mask).astype(np.float32), size=kernel_size * 2 + 1)
    total = uniform_filter(filled * (~mask).astype(np.float32), size=kernel_size * 2 + 1)
    avg = np.where(count > 0, total / count, 0)

    result = cloud_map.copy()
    result[fill_mask] = avg[fill_mask].astype(np.uint8)
    return result


def download_cloud_map(date_str, output_dir, width=4096, height=2048,
                       baseline=35, gamma=0.85):
    """Download and process a cloud opacity map for one date ("YYYY-MM-DD").

    Returns the saved cloud map path, or None on failure.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"clouds_{date_str}.png"
    if output_path.exists():
        print(f"  [skip] Already exists: {output_path.name}")
        return output_path

    tc_path = output_dir / f"truecolor_{date_str}.jpg"
    if tc_path.exists():
        print(f"  Reusing true-color composite {tc_path.name}")
        composite = np.asarray(Image.open(tc_path).convert("RGB").resize((width, height), Image.BILINEAR))
    else:
        print(f"  Downloading true-color composite for {date_str} ({width}x{height})...")
        composite = download_composite_truecolor(date_str, width, height)
        if composite is None:
            print(f"  [ERROR] All satellite layers failed for {date_str}")
            return None

    print(f"  Extracting cloud opacity (baseline={baseline}, gamma={gamma}, clear-sky reference)...")
    ref, ice = load_clear_sky_reference(width, height, baseline=baseline)
    cloud_map = extract_cloud_opacity(composite, baseline=baseline, gamma=gamma, ref=ref, ice=ice)

    try:
        cloud_map = inpaint_small_gaps(cloud_map)
        print("  Gap-filled with neighbor averaging")
    except ImportError:
        print("  [WARN] scipy not available, skipping gap fill")

    # keep the true-color composite for reference
    if not tc_path.exists():
        Image.fromarray(composite).save(str(tc_path), quality=92)
        print(f"  Saved true-color: {tc_path.name}")

    img = Image.fromarray(cloud_map, mode="L")
    img.save(str(output_path))
    print(f"  Saved cloud map: {output_path.name} ({width}x{height})")

    valid = composite.max(axis=2) > 5
    print(f"  Cloud stats (valid pixels): "
          f"mean={cloud_map[valid].mean():.0f}/255, "
          f"median={np.median(cloud_map[valid]):.0f}/255, "
          f"opaque(>200)={((cloud_map>200)&valid).sum()/valid.sum()*100:.1f}%, "
          f"clear(<20)={((cloud_map<20)&valid).sum()/valid.sum()*100:.1f}%")

    return output_path


def build_cloud_dataset(dates, output_dir, width=4096, height=2048, baseline=35, gamma=0.85):
    """Download cloud maps for all dates."""
    results = {}
    for date_str in dates:
        print(f"\n--- Cloud map for {date_str} ---")
        path = download_cloud_map(date_str, output_dir, width, height,
                                  baseline=baseline, gamma=gamma)
        if path:
            results[date_str] = str(path)
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Download daily cloud opacity maps from NASA GIBS"
    )
    parser.add_argument("--dates", nargs="+", required=True,
                        help="Dates to pull (YYYY-MM-DD)")
    parser.add_argument("--output_dir", default="epic_cache/clouds",
                        help="Output directory (default: epic_cache/clouds/)")
    parser.add_argument("--width", type=int, default=4096,
                        help="Image width (default: 4096)")
    parser.add_argument("--height", type=int, default=2048,
                        help="Image height (default: 2048)")
    parser.add_argument("--baseline", type=float, default=35,
                        help="Whiteness baseline for surface suppression (default: 35)")
    parser.add_argument("--gamma", type=float, default=0.85,
                        help="Gamma for cloud contrast (default: 0.85)")
    args = parser.parse_args()

    results = build_cloud_dataset(
        args.dates, args.output_dir, args.width, args.height,
        baseline=args.baseline, gamma=args.gamma,
    )
    print(f"\nDownloaded {len(results)} cloud maps:")
    for date_str, path in results.items():
        print(f"  {date_str}: {path}")


if __name__ == "__main__":
    main()
