#!/usr/bin/env python3
"""Realism metrics between DTE renders and EPIC reference images.

Usage:
    python compare_metrics.py \
        --reference Validation/epic_cache/images/ \
        --synthetic Validation/results/hapke_full/ \
        --metadata Validation/epic_cache/metadata.json \
        --output Validation/results/hapke_full/metrics.json

Runs under Blender Python (scipy, scikit-image, numpy, cv2, PIL) or system Python with
the same packages. LPIPS needs torch+lpips (optional).
"""

import os
import sys
import json
import argparse
import warnings

import numpy as np
from PIL import Image

try:
    from scipy.spatial.distance import jensenshannon
    from scipy.stats import wasserstein_distance, pearsonr
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    warnings.warn("scipy not available — JSD, EMD, Pearson disabled")

try:
    from skimage.metrics import structural_similarity as ssim_fn
    from skimage.metrics import peak_signal_noise_ratio as psnr_fn
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False
    warnings.warn("scikit-image not available — SSIM, PSNR disabled")

try:
    import torch
    import lpips as lpips_module
    _lpips_net = None

    def _get_lpips_net():
        global _lpips_net
        if _lpips_net is None:
            _lpips_net = lpips_module.LPIPS(net='alex', verbose=False)
        return _lpips_net

    HAS_LPIPS = True
except ImportError:
    HAS_LPIPS = False
    warnings.warn("lpips/torch not available — LPIPS disabled")


# ─────────────────────────────────────────
# Image preprocessing
# ─────────────────────────────────────────

def load_image(path, target_size=512, align=True, margin=1.08):
    """Load a PNG as float32 [0,1] HWC at target_size x target_size.

    With align, the image is first cropped to a square of half-width margin * r about
    the Earth disk (centre and radius from the area of non-black pixels), so the
    reference and the render are compared at the same disk position and scale
    whatever their framing.
    """
    img = Image.open(path).convert("RGB")
    if align:
        a = np.asarray(img, dtype=np.float32)
        lum = 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]
        ys, xs = np.nonzero(lum > 8.0)
        if len(ys) > 100:
            cy, cx = ys.mean(), xs.mean()
            half = margin * np.sqrt(len(ys) / np.pi)
            img = img.crop((int(round(cx - half)), int(round(cy - half)),
                            int(round(cx + half)), int(round(cy + half))))
    img = img.resize((target_size, target_size), Image.LANCZOS)
    return np.array(img, dtype=np.float32) / 255.0


def to_grayscale(img):
    """Convert HWC float image to single-channel luminance."""
    return 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]


def find_earth_mask(img, threshold=0.02):
    """Binary mask of the Earth disk (non-black region). Returns (H, W) bool."""
    gray = to_grayscale(img)
    return gray > threshold


def find_earth_center_radius(mask):
    """Center and radius of the Earth disk from a mask. (cy, cx, radius) or None."""
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return None
    cy, cx = ys.mean(), xs.mean()
    radius = max(ys.max() - ys.min(), xs.max() - xs.min()) / 2.0
    return cy, cx, radius


# ─────────────────────────────────────────
# Per-channel histogram helpers
# ─────────────────────────────────────────

def compute_histogram(img_channel, mask=None, bins=256):
    """Compute normalized histogram for a single channel within mask."""
    if mask is not None:
        vals = img_channel[mask]
    else:
        vals = img_channel.ravel()
    hist, _ = np.histogram(vals, bins=bins, range=(0.0, 1.0))
    hist = hist.astype(np.float64)
    total = hist.sum()
    if total > 0:
        hist /= total
    return hist


# ─────────────────────────────────────────
# Individual metrics
# ─────────────────────────────────────────

def compute_psnr(ref, syn):
    """Peak Signal-to-Noise Ratio (dB). Higher is better."""
    if not HAS_SKIMAGE:
        return None
    return float(psnr_fn(ref, syn, data_range=1.0))


def compute_ssim(ref, syn):
    """Structural Similarity Index. Higher is better (max 1.0)."""
    if not HAS_SKIMAGE:
        return None
    return float(ssim_fn(ref, syn, channel_axis=2, data_range=1.0))


def compute_lpips(ref, syn):
    """LPIPS perceptual distance (AlexNet). Lower is better."""
    if not HAS_LPIPS:
        return None
    net = _get_lpips_net()
    # Convert HWC float32 [0,1] to NCHW tensor [-1,1]
    ref_t = torch.from_numpy(ref).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
    syn_t = torch.from_numpy(syn).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
    with torch.no_grad():
        d = net(ref_t, syn_t)
    return float(d.item())


def compute_jsd(ref, syn, mask=None):
    """Jensen-Shannon Divergence on luminance histograms. Lower is better."""
    if not HAS_SCIPY:
        return None
    ref_gray = to_grayscale(ref)
    syn_gray = to_grayscale(syn)
    h_ref = compute_histogram(ref_gray, mask)
    h_syn = compute_histogram(syn_gray, mask)
    return float(jensenshannon(h_ref, h_syn) ** 2)  # JSD = JS^2


def compute_emd(ref, syn, mask=None):
    """Earth Mover's Distance on luminance histograms. Lower is better."""
    if not HAS_SCIPY:
        return None
    ref_gray = to_grayscale(ref)
    syn_gray = to_grayscale(syn)
    ref_vals = ref_gray[mask] if mask is not None else ref_gray.ravel()
    syn_vals = syn_gray[mask] if mask is not None else syn_gray.ravel()
    return float(wasserstein_distance(ref_vals, syn_vals))


def compute_jsd_per_channel(ref, syn, mask=None):
    """JSD per RGB channel. Returns dict."""
    if not HAS_SCIPY:
        return {}
    result = {}
    for c, name in enumerate(["R", "G", "B"]):
        h_ref = compute_histogram(ref[..., c], mask)
        h_syn = compute_histogram(syn[..., c], mask)
        result[f"jsd_{name}"] = float(jensenshannon(h_ref, h_syn) ** 2)
    return result


# ─────────────────────────────────────────
# Radial profile (limb darkening)
# ─────────────────────────────────────────

def compute_radial_profile(img, center, radius, n_bins=50):
    """Azimuthally-averaged radial luminance profile.
    Returns (normalized bin centers, profile values).
    """
    gray = to_grayscale(img)
    h, w = gray.shape
    cy, cx = center
    y, x = np.mgrid[:h, :w]
    r = np.sqrt((y - cy) ** 2 + (x - cx) ** 2)
    r_norm = r / radius  # normalize to [0, ~1] at disk edge

    bin_edges = np.linspace(0, 1.2, n_bins + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    profile = np.zeros(n_bins)

    for i in range(n_bins):
        mask = (r_norm >= bin_edges[i]) & (r_norm < bin_edges[i + 1])
        if mask.any():
            profile[i] = gray[mask].mean()

    return bin_centers, profile


def compute_radial_metrics(ref, syn, ref_mask, syn_mask):
    """Compute radial NRMSE and Pearson r for limb darkening comparison."""
    if not HAS_SCIPY:
        return {}

    ref_info = find_earth_center_radius(ref_mask)
    syn_info = find_earth_center_radius(syn_mask)
    if ref_info is None or syn_info is None:
        return {"radial_nrmse": None, "radial_pearson_r": None}

    _, ref_profile = compute_radial_profile(ref, ref_info[:2], ref_info[2])
    _, syn_profile = compute_radial_profile(syn, syn_info[:2], syn_info[2])

    # Only compare bins where both have signal
    valid = (ref_profile > 0.01) & (syn_profile > 0.01)
    if valid.sum() < 5:
        return {"radial_nrmse": None, "radial_pearson_r": None}

    rp = ref_profile[valid]
    sp = syn_profile[valid]

    nrmse = float(np.sqrt(np.mean((rp - sp) ** 2)) / (rp.max() - rp.min() + 1e-8))
    r, _ = pearsonr(rp, sp)

    return {"radial_nrmse": nrmse, "radial_pearson_r": float(r)}


# ─────────────────────────────────────────
# Power Spectral Density
# ─────────────────────────────────────────

def compute_psd_1d(img, mask=None):
    """Azimuthally-averaged 1D power spectral density of luminance.
    Returns (frequencies, power).
    """
    gray = to_grayscale(img)
    if mask is not None:
        gray = gray * mask  # zero out non-Earth regions
    h, w = gray.shape
    F = np.fft.fft2(gray - gray.mean())
    F = np.fft.fftshift(F)
    power = np.abs(F) ** 2

    cy, cx = h // 2, w // 2
    y, x = np.mgrid[:h, :w]
    r = np.sqrt((y - cy) ** 2 + (x - cx) ** 2).astype(int)
    max_r = min(cy, cx)

    psd = np.zeros(max_r)
    for ri in range(max_r):
        ring = r == ri
        if ring.any():
            psd[ri] = power[ring].mean()

    freqs = np.arange(max_r) / max_r
    return freqs[1:], psd[1:]  # skip DC


def compute_psd_metrics(ref, syn, ref_mask=None, syn_mask=None):
    """PSD slope difference and log-RMSE."""
    ref_f, ref_psd = compute_psd_1d(ref, ref_mask)
    syn_f, syn_psd = compute_psd_1d(syn, syn_mask)

    # Log-space comparison
    ref_log = np.log10(ref_psd + 1e-12)
    syn_log = np.log10(syn_psd + 1e-12)

    log_rmse = float(np.sqrt(np.mean((ref_log - syn_log) ** 2)))

    # Slope via linear fit in log-log space
    log_f = np.log10(ref_f + 1e-12)
    try:
        ref_slope = np.polyfit(log_f, ref_log, 1)[0]
        syn_slope = np.polyfit(log_f, syn_log, 1)[0]
        slope_diff = float(abs(ref_slope - syn_slope))
    except (np.linalg.LinAlgError, ValueError):
        slope_diff = None

    return {"psd_log_rmse": log_rmse, "psd_slope_diff": slope_diff}


# ─────────────────────────────────────────
# Composite
# ─────────────────────────────────────────

def compare_pair(ref_path, syn_path, target_size=512):
    """Run all metrics on one reference/synthetic pair. Returns {metric: value}."""
    ref = load_image(ref_path, target_size)
    syn = load_image(syn_path, target_size)

    ref_mask = find_earth_mask(ref)
    syn_mask = find_earth_mask(syn)

    metrics = {}

    # Pixel-level
    metrics["psnr"] = compute_psnr(ref, syn)
    metrics["ssim"] = compute_ssim(ref, syn)
    metrics["lpips"] = compute_lpips(ref, syn)

    # Distribution
    metrics["jsd_L"] = compute_jsd(ref, syn, ref_mask)
    metrics["emd_L"] = compute_emd(ref, syn, ref_mask)
    metrics.update(compute_jsd_per_channel(ref, syn, ref_mask))

    # Radial (limb darkening)
    metrics.update(compute_radial_metrics(ref, syn, ref_mask, syn_mask))

    # PSD (texture frequency)
    metrics.update(compute_psd_metrics(ref, syn, ref_mask, syn_mask))

    return metrics


def compare_dataset(metadata_path, ref_dir, syn_dir, output_path, target_size=512):
    """Compare all pairs from a metadata.json (matched by identifier), saving JSON to
    output_path.
    """
    with open(metadata_path) as f:
        records = json.load(f)

    all_results = []
    all_metrics = {}

    for rec in records:
        identifier = rec["identifier"]

        # reference image
        ref_path = None
        for fname in os.listdir(ref_dir):
            if identifier in fname and fname.endswith(".png"):
                ref_path = os.path.join(ref_dir, fname)
                break
        if not ref_path:
            print(f"[SKIP] No reference image for {identifier}")
            continue

        # synthetic image
        syn_path = None
        for fname in os.listdir(syn_dir):
            if identifier in fname and fname.endswith(".png"):
                syn_path = os.path.join(syn_dir, fname)
                break
        if not syn_path:
            print(f"[SKIP] No synthetic image for {identifier}")
            continue

        print(f"Comparing {identifier}...")
        metrics = compare_pair(ref_path, syn_path, target_size)
        metrics["identifier"] = identifier
        metrics["ref_path"] = ref_path
        metrics["syn_path"] = syn_path
        all_results.append(metrics)

        # accumulate for averaging
        for k, v in metrics.items():
            if isinstance(v, (int, float)) and v is not None:
                all_metrics.setdefault(k, []).append(v)

    summary = {}
    for k, vals in all_metrics.items():
        summary[f"mean_{k}"] = float(np.mean(vals))
        summary[f"std_{k}"] = float(np.std(vals))
    summary["n_pairs"] = len(all_results)

    output = {"summary": summary, "per_pair": all_results}

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved metrics to {output_path}")
    print(f"  Pairs compared: {len(all_results)}")
    for k, v in sorted(summary.items()):
        if k.startswith("mean_"):
            print(f"  {k}: {v:.4f}")

    return output


# ─────────────────────────────────────────
# Checks
# ─────────────────────────────────────────

def check_metrics(output_path):
    """Verify a metrics JSON is well-formed and has plausible values."""
    if not os.path.exists(output_path):
        print(f"[CHECK FAIL] Metrics file not found: {output_path}")
        return False

    with open(output_path) as f:
        data = json.load(f)

    issues = []

    if "summary" not in data:
        issues.append("Missing 'summary' key")
    if "per_pair" not in data:
        issues.append("Missing 'per_pair' key")

    summary = data.get("summary", {})
    n = summary.get("n_pairs", 0)
    if n == 0:
        issues.append("No pairs compared")

    # plausible metric ranges
    checks = {
        "mean_psnr": (5, 50, "PSNR should be 5-50 dB"),
        "mean_ssim": (0.0, 1.0, "SSIM should be 0-1"),
        "mean_jsd_L": (0.0, 1.0, "JSD should be 0-1"),
    }
    for key, (lo, hi, msg) in checks.items():
        if key in summary:
            v = summary[key]
            if v < lo or v > hi:
                issues.append(f"{key}={v:.4f} out of range: {msg}")

    print(f"\n=== Metrics Check: {output_path} ===")
    print(f"  Pairs: {n}")
    if issues:
        for iss in issues:
            print(f"  [ISSUE] {iss}")
    else:
        print("  All checks passed.")

    caps = []
    if HAS_SKIMAGE:
        caps.append("PSNR/SSIM")
    if HAS_LPIPS:
        caps.append("LPIPS")
    if HAS_SCIPY:
        caps.append("JSD/EMD/Radial/PSD")
    print(f"  Active metrics: {', '.join(caps)}")

    return len(issues) == 0


# ─────────────────────────────────────────
# CLI
# ─────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Compare DTE renders vs EPIC reference")
    parser.add_argument("--reference", required=True,
                        help="Directory with EPIC reference images")
    parser.add_argument("--synthetic", required=True,
                        help="Directory with DTE rendered images")
    parser.add_argument("--metadata", required=True,
                        help="Path to metadata.json")
    parser.add_argument("--output", default="metrics.json",
                        help="Output JSON path (default: metrics.json)")
    parser.add_argument("--target_size", type=int, default=512,
                        help="Resize images to this size (default: 512)")
    parser.add_argument("--check_only", action="store_true",
                        help="Only check existing metrics file")
    args = parser.parse_args()

    if args.check_only:
        ok = check_metrics(args.output)
        sys.exit(0 if ok else 1)

    compare_dataset(
        metadata_path=args.metadata,
        ref_dir=args.reference,
        syn_dir=args.synthetic,
        output_path=args.output,
        target_size=args.target_size,
    )

    check_metrics(args.output)


if __name__ == "__main__":
    main()
