#!/usr/bin/env python3
"""Download DSCOVR/EPIC Earth imagery and metadata from the NASA API.

Usage:
    python pull_epic.py --dates 2024-02-18 2024-08-15 --output_dir epic_cache/ --max_per_date 6

Runs under system or Blender Python (both have requests).
"""

import os
import sys
import json
import argparse
from pathlib import Path

import requests

EPIC_GSFC_BASE = "https://epic.gsfc.nasa.gov/api/enhanced"
EPIC_NASA_BASE = "https://api.nasa.gov/EPIC/api/enhanced"
EPIC_ARCHIVE_BASE = "https://epic.gsfc.nasa.gov/archive/enhanced"
DEFAULT_API_KEY = "DEMO_KEY"


# ─────────────────────────────────────────
# API helpers
# ─────────────────────────────────────────

def _epic_get(path, api_key=DEFAULT_API_KEY):
    """Try GSFC direct endpoint first, fall back to api.nasa.gov."""
    # GSFC direct: no API key, more reliable
    url = f"{EPIC_GSFC_BASE}/{path}"
    try:
        resp = requests.get(url, timeout=30)
        if resp.status_code == 200:
            return resp.json()
    except requests.RequestException:
        pass

    # fallback: NASA proxy (needs API key, sometimes 503)
    url = f"{EPIC_NASA_BASE}/{path}?api_key={api_key}"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    return resp.json()


def fetch_epic_available_dates(api_key=DEFAULT_API_KEY):
    """Return list of date strings (YYYY-MM-DD) with available EPIC enhanced images."""
    data = _epic_get("all", api_key)
    return [entry["date"] for entry in data]


def fetch_epic_metadata(date_str, api_key=DEFAULT_API_KEY):
    """All EPIC image metadata for a single date ("YYYY-MM-DD").

    Each record has identifier, date, centroid_coordinates, sun_j2000_position,
    dscovr_j2000_position, lunar_j2000_position, attitude_quaternions.
    """
    return _epic_get(f"date/{date_str}", api_key)


def epic_image_url(record, date_str):
    """Build the archive URL for an EPIC enhanced PNG using the record's image field."""
    y, m, d = date_str.split("-")
    # 'image' field holds the filename stem (e.g. "epic_RGB_20240218010437")
    image_name = record.get("image", f"epic_RGB_{record['identifier']}")
    return f"{EPIC_ARCHIVE_BASE}/{y}/{m}/{d}/png/{image_name}.png"


def epic_natural_url(record, date_str):
    """Archive URL of the natural-colour PNG (no atmospheric correction) for a record."""
    y, m, d = date_str.split("-")
    return f"https://epic.gsfc.nasa.gov/archive/natural/{y}/{m}/{d}/png/epic_1b_{record['identifier']}.png"


def download_image(url, dest_path, timeout=60):
    """Download a single image. Returns True if successful."""
    if os.path.exists(dest_path):
        print(f"  [skip] Already exists: {os.path.basename(dest_path)}")
        return True
    resp = requests.get(url, timeout=timeout, stream=True)
    resp.raise_for_status()
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    with open(dest_path, "wb") as f:
        for chunk in resp.iter_content(chunk_size=8192):
            f.write(chunk)
    return True


# ─────────────────────────────────────────
# Dataset builder
# ─────────────────────────────────────────

def build_epic_dataset(dates, output_dir, max_per_date=4, api_key=DEFAULT_API_KEY):
    """Pull a balanced EPIC dataset across the given dates.

    Saves the enhanced product to output_dir/images/epic_{identifier}.png, the
    natural-colour product (the Earth-shader validation reference, since the enhanced
    images have the atmosphere removed) to output_dir/natural/epic_{identifier}.png,
    and output_dir/metadata.json.
    Returns record dicts, each augmented with 'image_path'.
    """
    output_dir = Path(output_dir)
    img_dir = output_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    all_records = []

    for date_str in dates:
        print(f"\n--- Fetching EPIC metadata for {date_str} ---")
        try:
            records = fetch_epic_metadata(date_str, api_key)
        except requests.HTTPError as e:
            print(f"  [ERROR] Failed to fetch metadata for {date_str}: {e}")
            continue

        if not records:
            print(f"  [WARN] No images available for {date_str}")
            continue

        print(f"  Found {len(records)} images for {date_str}")

        # subsample evenly across the day if more than max_per_date
        if len(records) > max_per_date:
            step = len(records) / max_per_date
            indices = [int(i * step) for i in range(max_per_date)]
            records = [records[i] for i in indices]
            print(f"  Subsampled to {len(records)} images")

        for rec in records:
            identifier = rec["identifier"]
            img_filename = f"epic_{identifier}.png"
            img_path = img_dir / img_filename
            url = epic_image_url(rec, date_str)

            print(f"  Downloading {img_filename}...")
            try:
                download_image(url, str(img_path))
                download_image(epic_natural_url(rec, date_str), str(output_dir / "natural" / img_filename))
            except Exception as e:
                print(f"  [ERROR] Failed to download {identifier}: {e}")
                continue

            rec["image_path"] = str(img_path)
            rec["image_filename"] = img_filename
            rec["date_str"] = date_str
            all_records.append(rec)

    meta_path = output_dir / "metadata.json"
    with open(meta_path, "w") as f:
        json.dump(all_records, f, indent=2)
    print(f"\nSaved {len(all_records)} records to {meta_path}")

    return all_records


# ─────────────────────────────────────────
# Checks
# ─────────────────────────────────────────

def check_dataset(output_dir):
    """Verify a downloaded EPIC dataset. Returns (n_ok, n_bad, issues)."""
    output_dir = Path(output_dir)
    meta_path = output_dir / "metadata.json"

    issues = []

    if not meta_path.exists():
        issues.append(f"metadata.json not found at {meta_path}")
        return 0, 0, issues

    with open(meta_path) as f:
        records = json.load(f)

    n_ok = 0
    n_bad = 0

    for rec in records:
        identifier = rec.get("identifier", "???")

        required = ["identifier", "date", "sun_j2000_position",
                     "dscovr_j2000_position", "image_path"]
        missing = [k for k in required if k not in rec]
        if missing:
            issues.append(f"  {identifier}: missing fields {missing}")
            n_bad += 1
            continue

        img_path = rec["image_path"]
        if not os.path.exists(img_path):
            issues.append(f"  {identifier}: image file missing at {img_path}")
            n_bad += 1
            continue

        fsize = os.path.getsize(img_path)
        if fsize < 10000:  # EPIC PNGs are typically 1-3 MB
            issues.append(f"  {identifier}: image suspiciously small ({fsize} bytes)")
            n_bad += 1
            continue

        # J2000 positions plausible? sun ~150M km, DSCOVR ~1.5M km from Earth
        sun = rec["sun_j2000_position"]
        dscovr = rec["dscovr_j2000_position"]
        sun_dist = (sun["x"]**2 + sun["y"]**2 + sun["z"]**2) ** 0.5
        dscovr_dist = (dscovr["x"]**2 + dscovr["y"]**2 + dscovr["z"]**2) ** 0.5

        if sun_dist < 1e8 or sun_dist > 2e8:
            issues.append(f"  {identifier}: sun distance {sun_dist:.0f} km out of range")
            n_bad += 1
            continue
        if dscovr_dist < 1e6 or dscovr_dist > 2e6:
            issues.append(f"  {identifier}: DSCOVR distance {dscovr_dist:.0f} km out of range")
            n_bad += 1
            continue

        n_ok += 1

    return n_ok, n_bad, issues


def print_check_report(output_dir):
    """Run checks and print a summary."""
    n_ok, n_bad, issues = check_dataset(output_dir)
    total = n_ok + n_bad
    print(f"\n=== EPIC Dataset Check: {output_dir} ===")
    print(f"  Records: {total} total, {n_ok} OK, {n_bad} bad")
    if issues:
        print("  Issues:")
        for issue in issues:
            print(f"    {issue}")
    else:
        print("  All checks passed.")
    return n_bad == 0


# ─────────────────────────────────────────
# CLI
# ─────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Download DSCOVR/EPIC reference imagery")
    parser.add_argument("--dates", nargs="+", required=True,
                        help="EPIC dates to pull (YYYY-MM-DD)")
    parser.add_argument("--output_dir", default="epic_cache",
                        help="Output directory (default: epic_cache/)")
    parser.add_argument("--max_per_date", type=int, default=4,
                        help="Max images per date (default: 4)")
    parser.add_argument("--api_key", default=DEFAULT_API_KEY,
                        help="NASA API key (default: DEMO_KEY)")
    parser.add_argument("--check_only", action="store_true",
                        help="Only run checks on existing dataset, don't download")
    args = parser.parse_args()

    if args.check_only:
        ok = print_check_report(args.output_dir)
        sys.exit(0 if ok else 1)

    build_epic_dataset(
        dates=args.dates,
        output_dir=args.output_dir,
        max_per_date=args.max_per_date,
        api_key=args.api_key,
    )

    ok = print_check_report(args.output_dir)
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
