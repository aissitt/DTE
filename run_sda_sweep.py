#!/usr/bin/env python3
r"""Run an exposure / limiting-magnitude sweep over CSV mission orbits (SDA mode).

For each target limiting magnitude (default 6, 9, 12) this picks the exposure that reaches
that depth on the camera's derived photometry, then renders the orbit through the SDA
ephemeris mode at a chosen output cadence (default 0.2 fps). Two sets per magnitude:

    <out>/<orbit>/mag06_physical/   <- motion-streaked frames = what the sensor really
                                       captures while slewing to track the target. USE THESE.
    <out>/<orbit>/mag06_pristine/   <- instantaneous reference (no motion blur), for compare.

It is a plain orchestrator (stdlib only) - it just builds a run config per magnitude and
invokes Blender, so it is portable to any box with Blender + the bundled-python packages
installed (see install_blender_packages.py and the README "SDA / Ephemeris-CSV mode").

Usage:
    python run_sda_sweep.py \
        --blender /path/to/blender --project-root /path/to/DTE \
        --csv /path/to/orbit1.csv /path/to/orbit2.csv \
        --out /path/to/sweep_out
"""

import argparse
import csv as _csv
import json
import math
import shutil
import subprocess
from datetime import datetime
from pathlib import Path


def _parse_stamp(s):
    """Parse an EphemerisDate string without datetime.fromisoformat (so it runs on
    Pythons older than 3.7, e.g. an HPC node's stock python)."""
    s = s.strip().replace("T", " ")
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def native_dt_seconds(csv_path):
    """Median time step between rows of a mission CSV (from the EphemerisDate column)."""
    times = []
    with open(csv_path, newline="") as f:
        for row in _csv.DictReader(f):
            stamp = _parse_stamp(row.get("EphemerisDate", "")) if row.get("EphemerisDate") else None
            if stamp is not None:
                times.append(stamp)
    if len(times) < 2:
        return 1.0
    diffs = sorted((times[i + 1] - times[i]).total_seconds() for i in range(len(times) - 1))
    return diffs[len(diffs) // 2] or 1.0


def exposure_for_mag(mag, phot, snr=5.0, npix=4.0):
    """Exposure (s) at which a star of apparent magnitude `mag` reaches signal-to-noise
    `snr` over `npix` pixels, against the read-noise floor - i.e. the exposure that makes
    `mag` the limiting magnitude. Derived from the camera's photometry block:
        signal_e = ZP * 10^(-0.4*mag) * t ; SNR ~ signal_e / (sqrt(npix) * read_noise)
    so t = snr * sqrt(npix) * read_noise / (ZP * 10^(-0.4*mag))."""
    zp = float(phot["zero_point_e_per_s_mag0"])
    read_noise = float(phot.get("read_noise_e", 1.0))
    return snr * math.sqrt(npix) * read_noise / (zp * 10.0 ** (-0.4 * mag))


def load_photometry(project_root, camera_preset):
    cams = json.loads((Path(project_root) / "configs" / "cameras.json").read_text())
    phot = cams.get(camera_preset, {}).get("photometry")
    if not phot:
        raise SystemExit(f"camera preset '{camera_preset}' has no photometry block in cameras.json")
    return phot


def run_mode(args, csv_path, out_dir, exposure_s, mag, frame_step, streak):
    """Write a run config and invoke Blender headless for one (orbit, mag, streak) cell."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "ephemeris_csv": str(csv_path),
        "camera_preset": args.camera,
        "enable_stars": True,
        "stars": {"catalog": "gaia", "mag_limit": float(mag), "psf_target_px": args.psf_px},
        "sda_sensor": {"exposure_s": float(exposure_s)},
        "streak": {"enabled": bool(streak)},
        "pointing_error": {"enabled": bool(args.pointing_error),
                           "rate_deg_s": float(args.pointing_rate),
                           "amplitude_deg": float(args.pointing_amp),
                           "axis": args.pointing_axis},
        "whole_object_bbox": bool(args.bbox),
        "emit_clean": bool(args.clean),
        "frame_step": int(frame_step),
        "framerate": float(args.fps),
        "output_bit_depth": "12",
        "output_path": str(out_dir),
    }
    cfg_path = out_dir / "_sweep_config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2))
    cmd = [args.blender, "-b", str(Path(args.project_root) / "Scene" / args.base_blend),
           "-P", str(Path(args.project_root) / "Scene" / "run.py"), "--",
           "--project_root", str(args.project_root), "--config", str(cfg_path),
           "--inspection_orbit", "EPHEMERIS_CSV", "--RSO_name", args.rso,
           "--output_path", str(out_dir), "--save_frames", "--run"]
    print(f"  -> blender: {out_dir.name}  exposure={exposure_s*1000:.3f}ms  streak={'on' if streak else 'off'}")
    subprocess.run(cmd, check=True)


def write_readme(out_root, orbits, mags, mag_exp, fps, pristine, clean, pointing=None):
    lines = [
        "SDA exposure / limiting-magnitude sweep",
        "=" * 40,
        "",
        "Layout:  <orbit>/mag<NN>_physical/   (and mag<NN>_pristine/ if generated)",
        "",
        "TRAIN ON the detector/ images. They look like what the detection model sees:",
        "a dark, noisy sky with the bright target + star/Earth streaks on it.",
        "",
        "physical vs pristine:",
        "  *_physical  = motion streak applied (what the camera records while slewing to",
        "                track the target: stars/Earth trail, target stays sharp). USE THESE.",
        ("  *_pristine  = instantaneous reference, no motion blur." if pristine
         else "  *_pristine  = not generated (pass --pristine to add them)."),
        "",
        "Per-frame outputs inside each mag folder:",
        "  detector/       8-bit detector-ready images (train on these). Percentile stretch,",
        "                  black point near the top of the noise floor -> dark sky + bright",
        "                  target/streaks. The faint grain across the sky IS the sensor noise",
        "                  floor (real captures have it); tune with detector_stretch_pct.",
        "  chaser/         LINEAR radiometric masters: 12-bit data (4096 levels, sensor ADC)",
        "                  in a 16-bit PNG (no 12-bit PNG format), scaled to 0-65535 - divide",
        "                  by 16 for raw 0-4095 counts. Faint stars are ~1% of full scale, so",
        "                  these look near-black in a normal viewer (correct linear data).",
        "                  Includes sensor shot+read noise.",
        "  previews/       asinh-stretched previews (open these to eyeball a frame).",
        "  chaser_linear/  8-bit linear quick-look.",
        "  labels/         whole-target YOLO box per frame ('class cx cy w h', normalized).",
        ("  chaser_clean/   noise-free LINEAR master (no shot/read noise): clean ground truth.\n"
         "  detector_clean/ 8-bit detector view of the clean master, radiometrically matched to\n"
         "                  detector/: same white point, but black point 0 (no noise floor).\n"
         "                  Shows the same sources as detector/ - incl. faint streaked stars -\n"
         "                  on pure black, noise-free."
         if clean else "  (no clean/noise-free variant; pass --clean to add chaser_clean/ + detector_clean/)"),
        "  transforms_nerf.json / transforms_opencv.json, camera_intrinsics.json,",
        "  mission_meta.json  per frame: range, phase, ECI, bbox, and two magnitudes -",
        "                  rendered_magnitude (measured from the rendered pixels, matches",
        "                  the image - use this) and apparent_magnitude (analytic sphere",
        "                  estimate, reference only). _saturated flags clipped targets.",
        "",
        f"Output cadence: {fps} fps.  Magnitude -> exposure (limiting mag at SNR=5):",
    ]
    for m in mags:
        lines.append(f"  mag {m:>2}  ->  exposure {mag_exp[m]*1000:.3f} ms")
    lines += [
        "",
        "Note: streak length grows as the chaser approaches (slew x exposure), so early/far",
        "frames are nearly point-like and late/close frames are heavily streaked.",
    ]
    if pointing:
        cycle = 4.0 * pointing["amp"] / pointing["rate"] if pointing["rate"] > 0 else 0.0
        lines += [
            "",
            f"Pointing error: ON ({pointing['axis']} axis). The boresight drifts at "
            f"{pointing['rate']:g} deg/s and",
            f"reverses at +/-{pointing['amp']:g} deg, so the target is NOT pinned to image center -",
            f"it sweeps across the band and back every {cycle:.0f} s. Per-frame values (offset in deg",
            "and px, drift rate, added smear) are in mission_meta.json; labels/ boxes follow the",
            "actual rendered position, so they stay correct.",
        ]
    lines += [
        "",
        "Orbits: " + ", ".join(orbits),
    ]
    Path(out_root).mkdir(parents=True, exist_ok=True)
    (Path(out_root) / "README.txt").write_text("\n".join(lines) + "\n")


def parse_args():
    p = argparse.ArgumentParser(description="SDA exposure/magnitude sweep over CSV orbits")
    p.add_argument("--blender", required=True, help="Path to the Blender executable")
    p.add_argument("--project-root", required=True, help="Path to the DTE repo root")
    p.add_argument("--csv", nargs="+", required=True, help="One or more mission CSV orbits")
    p.add_argument("--out", required=True, help="Output root for the sweep")
    p.add_argument("--camera", default="HyperScape100", help="Camera preset (configs/cameras.json)")
    p.add_argument("--rso", default="ISS", help="RSO / target name")
    p.add_argument("--base-blend", default="programmatic_setup.blend", help="Base .blend under Scene/")
    p.add_argument("--mags", type=float, nargs="+", default=[6, 9, 12], help="Target limiting magnitudes")
    p.add_argument("--fps", type=float, default=0.2, help="Output frame cadence (frames per second)")
    p.add_argument("--snr", type=float, default=5.0, help="SNR threshold defining the limiting magnitude")
    p.add_argument("--psf-px", type=float, default=0.5, help="Star PSF size target (px)")
    p.add_argument("--bbox", dest="bbox", action="store_true", default=True,
                   help="Write whole-target YOLO bounding boxes per frame (default on)")
    p.add_argument("--no-bbox", dest="bbox", action="store_false",
                   help="Skip bounding-box output")
    p.add_argument("--clean", dest="clean", action="store_true", default=False,
                   help="Also emit a noise-free pair (chaser_clean/ + detector_clean/) per frame")
    p.add_argument("--pointing-error", dest="pointing_error", action="store_true", default=False,
                   help="Simulate imperfect tracking: pan the boresight at --pointing-rate, "
                        "reversing at +/- --pointing-amp, so the target wanders off center")
    p.add_argument("--pointing-rate", type=float, default=0.002,
                   help="Pointing drift rate in deg/s (default 0.002)")
    p.add_argument("--pointing-amp", type=float, default=0.05,
                   help="Pointing error limit in deg, +/- (default 0.05)")
    p.add_argument("--pointing-axis", default="pan", choices=["pan", "tilt", "both"],
                   help="Axis the pointing error drifts along (default pan)")
    p.add_argument("--pristine", dest="pristine", action="store_true", default=True,
                   help="Also render no-streak reference frames (default on)")
    p.add_argument("--no-pristine", dest="pristine", action="store_false",
                   help="Skip the no-streak reference frames (physical only)")
    return p.parse_args()


def main():
    args = parse_args()
    phot = load_photometry(args.project_root, args.camera)
    mags = [int(m) if float(m).is_integer() else m for m in args.mags]
    mag_exp = {m: exposure_for_mag(m, phot, snr=args.snr) for m in mags}

    print("Magnitude -> exposure (limiting mag at SNR=%.1f):" % args.snr)
    for m in mags:
        print(f"  mag {m:>2} -> {mag_exp[m]*1000:.3f} ms")

    pointing = ({"rate": args.pointing_rate, "amp": args.pointing_amp, "axis": args.pointing_axis}
                if args.pointing_error else None)
    if pointing:
        print(f"Pointing error: {pointing['axis']} +/-{pointing['amp']:g} deg "
              f"at {pointing['rate']:g} deg/s")

    orbit_names = [Path(c).stem for c in args.csv]
    write_readme(args.out, orbit_names, mags, mag_exp, args.fps, args.pristine, args.clean, pointing)

    for csv_path in args.csv:
        orbit = Path(csv_path).stem
        dt = native_dt_seconds(csv_path)
        step = max(1, round(1.0 / (dt * args.fps)))
        print(f"\n=== orbit {orbit}  (native dt {dt:.2f}s -> frame_step {step} for {args.fps} fps) ===")
        for m in mags:
            run_mode(args, csv_path, Path(args.out) / orbit / f"mag{m:02d}_physical",
                     mag_exp[m], m, step, streak=True)
            if args.pristine:
                run_mode(args, csv_path, Path(args.out) / orbit / f"mag{m:02d}_pristine",
                         mag_exp[m], m, step, streak=False)
        # drop a copy of the README into each orbit folder so each dataset is self-describing
        odir = Path(args.out) / orbit
        if odir.exists():
            shutil.copyfile(Path(args.out) / "README.txt", odir / "README.txt")
    print(f"\nSweep complete -> {args.out}")


if __name__ == "__main__":
    main()
