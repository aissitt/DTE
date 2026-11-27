#!/usr/bin/env python3
"""Run render_earth_lighting_test() in Blender for a known-good reference render.
Sanity-checks the scene setup and shader pipeline.

Usage:
    blender -b Scene/programmatic_setup.blend -P Validation/run_earth_test.py -- \
        --project_root <repo> \
        --output_dir <repo>/Validation/results/earth_test
"""
import os
import sys
import argparse
from pathlib import Path


# Add Scene/ to path
script_dir = os.path.dirname(os.path.abspath(__file__))
scene_dir = os.path.join(os.path.dirname(script_dir), "Scene")
if scene_dir not in sys.path:
    sys.path.insert(0, scene_dir)


def parse_args():
    argv = sys.argv
    if '--' in argv:
        argv = argv[argv.index('--') + 1:]
    else:
        argv = []
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_root", required=True)
    parser.add_argument("--output_dir", default="Validation/results/earth_test")
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--phase_deg", type=float, default=None,
                        help="Camera phase angle relative to sun: 0 = full sunlit "
                             "(default), 90 = half-disk (terminator), 180 = night side.")
    parser.add_argument("--distance_km", type=float, default=8000.0,
                        help="Camera distance from Earth center in km. 8000 = "
                             "near-LEO closeup; 50000 ~= GEO-style full-disk view.")
    parser.add_argument("--orbit_radius_km", type=float, default=7090.0)
    parser.add_argument("--start_time", default="2025-02-08 08:46:03")
    parser.add_argument("--hide_atmo", action="store_true",
                        help="Hide the atmosphere shell.")
    parser.add_argument("--hide_clouds", action="store_true",
                        help="Hide the clouds mesh from render (debug rim sources).")
    return parser.parse_args(argv)


def main():
    args = parse_args()
    root = Path(args.project_root)
    output_dir = args.output_dir
    if not Path(output_dir).is_absolute():
        output_dir = str(root / output_dir)
    os.makedirs(output_dir, exist_ok=True)

    import scene_setup
    cfg = {
        "project_root": str(root),
        "use_brdf": True,
        "use_gpu": True,
        "compute_backend": "OPTIX",
        "render_engine": "CYCLES",
        "RSO_name": "Jason-1",
        "orbit_radius_km": args.orbit_radius_km,
        "start_time": args.start_time,
        "orbit_inclination": 0.0,
    }
    if args.hide_atmo:
        cfg["hide_atmosphere"] = True
    if args.hide_clouds:
        cfg["hide_clouds"] = True
    print("[TEST] Initializing scene via scene_setup.main()")
    scene_setup.main(cfg)
    print("[TEST] Scene initialization complete")

    from rendering_utils import render_earth_lighting_test
    print(f"[TEST] Running render_earth_lighting_test → {output_dir}")
    render_earth_lighting_test(
        output_path=output_dir,
        frame_number=0,
        distance_km=args.distance_km,
        resolution=(args.resolution, args.resolution),
        phase_deg=args.phase_deg,
    )
    print("[TEST] Done.")


if __name__ == "__main__":
    main()
