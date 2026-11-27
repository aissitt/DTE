#!/usr/bin/env python3
"""Spacecraft material look-development: each segmented RSO under front, side and rim
lighting, with the measured materials (configs/spacecraft_materials.json) and as modelled.

    blender -b Scene/programmatic_setup.blend --python-exit-code 1 \
        -P Validation/render_spacecraft_lookdev.py -- --project_root <DTE> --output_dir <dir>
"""
import os
import sys
import argparse

script_dir = os.path.dirname(os.path.abspath(__file__))
scene_dir = os.path.join(os.path.dirname(script_dir), "Scene")
if scene_dir not in sys.path:
    sys.path.insert(0, scene_dir)


def main():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--project_root", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--rsos", default="Jason-1,Clementine,ICESatB,Sentinel-6")
    p.add_argument("--distance_m", type=float, default=18.0)
    args = p.parse_args(argv)

    import scene_setup
    from rendering_utils import render_satellite_lighting_variants, get_satellite_object
    for rso in args.rsos.split(","):
        for measured in (True, False):
            cfg = {
                "project_root": args.project_root, "use_brdf": True, "use_gpu": True,
                "compute_backend": "OPTIX", "render_engine": "CYCLES", "RSO_name": rso,
                "orbit_radius_km": 7090.0, "start_time": "2025-02-08 08:46:03", "orbit_inclination": 0.0,
                "labeling": {"dte": {"enable": True}}, "spacecraft_materials": measured,
                "hilmi_cameras": {"enable": False},
            }
            scene_setup.main(cfg)
            sat = get_satellite_object(rso)
            tag = "measured" if measured else "modelled"
            render_satellite_lighting_variants(
                sat_name=sat.name if sat else rso,
                output_dir=os.path.join(args.output_dir, f"{rso}_{tag}"),
                conditions=("frontlit", "sidelit", "rimlit", "softfront"),
                cam_distance_m=args.distance_m, resolution_x=640, resolution_y=640, isolate=False)


if __name__ == "__main__":
    main()
