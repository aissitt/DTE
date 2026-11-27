"""Shared pieces of the sweep generators.

The three generators (generate_sweep, generate_sweep_hilmi, generate_sweep_rpo) differ
only in their parameter grids and a handful of render keys, so the orbit and render
templates and the task writer live here. Each generator passes its overrides to
write_task, which writes orbit_config.json, render_config.json and the driver
config.json for one task and returns its manifest entry.
"""

import argparse
import copy
import json
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

ORBIT_BASE = {
    "orbit_radius_km": 7090.0,
    "start_time": "2025-02-08 08:46:03",
    "orbit_inclination": 0.0,
    "chaser_name": "Chaser Cam",
    "rso_spin_angle_deg": 0.0,
    "rso_spin_rate_deg_min": 0.0,
    "z0": 0,
    "orbit_multiplier": 1,
    "mode": "single",
    "multi_orbit_radius_km": [718],
    "vbar_long_span": True,
}

RENDER_BASE = {
    "framerate": 0.2,
    "frames": -1,
    "ephemeris_file": "Skyfield/de430t.bsp",
    "cad_dir": "CAD",
    "results_root": "3dgs_runs",
    "satellite_scale_mode": "per_axis",
    "camera": {
        "lens_mm": 50.0,
        "sensor_width_mm": 36.0,
        "clip_start_m": 0.1,
        "clip_end_km": 20000,
        "resolution_x": 640,
        "resolution_y": 640,
    },
    "plot_templates": {
        "orbit_plot": "orbit_plot_dx{delta_x}_z0{z0}_frames{total_frames}.png",
        "ellipsoid_coverage": "ellipsoid_coverage_{inspection_orbit}_{RSO_name}_dx{delta_x}_frames{total_frames}.png",
        "octree_coverage": "octree_coverage_{inspection_orbit}_{RSO_name}_dx{delta_x}_frames{total_frames}.png",
    },
    "filter_eclipse": True,
    "render_engine": "CYCLES",
    "use_gpu": True,
    "compute_backend": "OPTIX",
    "save_orbit_summary": True,
    "save_frames": True,
    "render_chaser": True,
    "render_depth": True,
    "plot_orbit": False,
    "hilmi_cameras": {
        "enable": False,
        "export": False,
        "vision_convention": True,
        "render": False,
    },
}

TUMBLE_RATIO = (1.0, 0.5, 1.0 / 6)


def tumble_rates(attitude, dominant_rate_deg_min):
    """Body-rate keys for an attitude: the dominant rate split 6:3:1 over X, Y, Z for
    tumble, zero otherwise."""
    if attitude == "tumble":
        return {f"rso_tumble_rate_{ax}_deg_min": round(dominant_rate_deg_min * r, 2)
                for ax, r in zip("xyz", TUMBLE_RATIO)}
    return {f"rso_tumble_rate_{ax}_deg_min": 0.0 for ax in "xyz"}


def write_task(sweep_dir, task_id, orbit_overrides, render_overrides, description):
    """Write one task's config directory and return its manifest entry."""
    task_dir = Path(sweep_dir) / f"{task_id:03d}"
    task_dir.mkdir(parents=True, exist_ok=True)

    orbit_cfg = copy.deepcopy(ORBIT_BASE)
    orbit_cfg.update(orbit_overrides)
    orbit_path = task_dir / "orbit_config.json"
    orbit_path.write_text(json.dumps(orbit_cfg, indent=2) + "\n")

    render_cfg = copy.deepcopy(RENDER_BASE)
    for key, value in render_overrides.items():
        if isinstance(value, dict) and isinstance(render_cfg.get(key), dict):
            render_cfg[key].update(value)
        else:
            render_cfg[key] = value
    render_path = task_dir / "render_config.json"
    render_path.write_text(json.dumps(render_cfg, indent=2) + "\n")

    config = {
        "configs": {
            "orbit": str(orbit_path),
            "scoring": str(PROJECT_ROOT / "configs" / "scoring_config.json"),
            "labeling": str(PROJECT_ROOT / "configs" / "labeling_config.json"),
            "render": str(render_path),
        }
    }
    config_path = task_dir / "config.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    return {"id": task_id, "config_path": str(config_path), "description": description}


def output_args(default_sweep_dir, default_manifest):
    """--sweep-dir and --manifest, so a generator can write somewhere other than the repo."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep-dir", type=Path, default=default_sweep_dir)
    ap.add_argument("--manifest", type=Path, default=default_manifest)
    return ap.parse_args()


def finish(manifest, sweep_dir, manifest_path, sbatch_name, concurrency=None):
    Path(manifest_path).write_text(json.dumps(manifest, indent=2) + "\n")
    tail = f"%{concurrency}" if concurrency else ""
    print(f"Generated {len(manifest)} tasks in {sweep_dir}/")
    print(f"Manifest: {manifest_path}")
    print(f"Submit:   sbatch --array=0-{len(manifest) - 1}{tail} {SCRIPT_DIR}/{sbatch_name}")
