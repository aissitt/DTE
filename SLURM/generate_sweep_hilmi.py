#!/usr/bin/env python3
"""Generate config directories and manifest for the HIL-MI yaw sweep: one task per
RSO, the fixed rig only (no chaser render), yaw at 60 deg/min about body Z at 2 fps.

Creates configs/sweep_hilmi/<task_id>/ and writes SLURM/sweep_manifest_hilmi.json
for run_sweep_hilmi.sbatch.

Usage:
    python3 SLURM/generate_sweep_hilmi.py [--sweep-dir DIR] [--manifest FILE]
"""

import os

from sweep_common import PROJECT_ROOT, SCRIPT_DIR, finish, output_args, write_task

RSOS = ["Jason-1", "Clementine", "ICESatB"]
FRAMERATE = 2.0
YAW_RATE_DPM = 60.0
ORBIT_TYPE = "COPLANAR"
DELTA_X = 30
OUTPUT_PATH = os.environ.get("DTE_SWEEP_OUTPUT", str(PROJECT_ROOT / "output_runs" / "hilmi"))


def build_task(sweep_dir, task_id, rso):
    orbit_overrides = {
        "vbar_long_span": False,
        "RSO_name": rso,
        "inspection_orbit": ORBIT_TYPE,
        "delta_x": DELTA_X,
        "rso_attitude_mode": "tumble",
        "rso_cam_fixed": False,
        "rso_tumble_rate_x_deg_min": 0.0,
        "rso_tumble_rate_y_deg_min": 0.0,
        "rso_tumble_rate_z_deg_min": YAW_RATE_DPM,
    }
    render_overrides = {
        "framerate": FRAMERATE,
        "output_path": OUTPUT_PATH,
        "use_brdf": True,
        "disable_reflective_sat_materials": False,
        "render_chaser": False,
        "plot_orbit": True,
        "hilmi_cameras": {"enable": True, "export": True, "render": True},
    }
    return write_task(sweep_dir, task_id, orbit_overrides, render_overrides, f"{rso} hilmi yaw1dps")


def main():
    args = output_args(PROJECT_ROOT / "configs" / "sweep_hilmi", SCRIPT_DIR / "sweep_manifest_hilmi.json")
    manifest = [build_task(args.sweep_dir, task_id, rso) for task_id, rso in enumerate(RSOS)]
    finish(manifest, args.sweep_dir, args.manifest, "run_sweep_hilmi.sbatch")


if __name__ == "__main__":
    main()
