#!/usr/bin/env python3
"""Generate config directories and manifest for the RPO sweep: physical rendering
with the HIL-MI multi-camera rig and the chaser, each RSO x orbit x standoff, LVLH
plus three tumble rates.

Creates configs/sweep_rpo/<task_id>/ and writes SLURM/sweep_manifest_rpo.json
for run_sweep_rpo.sbatch.

Usage:
    python3 SLURM/generate_sweep_rpo.py [--sweep-dir DIR] [--manifest FILE]
"""

import os
import itertools

from sweep_common import PROJECT_ROOT, SCRIPT_DIR, finish, output_args, tumble_rates, write_task

RSOS = ["Jason-1", "Clementine", "ICESatB"]
ORBITS = ["VBAR", "COPLANAR", "CORKSCREW", "NMC"]
DELTA_XS = [10, 30, 50]
TUMBLE_DOMINANT_RATES = [1, 5, 10]
FRAMERATE = 0.2
OUTPUT_PATH = os.environ.get("DTE_SWEEP_OUTPUT", str(PROJECT_ROOT / "output_runs" / "rpo"))


def build_task(sweep_dir, task_id, rso, orbit, dx, attitude, tumble_rate):
    orbit_overrides = {
        "RSO_name": rso,
        "inspection_orbit": orbit,
        "delta_x": dx,
        "rso_attitude_mode": attitude,
        "rso_cam_fixed": False,
        **tumble_rates(attitude, tumble_rate),
    }
    render_overrides = {
        "framerate": FRAMERATE,
        "output_path": OUTPUT_PATH,
        "use_brdf": True,
        "disable_reflective_sat_materials": False,
        "plot_orbit": True,
        "hilmi_cameras": {"enable": True, "export": True, "render": True},
    }
    att_tag = f"tumble{tumble_rate}dpm" if attitude == "tumble" else attitude
    return write_task(sweep_dir, task_id, orbit_overrides, render_overrides,
                      f"{rso} {orbit} dx{dx} {att_tag}")


def main():
    args = output_args(PROJECT_ROOT / "configs" / "sweep_rpo", SCRIPT_DIR / "sweep_manifest_rpo.json")
    manifest = []
    task_id = 0
    for rso, orbit, dx in itertools.product(RSOS, ORBITS, DELTA_XS):
        manifest.append(build_task(args.sweep_dir, task_id, rso, orbit, dx, "lvlh", 0))
        task_id += 1
        for rate in TUMBLE_DOMINANT_RATES:
            manifest.append(build_task(args.sweep_dir, task_id, rso, orbit, dx, "tumble", rate))
            task_id += 1
    finish(manifest, args.sweep_dir, args.manifest, "run_sweep_rpo.sbatch")


if __name__ == "__main__":
    main()
