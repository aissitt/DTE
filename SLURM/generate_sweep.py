#!/usr/bin/env python3
"""Generate config directories and manifest for the DTE orbit sweep.

Creates configs/sweep/<task_id>/ with per-task orbit_config.json and
render_config.json, plus a config.json pointing to them, and writes
SLURM/sweep_manifest.json for run_sweep.sbatch. Physical and non-physical
variants of every task, each RSO x orbit x standoff, LVLH plus three tumble rates.

Usage:
    python3 SLURM/generate_sweep.py [--sweep-dir DIR] [--manifest FILE]
"""

import os
import itertools

from sweep_common import PROJECT_ROOT, SCRIPT_DIR, finish, output_args, tumble_rates, write_task

RSOS = ["Jason-1", "Clementine", "ICESatB"]
ORBITS = ["VBAR", "COPLANAR", "CORKSCREW", "NMC"]
DELTA_XS = [10, 30, 50]
TUMBLE_DOMINANT_RATES = [1, 5, 10]
FRAMERATE = 0.2

SWEEP_PARENT = os.environ.get("DTE_SWEEP_OUTPUT", str(PROJECT_ROOT / "output_runs"))
PHYSICAL_OUTPUT = f"{SWEEP_PARENT}/physical"
NON_PHYSICAL_OUTPUT = f"{SWEEP_PARENT}/non-physical"


def build_task(sweep_dir, task_id, rso, orbit, dx, attitude, tumble_rate, physical):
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
        "output_path": PHYSICAL_OUTPUT if physical else NON_PHYSICAL_OUTPUT,
        "use_brdf": physical,
        "disable_reflective_sat_materials": not physical,
    }
    phys_tag = "physical" if physical else "non-physical"
    att_tag = f"tumble{tumble_rate}dpm" if attitude == "tumble" else attitude
    return write_task(sweep_dir, task_id, orbit_overrides, render_overrides,
                      f"{rso} {orbit} dx{dx} {att_tag} {phys_tag}")


def main():
    args = output_args(PROJECT_ROOT / "configs" / "sweep", SCRIPT_DIR / "sweep_manifest.json")
    manifest = []
    task_id = 0
    for physical in [True, False]:
        for rso, orbit, dx in itertools.product(RSOS, ORBITS, DELTA_XS):
            manifest.append(build_task(args.sweep_dir, task_id, rso, orbit, dx, "lvlh", 0, physical))
            task_id += 1
            for rate in TUMBLE_DOMINANT_RATES:
                manifest.append(build_task(args.sweep_dir, task_id, rso, orbit, dx, "tumble", rate, physical))
                task_id += 1
    finish(manifest, args.sweep_dir, args.manifest, "run_sweep.sbatch", concurrency=8)


if __name__ == "__main__":
    main()
