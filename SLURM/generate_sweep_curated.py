#!/usr/bin/env python3
"""Generate configs and manifest for the curated reference dataset.

Five segmented RSOs at LEO, V-bar and NMC inspection, three attitude regimes
(LVLH-fixed, slow tumble, fast tumble), each in the physics-grounded and heuristic
rendering regimes: 60 tasks. Chaser plus the four in-plane monitoring cameras, one
orbit at 0.1 fps (umbra frames skipped). The official split holds out Sentinel-6.

Distances are set per RSO so the spacecraft stays in frame: the standoff d is the
distance at which its bounding sphere (half the diagonal of the dimensions in
CAD/Sat_Dimensions.json) fills 90% of the camera's half field of view. Monitoring
cameras sit at d on each axis, and delta_x = 4 d, because both trajectories come
within about delta_x / 4 of the RSO (NMC semi-axes delta_x / 2 and delta_x / 4; the
V-bar pass comes within 2 delta_x / (3 pi), about 0.21 delta_x).

With --robustness it instead writes the perturbation set for the robustness
baselines: the Sentinel-6 NMC LVLH physics-grounded test scenario at 1.5 and 2 times
its standoff and at start times shifted by 3 and 6 months (solar phase).

Usage:
    python3 SLURM/generate_sweep_curated.py [--robustness]
    MANIFEST=SLURM/sweep_manifest_curated.json sbatch --array=0-59 SLURM/run_sweep.sbatch
"""

import itertools
import json
import os
import math
import sys

from sweep_common import PROJECT_ROOT, SCRIPT_DIR, finish, output_args, tumble_rates, write_task

RSOS = ["Jason-1", "Clementine", "ICESatB", "ICESat-2", "Sentinel-6"]
TEST_RSOS = {"Sentinel-6"}
ORBITS = ["VBAR", "NMC"]
LENS_MM = 50.0
SENSOR_MM = 36.0
FILL = 0.9
ATTITUDES = [("lvlh", 0), ("tumble", 6), ("tumble", 30)]
FRAMERATE = 0.1
OUTPUT_ROOT = os.environ.get("DTE_SWEEP_OUTPUT", str(PROJECT_ROOT / "output_runs" / "curated"))


ROBUSTNESS = [("dist1.5x", {"distance_scale": 1.5}), ("dist2x", {"distance_scale": 2.0}),
              ("t+3mo", {"start_time": "2025-05-08 08:46:03"}),
              ("t+6mo", {"start_time": "2025-08-08 08:46:03"})]


def standoff_m(rso):
    """Distance at which the RSO's bounding sphere fills FILL of the half field of view."""
    dims = json.loads((PROJECT_ROOT / "CAD" / "Sat_Dimensions.json").read_text())
    entries = dims if isinstance(dims, list) else dims.get("satellites", [])
    e = next(x for x in entries if rso == x.get("Satellite") or rso in x.get("Aliases", []))
    radius = 0.5 * math.sqrt(sum((e[k] / 100.0) ** 2 for k in ("Depth_cm", "Length_cm", "Height_cm")))
    half_fov = math.atan(0.5 * SENSOR_MM / LENS_MM)
    return math.ceil(10.0 * radius / math.sin(FILL * half_fov)) / 10.0


def build_task(sweep_dir, task_id, rso, orbit, attitude, rate, physical, extra_orbit=None, tag=None):
    regime = "physical" if physical else "heuristic"
    split = "test" if rso in TEST_RSOS else "train"
    extra_orbit = dict(extra_orbit or {})
    d = standoff_m(rso) * extra_orbit.pop("distance_scale", 1.0)
    orbit_overrides = {
        "RSO_name": rso,
        "inspection_orbit": orbit,
        "delta_x": round(4.0 * d, 1),
        "rso_attitude_mode": attitude,
        "rso_cam_fixed": False,
        **tumble_rates(attitude, rate),
        **extra_orbit,
    }
    render_overrides = {
        "framerate": FRAMERATE,
        "output_path": f"{OUTPUT_ROOT}/{regime}/{split}" if tag is None else f"{OUTPUT_ROOT}/robustness/{tag}",
        "use_brdf": physical,
        "disable_reflective_sat_materials": not physical,
        "hilmi_cameras": {"enable": True, "export": True, "render": True,
                          "vbar_offset_m": d, "hbar_offset_m": d},
        "export_transforms_frames": ["camera", "world", "lvlh", "body"],
    }
    att_tag = f"tumble{rate}dpm" if attitude == "tumble" else attitude
    entry = write_task(sweep_dir, task_id, orbit_overrides, render_overrides,
                       f"{rso} {orbit} standoff{d:g}m {att_tag} {regime} {split}")
    entry.update({"rso": rso, "orbit": orbit, "attitude": att_tag, "regime": regime,
                  "split": split if tag is None else f"robustness:{tag}"})
    return entry


def main():
    robust = "--robustness" in sys.argv
    if robust:
        sys.argv.remove("--robustness")
        args = output_args(PROJECT_ROOT / "configs" / "sweep_curated_robustness",
                           SCRIPT_DIR / "sweep_manifest_curated_robustness.json")
        manifest = [build_task(args.sweep_dir, i, "Sentinel-6", "NMC", "lvlh", 0, True, extra, tag)
                    for i, (tag, extra) in enumerate(ROBUSTNESS)]
        finish(manifest, args.sweep_dir, args.manifest, "run_sweep.sbatch")
        return
    args = output_args(PROJECT_ROOT / "configs" / "sweep_curated",
                       SCRIPT_DIR / "sweep_manifest_curated.json")
    manifest = []
    for task_id, (physical, rso, orbit, (attitude, rate)) in enumerate(
            itertools.product([True, False], RSOS, ORBITS, ATTITUDES)):
        manifest.append(build_task(args.sweep_dir, task_id, rso, orbit, attitude, rate, physical))
    finish(manifest, args.sweep_dir, args.manifest, "run_sweep.sbatch")


if __name__ == "__main__":
    main()
