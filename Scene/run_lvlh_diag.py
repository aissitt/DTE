"""Lightweight runner: scene setup + LVLH diagnostics (no rendering).

Usage:
    blender -b Scene/programmatic_setup.blend -P Scene/run_lvlh_diag.py -- --project_root /path/to/DTE
"""
import os
import sys

# add_dll_directory stub for non-Windows (same as run.py)
if not hasattr(os, "add_dll_directory"):
    os.add_dll_directory = lambda path: None

this_dir = os.path.dirname(os.path.abspath(__file__))
if this_dir not in sys.path:
    sys.path.insert(0, this_dir)

import argparse
from pathlib import Path


from config_loader import find_repo_root, load_run_config


def main():
    # ── Parse CLI args (after Blender's '--') ───────────────────────
    parser = argparse.ArgumentParser(description="LVLH diagnostics runner")
    parser.add_argument("--project_root", type=str, default=None)
    parser.add_argument("--config", type=str, default=None)
    args, _ = parser.parse_known_args()

    # ── Resolve project root and merge the run config ───────────────
    start = Path(args.project_root).expanduser() if args.project_root else Path(__file__).resolve().parent
    project_root = find_repo_root(start)
    print(f"[diag] project_root = {project_root}")
    merged = load_run_config(project_root=project_root,
                             config_path=Path(args.config) if args.config else None)

    # ── Ensure Blender site-packages ────────────────────────────────
    try:
        bexe = Path(sys.executable).resolve()
        broot = bexe.parent.parent
        pyver = f"python{sys.version_info.major}.{sys.version_info.minor}"
        candidate_site = broot / "4.3" / "python" / "lib" / pyver / "site-packages"
        if candidate_site.exists():
            sys.path.insert(0, str(candidate_site))
    except Exception:
        pass

    # ── Scene setup (creates RSO, Earth, cameras, etc.) ─────────────
    import scene_setup
    print("[diag] Running scene_setup.main() ...")
    scene_setup.main(merged)
    print("[diag] Scene setup complete.")

    # ── Animation (keyframes only, no rendering) ────────────────────
    # save_frames off so we only set keyframes
    diag_cfg = dict(merged)
    diag_cfg["save_frames"] = False
    diag_cfg["plot_orbit"] = False
    diag_cfg["plot_ellipsoid_coverage"] = False
    diag_cfg["save_orbit_summary"] = False
    diag_cfg["export_chaser_transforms"] = False
    diag_cfg["export_object_transforms"] = False
    # disable labeling so the save_frames=False guard doesn't raise
    diag_cfg.setdefault("labeling", {})
    if isinstance(diag_cfg["labeling"], dict):
        diag_cfg["labeling"].setdefault("dte", {})
        if isinstance(diag_cfg["labeling"]["dte"], dict):
            diag_cfg["labeling"]["dte"]["enable"] = False
    import animation_and_lighting
    print("[diag] Running animation (keyframes only, no render) ...")
    animation_and_lighting.main(diag_cfg)
    print("[diag] Animation complete.")

    # ── Static LVLH diagnostics (frame 0) ───────────────────────────
    import lvlh_diagnostics
    print("[diag] Running static LVLH diagnostics ...")
    lvlh_diagnostics.self_test_and_plot()
    print("[diag] Static diagnostics complete.")

    # ── Multi-frame LVLH consistency check ──────────────────────────
    print("[diag] Running multi-frame LVLH check ...")
    lvlh_diagnostics.multi_frame_check()
    print("[diag] Multi-frame check complete.")
    print(f"[diag] Plots saved to: {project_root / 'Scene' / 'Diagnostics'}")


if __name__ == "__main__":
    main()
