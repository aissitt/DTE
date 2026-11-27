r"""Runner that loads/merges config and calls scene_setup.main() + animation.

Usage:
blender -b Scene/programmatic_setup.blend -P Scene/run.py -- --project_root /path/to/DTE --run
"""
import os
import sys

# some bundled packages call os.add_dll_directory (Windows-only); stub a no-op on other platforms
if not hasattr(os, "add_dll_directory"):
    def add_dll_directory(path):
        return None
    os.add_dll_directory = add_dll_directory

# make local imports work
this_dir = os.path.dirname(os.path.abspath(__file__))
if this_dir not in sys.path:
    sys.path.insert(0, this_dir)

import argparse
import json
from pathlib import Path

# defer scene-module imports until after we've picked the config file
scene_setup = None
animation_and_lighting = None


from config_loader import find_repo_root, load_run_config


def main():
    parser = argparse.ArgumentParser(description='Run scene setup and animation')
    parser.add_argument('--project_root', help='Path to project root containing config.json')
    parser.add_argument('--config', help='Alternative config.json path')
    parser.add_argument('--run', action='store_true', help='Actually run scene setup and animation; without this the script prints merged config and exits')
    # Allow overrides for all original CONFIG keys
    parser.add_argument('--RSO_name', help='Target satellite name (Cassini, Sentinel-6, Jason-1)')
    parser.add_argument('--chaser_name', help='Chaser camera object name')
    parser.add_argument('--orbit_radius_km', type=float, help='Orbit radius in km')
    parser.add_argument('--inspection_orbit', help='Inspection pattern: COPLANAR, VBAR, NMC, CORKSCREW, TURNTABLE or EPHEMERIS_CSV')
    parser.add_argument('--delta_x', type=float, help='Inspection distance in meters')
    parser.add_argument('--z0', type=float, help='Initial radial offset')
    parser.add_argument('--orbit_inclination', type=float, help='Orbit inclination in radians')
    parser.add_argument('--orbit_multiplier', type=int, help='Number of orbital periods to simulate')
    parser.add_argument('--framerate', type=float, help='Simulation framerate in Hz (frames per second)')
    parser.add_argument('--frames', type=int, help='Total frames. If -1, compute from framerate and orbit duration')
    parser.add_argument('--start_time', help='Simulation start time (UTC)')
    parser.add_argument('--output_path', help='Where to save rendered frames')
    parser.add_argument('--export_chaser_transforms', action='store_true', help='Export chaser camera poses for 3D reconstruction')
    parser.add_argument('--export_object_transforms', action='store_true', help='Export RSO object transforms')
    parser.add_argument('--render_chaser', action='store_true', default=None, help='Render chaser camera (default: true)')
    parser.add_argument('--no_render_chaser', action='store_true', help='Disable chaser camera rendering')
    parser.add_argument('--transforms_style', choices=['nerf', 'opencv', 'both'], default=None,
                        help='Pose export style: NeRF (camera-to-world, OpenGL basis), OpenCV (world-to-camera R|t), or both')
    parser.add_argument('--export_transforms_frames', type=str, default=None,
                        help='Comma-separated list of transform frames to export: camera,world,lvlh (default: camera,world,lvlh)')
    parser.add_argument('--intrinsics_only', action='store_true',
                        help='Write camera_intrinsics.json (fx,fy,cx,cy,w,h,K) and exit without running animation/render')
    # --- MegaPose export controls ---
    parser.add_argument('--megapose_export', action='store_true',
                        help='Export a MegaPose-ready example folder (RGB, optional depth, camera_data.json, inputs/object_data.json, meshes/)')
    parser.add_argument('--megapose_output_dir', type=str, default=None,
                        help='Output folder for MegaPose example, e.g. megapose_examples/CassiniScene')
    parser.add_argument('--megapose_label', type=str, default=None,
                        help='Label to use under meshes/<label>/ and in object_data.json')
    parser.add_argument('--megapose_include_depth', action='store_true',
                        help='Include a depth EXR (mm) for MegaPose input')
    parser.add_argument('--megapose_bbox_mode', choices=['project'], default=None,
                        help='BBox strategy; "project" uses projected 3D bbox corners (fast, no mask)')
    parser.add_argument('--megapose_glb', type=str, default=None,
                        help='Path to the GLB CAD model to convert/export as OBJ+MTL')
    parser.add_argument('--megapose_textures_dir', type=str, default=None,
                        help='Directory containing texture PNGs to copy next to the OBJ/MTL')
    parser.add_argument('--megapose_depth_format', choices=['exr'], default=None,
                        help='Depth format for MegaPose (exr: float32 in mm)')
    parser.add_argument('--vbar_long_span', action='store_true', help='Use extended VBAR orbit (2 full periods)')
    parser.add_argument('--save_frames', action='store_true', help='Actually render and save image frames')
    parser.add_argument('--no_save_frames', action='store_true', help='Force save_frames=False (overrides config)')
    parser.add_argument('--frame_chunk_start', type=int, default=None,
                        help='First frame to render (inclusive). Earlier frames are keyframed but not rendered.')
    parser.add_argument('--frame_chunk_end', type=int, default=None,
                        help='Last frame to render (exclusive). Break after this frame.')
    parser.add_argument('--plot_orbit', action='store_true', help='Generate orbit visualization plots')
    parser.add_argument('--plot_ellipsoid_coverage', action='store_true', help='Plot and save ellipsoid binning/coverage')
    parser.add_argument('--save_orbit_summary', action='store_true',
                        help='Write orbit_summary.json after runs (off by default)')

    # Blender passes everything before '--' as its own args; only parse what follows.
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
    args, _ = parser.parse_known_args(argv)

    # where to look for config.json: explicit CLI paths first, then the .blend, the
    # script directory and the working directory
    candidates = []
    if args.project_root:
        candidates.append(Path(args.project_root).expanduser())
    if args.config:
        candidates.append(Path(args.config).expanduser().parent)
    try:
        import bpy as _bpy
        candidates.append(Path(_bpy.path.abspath('//')))
    except Exception:
        pass
    candidates.append(Path(__file__).resolve().parent)
    candidates.append(Path.cwd())

    config_path = None
    if args.config:
        cand = Path(args.config).expanduser().resolve()
        if cand.exists():
            config_path = cand
    if config_path is None:
        for cand in candidates:
            root = find_repo_root(cand)
            if (root / 'config.json').exists():
                config_path = root / 'config.json'
                break

    project_root = Path(args.project_root).expanduser().resolve() if args.project_root else (
        config_path.parent if config_path is not None else Path(__file__).resolve().parent)
    print(f"[run.py] config.json: {config_path if config_path else 'NOT FOUND'}")
    print(f"[run.py] project_root: {project_root}")

    # CLI overrides. store_true flags default to False when absent, so only carry
    # them through when True, otherwise they'd clobber file config
    cli_overrides = {}
    for k, v in vars(args).items():
        if k in ('project_root', 'config'):
            continue
        if v is None:
            continue
        if isinstance(v, bool):
            if v:
                cli_overrides[k] = v
            continue
        cli_overrides[k] = v

    merged = load_run_config(cli_cfg=cli_overrides, project_root=project_root,
                             config_path=config_path)

    # --no_save_frames wins over config save_frames=True
    if merged.get('no_save_frames'):
        merged['save_frames'] = False
    # render_chaser precedence: --no_render_chaser, then CLI --render_chaser, then config
    if merged.get('no_render_chaser'):
        merged['render_chaser'] = False
    print(f"[run.py] save_frames={merged.get('save_frames')} render_chaser={merged.get('render_chaser')} export_chaser_transforms={merged.get('export_chaser_transforms')} export_object_transforms={merged.get('export_object_transforms')} plot_orbit={merged.get('plot_orbit')} output_path={merged.get('output_path')}")
    print(f"[run.py] megapose_export={merged.get('megapose_export')} megapose_output_dir={merged.get('megapose_output_dir')} megapose_label={merged.get('megapose_label')}")

    # without --run, just print the merged config and exit
    run_requested = getattr(args, 'run', False)
    # fallback: argparse can miss Blender-passed args, so scan sys.argv after '--'
    if not run_requested:
        sa = sys.argv[:]
        if '--' in sa:
            tail = sa[sa.index('--')+1:]
        else:
            tail = sa
        if '--run' in tail:
            run_requested = True

    print(f"[run.py] run_requested={run_requested}")

    if not run_requested:
        print("Merged config:")
        print(json.dumps(merged, indent=2))
        return

    # prefer Blender's embedded site-packages so we don't import a local numpy source tree
    try:
        bexe = Path(sys.executable).resolve()
        pyver = f'python{sys.version_info.major}.{sys.version_info.minor}'
        for base in (bexe.parent, bexe.parent.parent):
            sites = sorted(base.glob(f'[0-9]*.[0-9]*/python/lib/{pyver}/site-packages'))
            if sites:
                sys.path.insert(0, str(sites[-1]))
                break
    except Exception:
        pass

    # import scene modules now that config and project_root are known
    try:
        print("[run.py] Importing Scene modules...")
        import traceback
        import scene_setup as _scene_setup
        import animation_and_lighting as _animation_and_lighting
        scene_setup = _scene_setup
        animation_and_lighting = _animation_and_lighting
        print("[run.py] Imported Scene modules successfully")
    except Exception as e:
        print(f"Failed to import required Scene modules after config merge: {e}")
        traceback.print_exc()
        raise

    # point Blender's temp dir at TMPDIR if set (compute-node /tmp can fill up)
    try:
        import bpy as _bpy
        _tmpdir = os.environ.get("TMPDIR")
        if _tmpdir:
            os.makedirs(_tmpdir, exist_ok=True)
            _bpy.context.preferences.filepaths.temporary_directory = _tmpdir
            print(f"[run.py] Blender temporary_directory set to {_tmpdir}")
    except Exception as e:
        print(f"[run.py] WARNING: could not set Blender temporary_directory: {e}")

    # setup then animation, same Blender process
    try:
        print("[run.py] Running scene_setup.main()")
        scene_setup.main(merged)
        print("[run.py] scene_setup.main() completed")
    except Exception as e:
        print(f"[run.py] scene_setup.main() raised: {e}")
        import traceback
        traceback.print_exc()
        raise

    try:
        if str(merged.get('inspection_orbit', '')).upper() == 'TURNTABLE':
            print("[run.py] Running turntable.render_turntable() (object-centric GT-pose mode)")
            import turntable as _turntable
            _turntable.render_turntable(merged)
            print("[run.py] turntable.render_turntable() completed")
        elif str(merged.get('inspection_orbit', '')).upper() == 'EPHEMERIS_CSV':
            print("[run.py] Running ephemeris_mode.render_from_csv() (CSV mission mode)")
            import ephemeris_mode as _ephemeris_mode
            _ephemeris_mode.render_from_csv(merged)
            print("[run.py] ephemeris_mode.render_from_csv() completed")
        else:
            print("[run.py] Running animation_and_lighting.main()")
            animation_and_lighting.main(merged)
            print("[run.py] animation_and_lighting.main() completed")
    except Exception as e:
        print(f"[run.py] animation/turntable run raised: {e}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == '__main__':
    main()
