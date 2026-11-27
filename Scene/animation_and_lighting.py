import sys
import os
import json
import csv
import glob
from pathlib import Path

import bpy
import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Make sure the script directory is in path for local imports
script_dir = os.path.dirname(bpy.data.filepath)
if script_dir not in sys.path:
    sys.path.append(script_dir)

from config_loader import find_repo_root, load_run_config, run_config, parse_cli_overrides
from utils import (
    SCENE_UNIT_IN_METERS, EARTH_RADIUS_KM,
    get_orbit_duration, get_orbit_type_str, build_scenario_folder,
    clear_sunlight, clear_blender_cache, reset_gridsearch_debug,
    print_blender_data_block_counts,
)
from camera_utils import hilmi_folders
from viewpoint_scoring import (
    print_gridsearch_debug_summary, GRIDSEARCH_DEBUG,
    analyze_ellipsoid_viewpoint_coverage_from_axes, save_ellipsoid_coverage_results,
)
from import_objects import get_satellite_dimensions, setup_sun_light
from animation_core import (
    animate_sun_light, animate_moon, animate_earth, animate_RSO_and_chaser
)

# File paths for data sources - will be resolved from `config.json` / repo_root below
EPHEMERIS_FILE = None
DEFAULT_OVERHEAD_OFFSET_KM = np.array([0, 1, 0.25])  # Optional overhead cam offset

# ======================
# CONFIG (merged from config.json and CLI)
# ======================

# Determine repo root and load config.json
script_dir = os.path.dirname(bpy.data.filepath)
if script_dir not in sys.path:
    sys.path.append(script_dir)

# The merged run config for this process. It is the same dict object every module sees
# through config_loader.run_config(), so main() updating it updates them all.
CONFIG = run_config()
repo_root = Path(CONFIG.get('project_root') or find_repo_root(script_dir or None))
if str(repo_root) not in sys.path:
    sys.path.append(str(repo_root))

# Ephemeris path and the fallback output root, resolved against the repo root
_repo_root = Path(repo_root)
ephem_cfg = CONFIG.get('ephemeris_file')
if ephem_cfg:
    ephem_path = Path(ephem_cfg)
    if not ephem_path.is_absolute():
        ephem_path = (_repo_root / ephem_path).resolve()
    EPHEMERIS_FILE = str(ephem_path)
else:
    EPHEMERIS_FILE = str((_repo_root / 'Skyfield' / 'de430t.bsp').resolve())

resolved_base_default = CONFIG.get('output_path') or str((_repo_root / 'Scene' / 'Datasets').resolve())

# ==========================
# MegaPose helpers
# ==========================

def _resolve_project_relative_path(path_value, cfg, *, prefer_scene_subdir: bool = False):
    """Resolve Blender-style, relative, or absolute paths using cfg/project_root."""
    if not path_value:
        return None
    cfg = cfg or {}
    try:
        if isinstance(path_value, str) and path_value.startswith('//'):
            return bpy.path.abspath(path_value)
        p = Path(path_value)
        if not p.is_absolute():
            base = Path(cfg.get('project_root') or repo_root or Path.cwd())
            if prefer_scene_subdir:
                parts = [part.lower() for part in p.parts]
                if not parts or parts[0] != 'scene':
                    return str((base / 'Scene' / p).resolve())
            return str((base / p).resolve())
        return str(p.resolve())
    except Exception:
        return str(path_value)


def _default_megapose_output_dir(cfg):
    cfg = cfg or {}
    base = Path(cfg.get('project_root') or repo_root or Path.cwd())
    megapose_root = base / 'Scene' / 'megapose_examples'
    return _scenario_megapose_dir(cfg, megapose_root)


def _scenario_megapose_dir(cfg, base_path):
    base_path = Path(base_path)
    RSO = cfg.get('RSO_name', CONFIG.get('RSO_name', 'RSO'))
    orbit_radius = cfg.get('orbit_radius_km', CONFIG.get('orbit_radius_km', 0))
    inspection = cfg.get('inspection_orbit', CONFIG.get('inspection_orbit', 'COPLANAR'))
    delta_x = cfg.get('delta_x', CONFIG.get('delta_x', 20))
    folder = build_scenario_folder(RSO, orbit_radius, inspection, delta_x, str(base_path), create=True, cfg=cfg)
    return str(Path(folder).resolve())


def _compute_scene_id(cfg: dict) -> str:
    try:
        import hashlib
        payload = {
            "RSO_name": cfg.get("RSO_name"),
            "chaser_name": cfg.get("chaser_name"),
            "orbit_radius_km": cfg.get("orbit_radius_km"),
            "orbit_inclination": cfg.get("orbit_inclination"),
            "inspection_orbit": cfg.get("inspection_orbit"),
            "delta_x": cfg.get("delta_x"),
            "z0": cfg.get("z0"),
            "start_time": cfg.get("start_time"),
            "orbit_multiplier": cfg.get("orbit_multiplier"),
            "vbar_long_span": cfg.get("vbar_long_span"),
            "rso_attitude_mode": cfg.get("rso_attitude_mode", "lvlh"),
            "rso_cam_fixed": cfg.get("rso_cam_fixed", False),
            "rso_spin_angle_deg": cfg.get("rso_spin_angle_deg"),
            "rso_spin_rate_deg_min": cfg.get("rso_spin_rate_deg_min"),
            "rso_tumble_rate_x_deg_min": cfg.get("rso_tumble_rate_x_deg_min"),
            "rso_tumble_rate_y_deg_min": cfg.get("rso_tumble_rate_y_deg_min"),
            "rso_tumble_rate_z_deg_min": cfg.get("rso_tumble_rate_z_deg_min"),
            "framerate": cfg.get("framerate"),
            "frames": cfg.get("frames"),
            "camera": cfg.get("camera"),
            "filter_eclipse": cfg.get("filter_eclipse"),
            "render_engine": cfg.get("render_engine"),
            "use_brdf": cfg.get("use_brdf"),
            "disable_reflective_sat_materials": cfg.get("disable_reflective_sat_materials"),
            "spacecraft_materials": cfg.get("spacecraft_materials", True),
        }
        raw = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
        h = hashlib.sha1(raw).hexdigest()[:12]
        return f"scene_{h}"
    except Exception:
        return "scene_unknown"


def _write_run_metadata(folder, cfg, total_frames, seconds_total, output_path, plot_path, sequence_segments=None):
    try:
        scene_id = _compute_scene_id(cfg)
        seq_list = []
        if isinstance(sequence_segments, list) and sequence_segments:
            for idx, seg in enumerate(sequence_segments):
                seq_list.append({
                    "sequence_id": f"{scene_id}_seq{idx:03d}",
                    "start_frame": seg.get("start_frame"),
                    "end_frame": seg.get("end_frame"),
                    "frame_count": seg.get("frame_count"),
                })
        meta = {
            "scene_id": scene_id,
            "scenario_folder": str(Path(folder).resolve()),
            "images_folder": str(Path(output_path).resolve()) if output_path else None,
            "frames": total_frames,
            "seconds_total": seconds_total,
            "framerate": cfg.get("framerate"),
            "sequences": seq_list,
            "orbit": {
                "RSO_name": cfg.get("RSO_name"),
                "chaser_name": cfg.get("chaser_name"),
                "orbit_radius_km": cfg.get("orbit_radius_km"),
                "orbit_inclination": cfg.get("orbit_inclination"),
                "inspection_orbit": cfg.get("inspection_orbit"),
                "delta_x_m": cfg.get("delta_x"),
                "z0_m": cfg.get("z0"),
                "start_time": cfg.get("start_time"),
                "orbit_multiplier": cfg.get("orbit_multiplier"),
                "vbar_long_span": cfg.get("vbar_long_span"),
                "rso_attitude_mode": cfg.get("rso_attitude_mode", "lvlh"),
                "rso_cam_fixed": cfg.get("rso_cam_fixed", False),
                "rso_spin_angle_deg": cfg.get("rso_spin_angle_deg"),
                "rso_spin_rate_deg_min": cfg.get("rso_spin_rate_deg_min"),
                "rso_tumble_rate_x_deg_min": cfg.get("rso_tumble_rate_x_deg_min"),
                "rso_tumble_rate_y_deg_min": cfg.get("rso_tumble_rate_y_deg_min"),
                "rso_tumble_rate_z_deg_min": cfg.get("rso_tumble_rate_z_deg_min"),
                "mode": cfg.get("mode"),
                "multi_orbit_radius_km": cfg.get("multi_orbit_radius_km"),
            },
            "render": {
                "output_path": cfg.get("output_path"),
                "ephemeris_file": cfg.get("ephemeris_file"),
                "results_root": cfg.get("results_root"),
                "satellite_scale_mode": cfg.get("satellite_scale_mode"),
                "camera": cfg.get("camera"),
                "filter_eclipse": cfg.get("filter_eclipse"),
                "use_brdf": cfg.get("use_brdf"),
                "render_engine": cfg.get("render_engine"),
                "disable_reflective_sat_materials": cfg.get("disable_reflective_sat_materials"),
                "spacecraft_materials": cfg.get("spacecraft_materials", True),
                "transforms_style": cfg.get("transforms_style"),
                "export_transforms_frames": cfg.get("export_transforms_frames"),
                "save_frames": cfg.get("save_frames"),
                "plot_orbit": cfg.get("plot_orbit"),
                "hilmi_cameras": cfg.get("hilmi_cameras"),
            },
            "labeling": cfg.get("labeling"),
            "scoring": cfg.get("scoring"),
        }
        out_path = Path(folder) / "run_metadata.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, default=str)
        print(f"[RUN] Wrote metadata: {out_path}")
    except Exception as e:
        print(f"[RUN] WARNING: Failed to write metadata: {e}")


def _make_video(images_folder, orbit_folder, fps=30, video_name="render.mp4", glob_prefix="frame_"):
    """Stitch rendered frames ({glob_prefix}*.png in images_folder) into an mp4 via ffmpeg.

    Video is written to orbit_folder/video_name at the given fps.
    """
    import subprocess
    images_folder = str(images_folder)
    orbit_folder = str(orbit_folder)
    if glob_prefix == "depth_":
        try:
            from depth_video import make_depth_video
            if make_depth_video(images_folder, os.path.join(orbit_folder, video_name), fps=fps, glob_prefix=glob_prefix):
                return
        except Exception as e:
            print(f"[VIDEO] Depth preview failed ({e}), writing the raw depth video.")
    pattern = os.path.join(images_folder, f"{glob_prefix}*.png")
    frames = sorted(glob.glob(pattern))
    if not frames:
        print(f"[VIDEO] No frames found in {images_folder}, skipping video generation.")
        return
    video_path = os.path.join(orbit_folder, video_name)
    # glob pattern not %05d: eclipse filtering can leave gaps in frame numbering
    input_pattern = os.path.join(images_folder, f"{glob_prefix}*.png")
    cmd = [
        "ffmpeg", "-y",
        "-framerate", str(fps),
        "-pattern_type", "glob",
        "-i", input_pattern,
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        video_path,
    ]
    print(f"[VIDEO] Generating {video_path} from {len(frames)} frames at {fps} fps ...")
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if result.returncode == 0:
            print(f"[VIDEO] Saved: {video_path}")
        else:
            print(f"[VIDEO] ffmpeg failed (rc={result.returncode}): {result.stderr[-500:]}")
    except FileNotFoundError:
        print("[VIDEO] ffmpeg not found on PATH, skipping video generation.")
    except Exception as e:
        print(f"[VIDEO] Error: {e}")


def _clamp_to_scene_megapose_dir(path_value, cfg):
    """Ensure MegaPose outputs always live under <project_root>/Scene/megapose_examples."""
    cfg = cfg or {}
    base = Path(cfg.get('project_root') or repo_root or Path.cwd())
    target_root = (base / 'Scene' / 'megapose_examples').resolve()

    if not path_value:
        return _scenario_megapose_dir(cfg, target_root)

    p = Path(path_value)
    try:
        resolved = p.resolve()
    except Exception:
        resolved = Path(path_value)

    try:
        resolved.relative_to(target_root)
    except ValueError:
        resolved = Path(_scenario_megapose_dir(cfg, target_root))

    return str(resolved)


def _normalize_megapose_depth_format(fmt):
    fmt = (fmt or 'openexr').lower()
    if fmt == 'exr':
        return 'openexr'
    return fmt


def _maybe_export_megapose_dataset(cfg, total_frames, start_frame=0):
    """Export MegaPose dataset when enabled in cfg."""
    if not cfg.get('megapose_export'):
        return

    override_base = _resolve_project_relative_path(
        cfg.get('megapose_output_dir'),
        cfg,
        prefer_scene_subdir=True,
    )
    if override_base:
        base_path = Path(override_base)
        rso_name = (cfg.get('RSO_name') or CONFIG.get('RSO_name') or '').lower()
        if rso_name and base_path.name.lower().startswith(rso_name):
            base_path = base_path.parent or base_path
        dataset_root = _scenario_megapose_dir(cfg, base_path)
    else:
        dataset_root = _default_megapose_output_dir(cfg)
    dataset_root = _clamp_to_scene_megapose_dir(dataset_root, cfg)
    cad_dir = _resolve_project_relative_path(cfg.get('cad_dir'), cfg)
    glb_override = _resolve_project_relative_path(cfg.get('megapose_glb'), cfg)
    textures_override = _resolve_project_relative_path(cfg.get('megapose_textures_dir'), cfg)

    if cad_dir is None and glb_override is None and repo_root:
        cad_dir = str((Path(repo_root) / 'CAD').resolve())

    if not dataset_root:
        print("[MegaPose] WARNING: No megapose_output_dir configured; skipping export.")
        return
    if not cfg.get('chaser_name') or not cfg.get('RSO_name'):
        print("[MegaPose] WARNING: Missing RSO or chaser name; cannot export MegaPose dataset.")
        return
    if cad_dir is None and glb_override is None:
        print("[MegaPose] WARNING: Provide cad_dir or megapose_glb to export MegaPose datasets.")
        return

    include_depth = bool(cfg.get('megapose_include_depth', False))
    depth_format = _normalize_megapose_depth_format(cfg.get('megapose_depth_format'))
    bbox_mode = (cfg.get('megapose_bbox_mode') or 'project').lower()
    if bbox_mode != 'project':
        print(f"[MegaPose] WARNING: bbox_mode '{bbox_mode}' not implemented; falling back to 'project'.")
        bbox_mode = 'project'

    label = cfg.get('megapose_label') or cfg.get('RSO_name')
    try:
        preview_frames = int(cfg.get('megapose_preview_frames', 0) or 0)
    except Exception:
        preview_frames = 0
    if preview_frames < 0:
        preview_frames = 0

    try:
        from megapose_utils import export_megapose_dataset_from_blender
    except ImportError as exc:
        print(f"[MegaPose] WARNING: Could not import megapose_utils ({exc}); skipping export.")
        return

    try:
        export_megapose_dataset_from_blender(
            dataset_root=dataset_root,
            rso_name=cfg.get('RSO_name'),
            camera_name=cfg.get('chaser_name'),
            cad_dir=cad_dir,
            start_frame=start_frame,
            total_frames=total_frames,
            include_depth=include_depth,
            depth_format=depth_format,
            label=label,
            bbox_mode=bbox_mode,
            glb_override=glb_override,
            textures_override=textures_override,
            preview_count=preview_frames,
        )
    except Exception as exc:
        print(f"[MegaPose] ERROR: Export failed: {exc}")


# ==========================
# Execution helpers
# ==========================

def run_single_orbit(cfg: dict):
    """Run the single-orbit animation flow from cfg."""
    orbit_radius_km = cfg.get('orbit_radius_km', CONFIG.get('orbit_radius_km'))
    seconds_total = get_orbit_duration(
        orbit_radius_km,
        cfg.get('orbit_multiplier', 1),
        cfg.get('inspection_orbit', 'COPLANAR'),
        vbar_long_span=cfg.get('vbar_long_span', True)
    )

    framerate = float(cfg.get('framerate', CONFIG.get('framerate', 1)))
    frames_override = cfg.get('frames')
    if frames_override is not None:
        try:
            frames_override = int(frames_override)
        except (ValueError, TypeError):
            frames_override = None
    if isinstance(frames_override, int) and frames_override > 0:
        total_frames = frames_override
    else:
        total_frames = max(1, int(round(seconds_total * framerate)))

    # lighting
    clear_sunlight()
    setup_sun_light()
    sun_dirs = animate_sun_light(
        start_time=cfg.get('start_time'),
        seconds_total=seconds_total,
        total_frames=total_frames
    )

    # celestial bodies
    animate_moon(
        start_time=cfg.get('start_time'),
        seconds_total=seconds_total,
        total_frames=total_frames
    )
    animate_earth(
        orbit_radius_km=orbit_radius_km,
        orbit_inclination=cfg.get('orbit_inclination', 0.0),
        seconds_total=seconds_total,
        total_frames=total_frames,
        add_rotation=True,
        start_time=cfg.get('start_time')
    )

    # Setup output paths if we're saving anything. Respect cfg and don't let CLI defaults override file config
    save_frames = bool(cfg.get('save_frames', False))
    # Enforce labeling requires frame renders
    lbl_cfg = cfg.get('labeling', {})
    lbl_dte = lbl_cfg.get('dte', lbl_cfg) if isinstance(lbl_cfg, dict) else {}
    _export_only = bool(cfg.get('export_chaser_transforms', False)) or bool(cfg.get('export_object_transforms', False))
    if isinstance(lbl_dte, dict) and bool(lbl_dte.get('enable', False)) and not save_frames and not _export_only:
        raise ValueError("[LABEL] labeling.dte.enable is true but save_frames is false. Enable save_frames to render RGB/masks.")
    export_chaser_transforms = bool(cfg.get('export_chaser_transforms', False))
    export_object_transforms = bool(cfg.get('export_object_transforms', False))
    render_chaser = bool(cfg.get('render_chaser', True))
    plot_orbit = bool(cfg.get('plot_orbit', False))

    # Resolve output_path from cfg, falling back to CONFIG['output_path'] when not provided
    # Prefer explicit CLI output path provided via env var (set by run.py) so SBATCH can
    # force writes to node-local scratch when desired.
    raw_op = os.environ.get('CLI_OUTPUT_PATH') or cfg.get('output_path')
    resolved_output_path = None
    try:
        if isinstance(raw_op, str) and raw_op:
            # Blender-style relative path
            if raw_op.startswith('//'):
                resolved_output_path = bpy.path.abspath(raw_op)
            else:
                # absolute or project-relative path
                p = Path(raw_op)
                if not p.is_absolute():
                    # If caller provided project_root, resolve relative to it
                    if cfg.get('project_root'):
                        resolved_output_path = str((Path(cfg['project_root']) / raw_op).resolve())
                    else:
                        resolved_output_path = str(p.resolve())
                else:
                    resolved_output_path = str(p.resolve())
        else:
            # No explicit output_path provided; use configured output_path
            resolved_output_path = CONFIG.get('output_path')
    except Exception:
        resolved_output_path = raw_op or CONFIG.get('output_path')

    if save_frames or plot_orbit or export_chaser_transforms or export_object_transforms:
        # Build the scenario folder under the resolved output path
        orbit_folder = build_scenario_folder(
            cfg['RSO_name'],
            orbit_radius_km,
            cfg.get('inspection_orbit', 'COPLANAR'),
            cfg.get('delta_x', 20),
            resolved_output_path,
            cfg=cfg,
        )
        # orbit_folder is returned as a filesystem path; images folder lives under it
        plot_path = os.path.join(orbit_folder, f"orbit_plot_dx{cfg.get('delta_x',20)}_z0{cfg.get('z0',0)}_frames{total_frames}.png")
        images_folder = os.path.join(orbit_folder, 'chaser_images')
        os.makedirs(images_folder, exist_ok=True)
        print(f"[DEBUG] Resolved orbit_folder={orbit_folder}")
        print(f"[DEBUG] Images folder={images_folder}")

        if save_frames or export_chaser_transforms or export_object_transforms:
            output_path = images_folder
            # Ensure we log and create the output path before rendering
            os.makedirs(output_path, exist_ok=True)
            print(f"[DEBUG] Will save frames to: {output_path}")
        else:
            output_path = None
    else:
        plot_path = None
        output_path = None

    # Write metadata into the scenario folder for dataset provenance (only if folder exists)
    if 'orbit_folder' in locals() and orbit_folder:
        _write_run_metadata(orbit_folder, cfg, total_frames, seconds_total, output_path, plot_path)
        # Copy HILMI camera LVLH metadata into the scenario folder only when HILMI is enabled
        _hilmi_cfg = cfg.get("hilmi_cameras", {}) if isinstance(cfg, dict) else {}
        _hilmi_enabled = bool(_hilmi_cfg.get("enable", False)) or bool(_hilmi_cfg.get("export", False))
        if _hilmi_enabled:
            _hilmi_payload = bpy.context.scene.get("dte_hilmi_cameras_lvlh")
            if _hilmi_payload:
                _hilmi_dst = os.path.join(orbit_folder, "hilmi_cameras_lvlh.json")
                try:
                    with open(_hilmi_dst, "w", encoding="utf-8") as _f:
                        json.dump(json.loads(_hilmi_payload), _f, indent=2)
                    print(f"[HILMI] Wrote camera metadata to {_hilmi_dst}")
                except Exception as e:
                    print(f"[HILMI] WARNING: Failed to write hilmi_cameras_lvlh.json: {e}")

    # Close all matplotlib figures to prevent memory leaks (single run)
    plt.close('all')

    # Run the main inspection orbit animation
    # Compute canonical scenario folder (under configured output path) so we can
    # detect previously-rendered frames even if current runtime writes to a
    # different node-local temp directory.
    canonical_orbit_folder = build_scenario_folder(
        cfg['RSO_name'], orbit_radius_km, cfg.get('inspection_orbit', 'COPLANAR'), cfg.get('delta_x', 20), CONFIG.get('output_path'), cfg=cfg
    )
    canonical_images_folder = os.path.join(canonical_orbit_folder, 'chaser_images')
    resume_frame = 0
    if os.path.isdir(canonical_images_folder):
        existing_frames = [
            int(f.split('_')[-1].split('.')[0])
            for f in os.listdir(canonical_images_folder)
            if f.startswith('frame_') and f.endswith('.png') and f.split('_')[-1].split('.')[0].isdigit()
        ]
        if existing_frames:
            resume_frame = max(existing_frames) + 1
    # If masks are missing but images exist, force re-entry into the frame loop
    # so the per-frame mask render block (which has its own skip logic) can run.
    _mask_dir = os.path.join(canonical_orbit_folder, 'chaser_masks')
    if resume_frame > 0 and (not os.path.isdir(_mask_dir) or len(os.listdir(_mask_dir)) == 0):
        print(f"[RESUME] Masks missing in {_mask_dir} — resetting resume_frame to 0")
        resume_frame = 0
    # Fallback: if no chaser frames (render_chaser=False), check HILMI dirs
    if resume_frame == 0 and not render_chaser:
        for _hdir in hilmi_folders(cfg, "images"):
            _hpath = os.path.join(canonical_orbit_folder, _hdir)
            if os.path.isdir(_hpath):
                _hframes = [
                    int(f.split('_')[-1].split('.')[0])
                    for f in os.listdir(_hpath)
                    if f.startswith('frame_') and f.endswith('.png') and f.split('_')[-1].split('.')[0].isdigit()
                ]
                if _hframes:
                    resume_frame = max(max(_hframes) + 1, resume_frame)
        if resume_frame > 0:
            print(f"[RESUME] No chaser frames; resuming from HILMI frame {resume_frame}")

    # Frame-chunk override: if frame_chunk_start is set, use it as resume_frame floor
    chunk_start = cfg.get('frame_chunk_start', None)
    chunk_end = cfg.get('frame_chunk_end', None)
    if chunk_start is not None:
        chunk_start = int(chunk_start)
        print(f"[CHUNK] Overriding resume_frame {resume_frame} → {chunk_start} (frame_chunk_start)")
        resume_frame = chunk_start
    if chunk_end is not None:
        print(f"[CHUNK] frame_chunk_end={chunk_end}; will stop rendering after frame {int(chunk_end)-1}")

    # Print a concise summary of the planned run
    try:
        alt_above_surface_km = orbit_radius_km - EARTH_RADIUS_KM
    except Exception:
        alt_above_surface_km = cfg.get('orbit_radius_km', CONFIG.get('orbit_radius_km')) - EARTH_RADIUS_KM
    print(f"[RUN] {cfg['RSO_name']} {alt_above_surface_km:.0f}km {cfg.get('inspection_orbit','COPLANAR')} dx{cfg.get('delta_x',20)} frames{total_frames}")

    orbit_results = animate_RSO_and_chaser(
        RSO_name=cfg['RSO_name'],
        chaser_name=cfg.get('chaser_name'),
        orbit_radius_km=orbit_radius_km,
        inspection_orbit=cfg.get('inspection_orbit', 'COPLANAR'),
        delta_x=cfg.get('delta_x', 20),
        z0=cfg.get('z0', 0),
        seconds_total=seconds_total,
        total_frames=total_frames,
        orbit_inclination=cfg.get('orbit_inclination', 0.0),
        sun_directions=sun_dirs,
        output_path=output_path,  # Only save frames if requested
        plot_orbit=cfg.get('plot_orbit', False),
        plot_path=plot_path,
        export_chaser_transforms=export_chaser_transforms,
        export_object_transforms=export_object_transforms,
        save_frames=save_frames,
        render_chaser=render_chaser,
        transforms_style=cfg.get('transforms_style', 'nerf'),
        config=cfg,
        resume_frame=resume_frame,
        frame_chunk_end=int(chunk_end) if chunk_end is not None else None,
    )
    if 'orbit_folder' in locals() and orbit_folder:
        seq_segments = orbit_results.get("sequence_segments") if isinstance(orbit_results, dict) else None
        if seq_segments:
            _write_run_metadata(orbit_folder, cfg, total_frames, seconds_total, output_path, plot_path, sequence_segments=seq_segments)
    # Close all matplotlib figures after animation
    plt.close('all')

    # Generate video from rendered frames. Dual-cam runs restructure the
    # chaser images into chaser_cam/images and add a parallel rso_cam tree
    # before this block runs, so prefer those paths and fall back to the
    # legacy flat layout for single-cam runs.
    def _first_nonempty_dir(*candidates):
        for c in candidates:
            if c and os.path.isdir(c):
                if any(f.startswith('frame_') or f.startswith('depth_')
                       for f in os.listdir(c)):
                    return c
        return None

    if save_frames and 'orbit_folder' in locals() and orbit_folder:
        _vfps = int(cfg.get('video_fps', 30))
        if render_chaser:
            _src = _first_nonempty_dir(
                os.path.join(orbit_folder, 'chaser_cam', 'images'),
                os.path.join(orbit_folder, 'chaser_images'),
            )
            if _src:
                _make_video(_src, orbit_folder, fps=_vfps)
        # rso_cam video (dual-camera setup)
        if cfg.get('dual_camera_setup', False):
            _rso_src = _first_nonempty_dir(os.path.join(orbit_folder, 'rso_cam', 'images'))
            if _rso_src:
                _make_video(_rso_src, orbit_folder, fps=_vfps,
                            video_name="rso_cam_render.mp4")
        # HILMI camera videos
        if cfg.get('hilmi_cameras', {}).get('render', False):
            for folder_name in hilmi_folders(cfg, "images"):
                hilmi_dir = os.path.join(orbit_folder, folder_name)
                if os.path.isdir(hilmi_dir):
                    _make_video(hilmi_dir, orbit_folder, fps=_vfps,
                                video_name=folder_name.replace('_images', '.mp4'))
        # Depth videos (PNG16 depth maps)
        if cfg.get('render_depth', False):
            if render_chaser:
                _depth_src = _first_nonempty_dir(
                    os.path.join(orbit_folder, 'chaser_cam', 'depth'),
                    os.path.join(orbit_folder, 'chaser_depth'),
                )
                if _depth_src:
                    _make_video(_depth_src, orbit_folder, fps=_vfps,
                                video_name="chaser_depth.mp4", glob_prefix="depth_")
            # rso_cam depth video (dual-camera setup)
            if cfg.get('dual_camera_setup', False):
                _rso_depth = _first_nonempty_dir(os.path.join(orbit_folder, 'rso_cam', 'depth'))
                if _rso_depth:
                    _make_video(_rso_depth, orbit_folder, fps=_vfps,
                                video_name="rso_cam_depth.mp4", glob_prefix="depth_")
            if cfg.get('hilmi_cameras', {}).get('render', False):
                for folder_name in hilmi_folders(cfg, "depth"):
                    depth_dir = os.path.join(orbit_folder, folder_name)
                    if os.path.isdir(depth_dir):
                        _make_video(depth_dir, orbit_folder, fps=_vfps,
                                    video_name=folder_name.replace('_depth', '_depth.mp4'),
                                    glob_prefix="depth_")

    _maybe_export_megapose_dataset(cfg, total_frames=total_frames)

    # === FAST DIMENSION-BASED ELLIPSOID BINNING & COVERAGE ANALYSIS ===
    if cfg.get("plot_ellipsoid_coverage", False):
        try:
            # satellite axes (a, b, c) in meters
            dims_m = get_satellite_dimensions(cfg["RSO_name"])
            if dims_m is None or len(dims_m) < 3:
                print(f"[Ellipsoid Coverage] ERROR: Could not get dimensions for '{cfg['RSO_name']}'. Skipping coverage analysis.")
                return
            # meters -> BU
            a, b, c = [d / SCENE_UNIT_IN_METERS for d in dims_m[:3]]
            print(f"[Ellipsoid Coverage] Satellite axes (meters): a={dims_m[0]}, b={dims_m[1]}, c={dims_m[2]}")
            print(f"[Ellipsoid Coverage] Satellite axes (Blender Units): a={a}, b={b}, c={c}")
            print(f"[Ellipsoid Coverage] 1 Blender Unit (BU) = {SCENE_UNIT_IN_METERS} meters")
            expected_offset_BU = cfg["delta_x"] / SCENE_UNIT_IN_METERS
            print(f"[Ellipsoid Coverage] Expected chaser offset for delta_x={cfg['delta_x']}m: {expected_offset_BU} BU")
            center = np.zeros(3)
            rotation = np.eye(3)
            camera_objs = [obj for obj in bpy.data.objects if obj.type == 'CAMERA']
            # collect per-frame camera positions over the whole orbit
            chaser_name = cfg["chaser_name"]
            chaser_cam = bpy.data.objects.get(chaser_name)
            if chaser_cam is None:
                print(f"[Ellipsoid Coverage] ERROR: Camera '{chaser_name}' not found.")
                return
            frame_camera_positions = []
            for frame in range(total_frames):
                bpy.context.scene.frame_set(frame)
                pos = np.array(chaser_cam.matrix_world.translation)
                sat_obj = bpy.data.objects.get(cfg["RSO_name"])
                if sat_obj is not None:
                    sat_pos = np.array(sat_obj.matrix_world.translation)
                else:
                    sat_pos = np.zeros(3)
                rel_pos = pos - sat_pos
                print(f"[Ellipsoid Coverage][Frame {frame}] Cam world pos: {pos}, Sat world pos: {sat_pos}, Rel pos: {rel_pos}")
                frame_camera_positions.append(rel_pos)
            rel_positions = np.array(frame_camera_positions)
            print(f"[Ellipsoid Coverage] Camera rel pos stats: min={rel_positions.min(axis=0)}, max={rel_positions.max(axis=0)}, mean={rel_positions.mean(axis=0)}")
            # wrap positions as dummy camera objects with a .location attribute
            class DummyCam:
                def __init__(self, loc):
                    self.location = loc
            camera_objs = [DummyCam(pos) for pos in frame_camera_positions]
            coverage_matrix, bin_centers, stats = analyze_ellipsoid_viewpoint_coverage_from_axes(
                axes=(a, b, c),
                camera_objs=camera_objs,
                center=center,
                rotation=rotation,
                n_theta=16,
                n_phi=8,
                plot=False,
                orbit_type=cfg["inspection_orbit"]
            )
            # save into the scenario folder (respect resolved output path)
            orbit_folder = build_scenario_folder(
                cfg['RSO_name'],
                orbit_radius_km,
                cfg['inspection_orbit'],
                cfg['delta_x'],
                os.environ.get('CLI_OUTPUT_PATH') or cfg.get('output_path') or CONFIG.get('output_path'),
                cfg=cfg,
            )
            os.makedirs(orbit_folder, exist_ok=True)
            print(f"[Ellipsoid Coverage] Saving coverage results to: {orbit_folder}")
            save_ellipsoid_coverage_results(
                coverage_matrix,
                stats,
                dataset_dir=orbit_folder,
                plot_filename=f"ellipsoid_coverage_{cfg['inspection_orbit']}_{cfg['RSO_name']}_dx{cfg['delta_x']}_frames{total_frames}.png",
                matrix_filename=f"coverage_matrix_{cfg['inspection_orbit']}_{cfg['RSO_name']}_dx{cfg['delta_x']}_frames{total_frames}.npy",
                stats_filename=f"coverage_stats_{cfg['inspection_orbit']}_{cfg['RSO_name']}_dx{cfg['delta_x']}_frames{total_frames}.json"
            )
        except Exception as e:
            print(f"[Ellipsoid Coverage] Error during fast dimension-based coverage analysis or plot: {e}")


def run_multi_orbits(cfg: dict):
    """Run the multi-orbit grid-search flow from cfg."""
    if cfg.get('megapose_export'):
        print("[MegaPose] WARNING: MegaPose export is only executed for mode='single'. Skipping export for multi-orbit sweeps.")
    orbit_types = cfg.get('orbit_types', ['VBAR', 'COPLANAR', 'NMC', 'CORKSCREW'])
    distances = cfg.get('distances', [20, 35, 50])
    def _build_multi_orbit_entries(raw):
        """Normalize multi-orbit specs into a list of (name, radius_km) tuples.

        Supported input formats:
        - [718, 35786] -> altitudes in km above Earth's surface
        - [["LEO", 718], ["GEO", 35786]] -> named, value is altitude above surface
        - [{"name": "LEO", "alt_km": 718}, {"radius_km": 7090}] -> dicts; explicit
          radius_km is used verbatim, else alt_km / first numeric is treated as altitude.

        Bare numeric and pair-style entries are altitudes (EARTH_RADIUS_KM added).
        To pass a full radius, use {"radius_km": <value>}.
        """
        defaults = [
            ("LEO", EARTH_RADIUS_KM + 718),
            ("GEO", EARTH_RADIUS_KM + 35786),
        ]

        if not raw:
            return defaults

        parsed = []
        for item in raw:
            try:
                # dict-style entries: prefer explicit radius_km, else alt_km or first numeric
                if isinstance(item, dict):
                    name = item.get('name')
                    if 'radius_km' in item:
                        radius_km = float(item['radius_km'])
                    elif 'alt_km' in item:
                        radius_km = EARTH_RADIUS_KM + float(item['alt_km'])
                    else:
                        numeric = None
                        for v in item.values():
                            if isinstance(v, (int, float)):
                                numeric = v
                                break
                        if numeric is None:
                            continue
                        radius_km = EARTH_RADIUS_KM + float(numeric)
                    if not name:
                        name = get_orbit_type_str(radius_km)
                    parsed.append((str(name), float(radius_km)))

                # pair-style entries: [name, altitude_above_surface_km]
                elif isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[0], str) and isinstance(item[1], (int, float)):
                    name = item[0]
                    val = float(item[1])
                    # Interpret pair-style numeric value as altitude above Earth's surface
                    radius_km = EARTH_RADIUS_KM + val
                    parsed.append((str(name), float(radius_km)))

                # numeric entries - treat as altitude above Earth's surface
                elif isinstance(item, (int, float)):
                    val = float(item)
                    radius_km = EARTH_RADIUS_KM + val
                    name = get_orbit_type_str(radius_km)
                    parsed.append((name, float(radius_km)))
            except Exception:
                # skip malformed entries but keep processing the rest
                continue

        return parsed if parsed else defaults

    # multi_orbit_radius_km: list of altitudes (km above surface) or dict/pair styles
    if 'multi_orbit_radius_km' in cfg:
        orbit_entries = _build_multi_orbit_entries(cfg['multi_orbit_radius_km'])
    else:
        orbit_entries = [
            ('LEO', EARTH_RADIUS_KM + 718),
            ('GEO', EARTH_RADIUS_KM + 35786),
        ]

    animation_results = []
    total_combinations = len(orbit_types) * len(distances) * len(orbit_entries)
    current_combination = 0

    # Resolve base output path for multi-run: prefer SBATCH-provided CLI_OUTPUT_PATH then cfg then CONFIG['output_path']
    raw_op = os.environ.get('CLI_OUTPUT_PATH') or cfg.get('output_path')
    resolved_base_output = None
    try:
        if isinstance(raw_op, str) and raw_op:
            if raw_op.startswith('//'):
                resolved_base_output = bpy.path.abspath(raw_op)
            else:
                p = Path(raw_op)
                if not p.is_absolute():
                    if cfg.get('project_root'):
                        resolved_base_output = str((Path(cfg['project_root']) / raw_op).resolve())
                    else:
                        resolved_base_output = str(p.resolve())
                else:
                    resolved_base_output = str(p.resolve())
        else:
            resolved_base_output = CONFIG.get('output_path')
    except Exception:
        resolved_base_output = raw_op or CONFIG.get('output_path')

    for orbit_alt_name, orbit_radius_km in orbit_entries:
        for orbit_type in orbit_types:
            for delta_x in distances:
                current_combination += 1
                # always run the combination; the runner decides save/skip from existing outputs

                # clear cache between combinations to avoid data-block accumulation
                if current_combination > 1:
                    clear_blender_cache()

                framerate = float(cfg.get('framerate', CONFIG.get('framerate', 1)))

                # compute duration/total_frames early so resume/skip can compare frame sets
                seconds_total = get_orbit_duration(
                    orbit_radius_km,
                    cfg.get('orbit_multiplier', 1),
                    orbit_type,
                    vbar_long_span=cfg.get('vbar_long_span', True)
                )

                total_frames = max(1, int(round(seconds_total * framerate)))

                # precompute orbit_folder so downstream logic can reuse it
                orbit_folder = build_scenario_folder(
                    cfg['RSO_name'],
                    orbit_radius_km,
                    orbit_type,
                    delta_x,
                    resolved_base_output,
                    cfg=cfg,
                )

                # Check if this dataset is already completed
                if cfg.get('save_frames') or cfg.get('export_chaser_transforms', False) or cfg.get('export_object_transforms', False):
                    images_folder = os.path.join(orbit_folder, 'chaser_images')

                    if os.path.isdir(images_folder):
                        existing_frames = [
                            int(f.split('_')[-1].split('.')[0])
                            for f in os.listdir(images_folder)
                            if f.startswith('frame_') and f.endswith('.png') and f.split('_')[-1].split('.')[0].isdigit()
                        ]
                        expected_frames = set(range(total_frames))
                        existing_frames_set = set(existing_frames)

                        if expected_frames.issubset(existing_frames_set):
                            print(f"SKIPPING {orbit_alt_name} {orbit_type} at {delta_x}m - All {total_frames} frames already rendered")
                            animation_results.append({
                                'orbit_altitude': orbit_alt_name,
                                'orbit_radius_km': orbit_radius_km,
                                'orbit_type': orbit_type,
                                'distance': delta_x,
                                'mean_score': None,
                                'min_score': None,
                                'max_score': None,
                                'mean_parallax': None,
                                'max_parallax': None,
                                'sum_parallax': None
                            })
                            continue
                        else:
                            missing_count = len(expected_frames - existing_frames_set)
                            print(f"RESUMING {orbit_alt_name} {orbit_type} at {delta_x}m - {missing_count} frames still needed")
                    else:
                        print(f"STARTING {orbit_alt_name} {orbit_type} at {delta_x}m - No existing frames found")
                else:
                    print(f"ANIMATING {orbit_alt_name} {orbit_type} at {delta_x}m - No frame saving enabled")

                # lighting and celestial bodies
                clear_sunlight()
                setup_sun_light()
                sun_dirs = animate_sun_light(
                    start_time=cfg.get('start_time'),
                    seconds_total=seconds_total,
                    total_frames=total_frames
                )
                animate_moon(
                    start_time=cfg.get('start_time'),
                    seconds_total=seconds_total,
                    total_frames=total_frames
                )
                animate_earth(
                    orbit_radius_km=orbit_radius_km,
                    orbit_inclination=cfg.get('orbit_inclination', 0.0),
                    seconds_total=seconds_total,
                    total_frames=total_frames,
                    add_rotation=True,
                    start_time=cfg.get('start_time')
                )

                # Setup output paths
                if cfg.get('save_frames') or cfg.get('plot_orbit', False) or cfg.get('export_chaser_transforms', False) or cfg.get('export_object_transforms', False):
                    # Ensure plot template formatting has access to runtime values (total_frames etc.)
                    plot_template = cfg.get('plot_templates', {}).get('orbit_plot', f"orbit_plot_dx{delta_x}_frames{{total_frames}}.png")
                    # Build a shallow format mapping containing cfg keys and runtime values
                    fmt_map = dict(cfg or {})
                    fmt_map['delta_x'] = delta_x
                    fmt_map['total_frames'] = total_frames
                    plot_path = os.path.join(orbit_folder, plot_template.format(**fmt_map))
                    images_folder = os.path.join(orbit_folder, 'chaser_images')
                    os.makedirs(images_folder, exist_ok=True)
                    output_path = images_folder if (cfg.get('save_frames') or cfg.get('export_chaser_transforms', False) or cfg.get('export_object_transforms', False)) else None
                else:
                    plot_path = None
                    output_path = None

                # Determine canonical images folder (under CONFIG output path) for resume detection
                canonical_orbit_folder = build_scenario_folder(
                    cfg['RSO_name'], orbit_radius_km, orbit_type, delta_x, CONFIG.get('output_path'), cfg=cfg
                )
                canonical_images_folder = os.path.join(canonical_orbit_folder, 'chaser_images')
                resume_frame = 0
                _render_chaser_mo = bool(cfg.get('render_chaser', True))
                if os.path.isdir(canonical_images_folder):
                    existing_frames = [
                        int(f.split('_')[-1].split('.')[0])
                        for f in os.listdir(canonical_images_folder)
                        if f.startswith('frame_') and f.endswith('.png') and f.split('_')[-1].split('.')[0].isdigit()
                    ]
                    if existing_frames:
                        resume_frame = max(existing_frames) + 1
                # Fallback: if no chaser frames (render_chaser=False), check HILMI dirs
                if resume_frame == 0 and not _render_chaser_mo:
                    for _hdir in hilmi_folders(cfg, "images"):
                        _hpath = os.path.join(canonical_orbit_folder, _hdir)
                        if os.path.isdir(_hpath):
                            _hframes = [
                                int(f.split('_')[-1].split('.')[0])
                                for f in os.listdir(_hpath)
                                if f.startswith('frame_') and f.endswith('.png') and f.split('_')[-1].split('.')[0].isdigit()
                            ]
                            if _hframes:
                                resume_frame = max(max(_hframes) + 1, resume_frame)
                    if resume_frame > 0:
                        print(f"[RESUME] No chaser frames; resuming from HILMI frame {resume_frame}")

                # Print a concise summary for this combination before running
                try:
                    alt_above_surface_km = orbit_radius_km - EARTH_RADIUS_KM
                except Exception:
                    alt_above_surface_km = orbit_radius_km - EARTH_RADIUS_KM
                print(f"[RUN] {cfg['RSO_name']} {alt_above_surface_km:.0f}km {orbit_type} dx{delta_x} frames{total_frames}")

                # run the orbit animation and collect quality metrics
                try:
                    orbit_results = animate_RSO_and_chaser(
                        RSO_name=cfg['RSO_name'],
                        chaser_name=cfg.get('chaser_name'),
                        orbit_radius_km=orbit_radius_km,
                        inspection_orbit=orbit_type,
                        delta_x=delta_x,
                        z0=cfg.get('z0', 0),
                        seconds_total=seconds_total,
                        total_frames=total_frames,
                        orbit_inclination=cfg.get('orbit_inclination', 0.0),
                                        sun_directions=sun_dirs,
                        output_path=output_path,
                        plot_orbit=cfg.get('plot_orbit', False),
                        plot_path=plot_path,
                        export_chaser_transforms=bool(cfg.get('export_chaser_transforms', False)),
                        export_object_transforms=cfg.get('export_object_transforms', False),
                        save_frames=bool(cfg.get('save_frames', False)),
                        render_chaser=bool(cfg.get('render_chaser', True)),
                        config=cfg,
                        resume_frame=resume_frame,
                    )
                except Exception:
                    import traceback
                    print(f"[ERROR] animate_RSO_and_chaser failed for {orbit_alt_name} {orbit_type} dx={delta_x}:")
                    print(traceback.format_exc())
                    orbit_results = None


                if orbit_results:
                    animation_results.append({
                        'orbit_altitude': orbit_alt_name,
                        'orbit_radius_km': orbit_radius_km,
                        'orbit_type': orbit_type,
                        'distance': delta_x,
                        'mean_score': orbit_results.get('mean_score'),
                        'min_score': orbit_results.get('min_score'),
                        'max_score': orbit_results.get('max_score'),
                        'mean_parallax': orbit_results.get('mean_parallax'),
                        'max_parallax': orbit_results.get('max_parallax'),
                        'sum_parallax': orbit_results.get('sum_parallax')
                    })

                    # === Viewpoint summary export (dataset-level JSON and CSV) ===
                    try:
                        Path(orbit_folder).mkdir(parents=True, exist_ok=True)

                        cm = dict(orbit_results.get("component_means", {}))
                        summary = {
                            "RSO_name": cfg["RSO_name"],
                            "orbit_type": orbit_type,
                            "orbit_radius_km": float(orbit_radius_km),
                            "distance_m": int(delta_x),
                            "total_frames": int(total_frames),
                            "mean_score": float(orbit_results.get("mean_score") or 0.0),
                            "min_score": float(orbit_results.get("min_score") or 0.0),
                            "max_score": float(orbit_results.get("max_score") or 0.0),
                            "mean_parallax_deg": float(orbit_results.get("mean_parallax") or 0.0),
                            "parallax_sum_deg": float(orbit_results.get("sum_parallax") or 0.0),
                            # components
                            "visibility_mean":   float(cm.get("visibility_mean", 0.0)),
                            "parallax_raw_mean": float(cm.get("parallax_raw_mean", 0.0)),
                            "shadow_mean":       float(cm.get("shadow_mean", 0.0)),
                            "sun_term_mean":     float(cm.get("sun_term_mean", 0.0)),
                        }

                        # JSON: overwrite per dataset
                        with open(os.path.join(orbit_folder, "viewpoint_summary.json"), "w", encoding="utf-8") as f:
                            json.dump(summary, f, indent=2)

                        # CSV: append one row per dataset
                        csv_path = os.path.join(orbit_folder, "viewpoint_summary.csv")
                        write_header = not os.path.exists(csv_path)
                        with open(csv_path, "a", newline="", encoding="utf-8") as f:
                            writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
                            if write_header:
                                writer.writeheader()
                            writer.writerow(summary)

                        print(f"[MULTI] wrote dataset summaries to {orbit_folder}")
                    except Exception as e:
                        print(f"[SUMMARY] Error writing dataset-level viewpoint summaries for {orbit_alt_name} {orbit_type} dx={delta_x}: {e}")

                    # === Ellipsoid coverage analysis & plotting (match single-orbit behavior) ===
                    if cfg.get('plot_ellipsoid_coverage', False):
                        try:
                            dims_m = get_satellite_dimensions(cfg['RSO_name'])
                            if dims_m is None or len(dims_m) < 3:
                                print(f"[Ellipsoid Coverage] ERROR: Could not get dimensions for '{cfg['RSO_name']}'. Skipping coverage analysis.")
                            else:
                                a, b, c = [d / SCENE_UNIT_IN_METERS for d in dims_m[:3]]
                                center = np.zeros(3)
                                rotation = np.eye(3)

                                # Collect camera-relative positions for each frame
                                chaser_name = cfg.get('chaser_name')
                                chaser_cam = bpy.data.objects.get(chaser_name)
                                if chaser_cam is None:
                                    print(f"[Ellipsoid Coverage] ERROR: Camera '{chaser_name}' not found. Skipping coverage analysis.")
                                else:
                                    frame_camera_positions = []
                                    for frame in range(total_frames):
                                        try:
                                            bpy.context.scene.frame_set(frame)
                                        except Exception:
                                            pass
                                        pos = np.array(chaser_cam.matrix_world.translation)
                                        sat_obj = bpy.data.objects.get(cfg['RSO_name'])
                                        sat_pos = np.array(sat_obj.matrix_world.translation) if sat_obj is not None else np.zeros(3)
                                        rel_pos = pos - sat_pos
                                        frame_camera_positions.append(rel_pos)

                                    # Wrap positions as dummy camera objects with .location attribute
                                    class DummyCam:
                                        def __init__(self, loc):
                                            self.location = loc
                                    camera_objs = [DummyCam(pos) for pos in frame_camera_positions]

                                    coverage_matrix, bin_centers, stats = analyze_ellipsoid_viewpoint_coverage_from_axes(
                                        axes=(a, b, c),
                                        camera_objs=camera_objs,
                                        center=center,
                                        rotation=rotation,
                                        n_theta=16,
                                        n_phi=8,
                                        plot=False,
                                        orbit_type=orbit_type
                                    )

                                    # Save coverage results to the scenario folder (respect resolved_base_output)
                                    orbit_folder = build_scenario_folder(
                                        cfg['RSO_name'],
                                        orbit_radius_km,
                                        orbit_type,
                                        delta_x,
                                        resolved_base_output,
                                        cfg=cfg,
                                    )
                                    os.makedirs(orbit_folder, exist_ok=True)

                                    save_ellipsoid_coverage_results(
                                        coverage_matrix,
                                        stats,
                                        dataset_dir=orbit_folder,
                                        plot_filename=f"ellipsoid_coverage_{orbit_type}_{cfg['RSO_name']}_dx{delta_x}_frames{total_frames}.png",
                                        matrix_filename=f"coverage_matrix_{orbit_type}_{cfg['RSO_name']}_dx{delta_x}_frames{total_frames}.npy",
                                        stats_filename=f"coverage_stats_{orbit_type}_{cfg['RSO_name']}_dx{delta_x}_frames{total_frames}.json"
                                    )
                        except Exception as e:
                            print(f"[Ellipsoid Coverage] Error during coverage analysis or plot for {orbit_alt_name} {orbit_type} dx={delta_x}: {e}")

                # Generate video from rendered frames. Dual-cam runs put
                # the chaser frames under chaser_cam/images and add a
                # parallel rso_cam tree, so prefer those and fall back to
                # the legacy flat layout for single-cam runs.
                def _first_nonempty_dir(*candidates):
                    for c in candidates:
                        if c and os.path.isdir(c):
                            if any(f.startswith('frame_') or f.startswith('depth_')
                                   for f in os.listdir(c)):
                                return c
                    return None

                if bool(cfg.get('save_frames', False)) and orbit_results and orbit_folder:
                    _render_chaser = bool(cfg.get('render_chaser', True))
                    _vfps = int(cfg.get('video_fps', 30))
                    if _render_chaser:
                        _src = _first_nonempty_dir(
                            os.path.join(orbit_folder, 'chaser_cam', 'images'),
                            os.path.join(orbit_folder, 'chaser_images'),
                        )
                        if _src:
                            _make_video(_src, orbit_folder, fps=_vfps)
                    # rso_cam video (dual-camera setup)
                    if cfg.get('dual_camera_setup', False):
                        _rso_src = _first_nonempty_dir(os.path.join(orbit_folder, 'rso_cam', 'images'))
                        if _rso_src:
                            _make_video(_rso_src, orbit_folder, fps=_vfps,
                                        video_name="rso_cam_render.mp4")
                    # HILMI camera videos
                    if cfg.get('hilmi_cameras', {}).get('render', False):
                        for folder_name in hilmi_folders(cfg, "images"):
                            hilmi_dir = os.path.join(orbit_folder, folder_name)
                            if os.path.isdir(hilmi_dir):
                                _make_video(hilmi_dir, orbit_folder, fps=_vfps,
                                            video_name=folder_name.replace('_images', '.mp4'))
                    # Depth videos
                    if cfg.get('render_depth', False):
                        if _render_chaser:
                            _depth_src = _first_nonempty_dir(
                                os.path.join(orbit_folder, 'chaser_cam', 'depth'),
                                os.path.join(orbit_folder, 'chaser_depth'),
                            )
                            if _depth_src:
                                _make_video(_depth_src, orbit_folder, fps=_vfps,
                                            video_name="chaser_depth.mp4", glob_prefix="depth_")
                        # rso_cam depth video (dual-camera setup)
                        if cfg.get('dual_camera_setup', False):
                            _rso_depth = _first_nonempty_dir(os.path.join(orbit_folder, 'rso_cam', 'depth'))
                            if _rso_depth:
                                _make_video(_rso_depth, orbit_folder, fps=_vfps,
                                            video_name="rso_cam_depth.mp4", glob_prefix="depth_")
                        if cfg.get('hilmi_cameras', {}).get('render', False):
                            for folder_name in hilmi_folders(cfg, "depth"):
                                depth_dir = os.path.join(orbit_folder, folder_name)
                                if os.path.isdir(depth_dir):
                                    _make_video(depth_dir, orbit_folder, fps=_vfps,
                                                video_name=folder_name.replace('_depth', '_depth.mp4'),
                                                glob_prefix="depth_")

                # Close matplotlib figures and print diagnostics
                plt.close('all')
                print_blender_data_block_counts(f"{orbit_alt_name} {orbit_type} {delta_x}m comb {current_combination}/{total_combinations}")

    print(f"[DEBUG] Grid search complete! Processed {current_combination} combinations.")
    print(f"[DEBUG] animation_results has {len(animation_results)} entries")

    # Print summary of all animations
    if animation_results:
        valid_results = [r for r in animation_results if r['mean_score'] is not None]
        skipped_results = [r for r in animation_results if r['mean_score'] is None]

        if valid_results:
            valid_results.sort(key=lambda x: x['mean_score'], reverse=True)
            print("\n==== MULTI-ORBIT ANIMATION SUMMARY (sorted by mean score) ====")
            print(f"{'Altitude':<8} {'Orbit Type':<12} {'Dist(m)':<8} {'Mean':<8} {'Min':<8} {'Max':<8} {'Parallax':<10}")
            for r in valid_results:
                print(f"{r['orbit_altitude']:<8} {r['orbit_type']:<12} {r['distance']:<8} {r['mean_score']:<8.3f} {r['min_score']:<8.3f} {r['max_score']:<8.3f} {r['mean_parallax']:<10.3f}")

        if skipped_results:
            print("\n==== SKIPPED ANIMATIONS (already completed) ====")
            print(f"{'Altitude':<8} {'Orbit Type':<12} {'Dist(m)':<8} {'Status':<15}")
            for r in skipped_results:
                print(f"{r['orbit_altitude']:<8} {r['orbit_type']:<12} {r['distance']:<8} {'SKIPPED':<15}")

    print(f"[DEBUG] About to print final summary. Total combinations: {total_combinations}")
    print(f"\n[MULTI-ORBIT] Animation complete! Processed {len(orbit_entries)} altitudes × {len(orbit_types)} orbit types × {len(distances)} distances = {total_combinations} total combinations.")
    sys.stdout.flush()

    # Optionally print gridsearch debug summary when present
    try:
        if GRIDSEARCH_DEBUG:
            print(f"\n[FINAL SUMMARY] GRIDSEARCH_DEBUG has {len(GRIDSEARCH_DEBUG)} entries")
            print_gridsearch_debug_summary()
    except Exception:
        pass

# ===========================
# EXECUTION
# ===========================

def main(cfg: dict = None):
    """Entry point; dispatches to single or multi-orbit based on cfg['mode']."""
    clear_blender_cache()
    reset_gridsearch_debug()

    # CONFIG is the shared run config; loading updates it in place for every module
    cfg = load_run_config(cfg=cfg, cli_cfg=parse_cli_overrides('Animation'))

    try:
        print(f"[animation.main] Received config: save_frames={cfg.get('save_frames')}, render_chaser={cfg.get('render_chaser')}, export_chaser_transforms={cfg.get('export_chaser_transforms')}, export_object_transforms={cfg.get('export_object_transforms')}, plot_orbit={cfg.get('plot_orbit')}, output_path={cfg.get('output_path')}, project_root={cfg.get('project_root')}")
    except Exception:
        print("[animation.main] Received config: (could not stringify)")

    mode = cfg.get('mode', 'single').lower()
    if mode == 'single':
        run_single_orbit(cfg)
    else:
        run_multi_orbits(cfg)

    print(f"[DEBUG] Completed {mode} orbit processing.")


if __name__ == "__main__":
    main()
