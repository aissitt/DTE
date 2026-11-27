"""Core animation: main RSO/chaser inspection loop plus sun and celestial-body
keyframing for DTE."""

import os
import sys
import math
import numpy as np
import bpy
import mathutils
import json
from pathlib import Path
import glob
from mathutils import Vector
from skyfield.api import load

def write_camera_intrinsics(output_dir: str, cam_name: str):
    """Write camera intrinsics to {output_dir}/camera_intrinsics.json.

    Keys: fl_x, fl_y, cx, cy, w, h, K (3x3).
    """
    os.makedirs(output_dir, exist_ok=True)
    scene = bpy.context.scene
    cam = bpy.data.objects.get(cam_name) or scene.camera
    i = blender_camera_intrinsics(cam, scene)
    path = os.path.join(output_dir, "camera_intrinsics.json")
    with open(path, "w") as f:
        json.dump({
            "fl_x": i["fl_x"], "fl_y": i["fl_y"],
            "cx": i["cx"], "cy": i["cy"],
            "w": i["w"], "h": i["h"],
            "K": i["K"].tolist()
        }, f, indent=2)
    print(f"[Export] Wrote intrinsics to {path}")

# script dir on path for local imports
script_dir = os.path.dirname(bpy.data.filepath)
if script_dir not in sys.path:
    sys.path.append(script_dir)
    # reload local modules when running inside Blender
    try:
        import importlib, viewpoint_scoring as _vps
        _vps = importlib.reload(_vps)
    except Exception:
        pass

from config_loader import run_config
from utils import (
    MU, load_ephemeris, to_scene_units_km, SCENE_UNIT_IN_METERS, meters_to_BU,
    MEAN_SUN_DISTANCE_KM, BASE_SOLAR_ENERGY, timebase_seconds, frame_time_seconds, gmst_rad,
    earth_rotation_quaternion, continuous_quaternion
)

# the shared run config; the same dict animation_and_lighting.CONFIG and every other
# module read, so what run.py loaded is what the animation loop sees
CONFIG = run_config()

from orbit_utils import (
    EARTH_ROTATION_RATE_RAD_S, calculate_angular_velocity, classify_shadow, generate_orbits,
    get_rso_eci_km, lvlh_to_eci_matrix
)

from camera_utils import (look_at_quaternion, analytic_pixel_fraction_from_radius, PointingError, hilmi_rig,
                          hilmi_folders, hilmi_lvlh_offsets_bu, matrix_world_to_nerf, matrix_world_to_opencv,
                          transform_convention, CAMERA_AXES_BLENDER, CAMERA_AXES_OPENCV,
                          blender_camera_intrinsics)

# repo root on sys.path so top-level `Scene` imports work
try:
    repo_root = Path(__file__).resolve().parents[1]
except Exception:
    repo_root = None
if repo_root is not None:
    repo_root_str = str(repo_root)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)

# coverage utilities
from Scene.coverage.octree_visibility import VisibilityDB, CoverageTracker, InfoTracker
from Scene.camera_utils import calculate_camera_parameters

# satellite sizing helper for analytic pixel fraction fallback
from import_objects import get_satellite_cross_sectional_area

from viewpoint_scoring import compute_viewpoint_score, GRIDSEARCH_DEBUG

# ephemeris path from the run config, relative paths resolved against the repo root
_ephem = CONFIG.get('ephemeris_file') or os.path.join('Skyfield', 'de430t.bsp')
EPHEMERIS_FILE = str(Path(_ephem) if os.path.isabs(_ephem)
                     else (Path(CONFIG.get('project_root') or Path(__file__).resolve().parents[1]) / _ephem).resolve())


def _finite_mean(arr) -> float:
    """Mean over the finite entries of arr; 0.0 when there are none."""
    a = np.asarray(arr, dtype=np.float64)
    a = a[np.isfinite(a)]
    return float(a.mean()) if a.size else 0.0


def _finite_min(arr) -> float:
    a = np.asarray(arr, dtype=np.float64)
    a = a[np.isfinite(a)]
    return float(a.min()) if a.size else 0.0


def _finite_max(arr) -> float:
    a = np.asarray(arr, dtype=np.float64)
    a = a[np.isfinite(a)]
    return float(a.max()) if a.size else 0.0

# ======================
# SUN ANIMATION
# ======================


def update_hapke_sun_direction(frame, sun_vec_km, rso_eci_km):
    """Inject per-object sun direction and irradiance into the Earth, Moon, cloud and
    atmosphere shaders.

    Each body gets the sun direction from its own centre; the cloud and atmosphere shells
    are children of the Earth (their own location is zero), so they use the Earth's
    centre. Positions are read at `frame` (frame_set first), not whatever frame the scene
    was last left on. The shaders' sun_irradiance follows the inverse square like the Sun
    lamp: pi * (1 AU / d)^2, pi being the shaders' 1 AU value. This is the single
    per-frame sun_dir updater - don't set sun_dir elsewhere during animation.

    sun_vec_km / rso_eci_km: Sun and RSO positions from Earth center, in km.
    """
    from rendering_utils import set_object_sun_dir_vector, set_object_sun_irradiance
    bpy.context.scene.frame_set(frame)
    earth = bpy.data.objects.get("Earth")
    for obj_name in ["Earth", "Moon", "clouds", "Atmo"]:
        obj = bpy.data.objects.get(obj_name)
        if not obj:
            continue
        ref = earth if (obj_name in ("clouds", "Atmo") and earth is not None) else obj
        obj_pos_scene = np.array(ref.matrix_world.translation)  # BU
        obj_pos_rel_to_rso_km = obj_pos_scene * SCENE_UNIT_IN_METERS / 1000.0
        obj_eci_km = rso_eci_km + obj_pos_rel_to_rso_km
        obj_to_sun_vec = sun_vec_km - obj_eci_km
        dist_km = np.linalg.norm(obj_to_sun_vec)
        set_object_sun_dir_vector(obj_name, (obj_to_sun_vec / dist_km).tolist())
        set_object_sun_irradiance(obj_name, dist_km)

def animate_sun_light(start_time, seconds_total, total_frames):
    """Keyframe the Sun lamp orientation and energy from Skyfield solar ephemeris.

    start_time: UTC string "YYYY-MM-DD HH:MM:SS".
    Returns per-frame sun data: [rso_to_sun_dir, earth_to_sun_dir, sun_vec_km, rso_eci_km].
    """
    sun_light = bpy.data.objects.get("SunLight")
    if not sun_light:
        print("[Warning] SunLight object not found for animation")
        return []

    ts = load.timescale()
    earth, sun, _ = load_ephemeris()

    # Parse input time
    date_ymd = list(map(int, start_time.split(" ")[0].split("-")))
    date_hms = list(map(float, start_time.split(" ")[1].split(":")))
    t_start = ts.utc(*date_ymd, *date_hms)

    times_s = timebase_seconds(seconds_total, total_frames)
    times = [t_start + (dt / 86400.0) for dt in times_s]  # seconds -> Skyfield days
    sun_dirs = []

    for frame, t in enumerate(times):
        sun_vec_km = (sun.at(t) - earth.at(t)).position.km
        # Earth->Sun direction (for shadow calc)
        earth_to_sun_dir = sun_vec_km / np.linalg.norm(sun_vec_km)

        # RSO ECI position at this time
        omega = calculate_angular_velocity(CONFIG["orbit_radius_km"])
        rso_eci_km = get_rso_eci_km(CONFIG["orbit_radius_km"], times_s[frame], omega,
                                    CONFIG["orbit_inclination"])
        
        # sun direction relative to RSO (for lighting shaders)
        rso_to_sun_dir = (sun_vec_km - rso_eci_km) / np.linalg.norm(sun_vec_km - rso_eci_km)

        # [rso_to_sun_dir, earth_to_sun_dir, sun_vec_km, rso_eci_km]
        sun_dirs.append([
            rso_to_sun_dir.tolist(), 
            earth_to_sun_dir.tolist(),
            sun_vec_km.tolist(),
            rso_eci_km.tolist()
        ])

        update_hapke_sun_direction(frame, sun_vec_km, rso_eci_km)

        # Blender Sun lamp shines along its -Z, so -Z points from the Sun toward the RSO
        quat = mathutils.Vector((-rso_to_sun_dir).tolist()).to_track_quat('-Z', 'Y')
        sun_light.rotation_mode = 'QUATERNION'
        sun_light.rotation_quaternion = quat
        sun_light.keyframe_insert(data_path="rotation_quaternion", frame=frame)

        # inverse-square falloff from mean distance
        sun_dist_km = np.linalg.norm(sun_vec_km)
        energy = BASE_SOLAR_ENERGY * (MEAN_SUN_DISTANCE_KM / sun_dist_km) ** 2
        sun_light.data.energy = energy
        sun_light.data.keyframe_insert(data_path="energy", frame=frame)

    bpy.context.scene.frame_set(total_frames - 1)
    return sun_dirs

# ======================
# CELESTIAL BODY ANIMATION
# ======================

def animate_moon(start_time, seconds_total, total_frames):
    """Keyframe the Moon's position and tidal-locked orientation relative to the RSO.

    start_time: UTC string, e.g. "2025-02-08 12:46:03".
    """
    ts = load.timescale()
    t_start = ts.utc(*map(int, start_time.split(" ")[0].split("-")),
                     *map(float, start_time.split(" ")[1].split(":")))
    earth, sun, moon = load_ephemeris()

    times_s = timebase_seconds(seconds_total, total_frames)
    times = [t_start + (dt / 86400.0) for dt in times_s]  # seconds -> Skyfield days

    moon_obj = bpy.data.objects.get("Moon")
    if not moon_obj:
        print("[Error] Moon object not found.")
        return

    q_prev = None
    for frame, t in enumerate(times):
        moon_km = (moon.at(t) - earth.at(t)).position.km
        # RSO ECI at this time
        omega = calculate_angular_velocity(CONFIG["orbit_radius_km"])
        rso_eci_km = get_rso_eci_km(CONFIG["orbit_radius_km"], times_s[frame], omega,
                                    CONFIG["orbit_inclination"])
        moon_scene = to_scene_units_km(moon_km - rso_eci_km)
        moon_obj.location = moon_scene
        moon_obj.keyframe_insert(data_path="location", frame=frame)

        # Update moon shader with sun direction if it exists
        if moon_obj.data.materials:
            mat = moon_obj.data.materials[0]
            if mat.use_nodes:
                nodes = mat.node_tree.nodes
                vector_node = nodes.get("SunDirectionVector")
                if vector_node:
                    # sun direction relative to moon
                    sun_km = (sun.at(t) - earth.at(t)).position.km
                    moon_to_sun = (sun_km - moon_km) / np.linalg.norm(sun_km - moon_km)
                    vector_node.inputs[0].default_value = moon_to_sun[0]
                    vector_node.inputs[1].default_value = moon_to_sun[1]
                    vector_node.inputs[2].default_value = moon_to_sun[2]

        # IAU rotation model: the near side faces Earth with the real libration. (This
        # used to turn the Moon's +Z - the lunar pole in the texture mapping - toward the
        # RSO, so the camera saw a pole instead of the near side.)
        from moon_orientation import body_to_scene_quaternion
        moon_obj.rotation_mode = 'QUATERNION'
        q_prev = continuous_quaternion(body_to_scene_quaternion(t), q_prev)
        moon_obj.rotation_quaternion = q_prev
        moon_obj.keyframe_insert(data_path="rotation_quaternion", frame=frame)

    bpy.context.scene.frame_set(total_frames - 1)
    bpy.context.view_layer.update()
    print("[Moon] Animation complete.")

def animate_earth(orbit_radius_km, orbit_inclination, seconds_total, total_frames,
                  add_rotation=True, start_time=None):
    """Keyframe Earth's position (and optional spin) relative to the RSO.

    orbit_inclination in radians. add_rotation toggles Earth's diurnal spin, which
    starts at the epoch's GMST so the lit geography matches start_time; without a
    start_time the prime meridian sits on the ECI X axis at t=0 and the continents are
    at an arbitrary longitude.
    """
    earth_obj = bpy.data.objects.get("Earth")
    atmo_obj = bpy.data.objects.get("Atmo")
    clouds_obj = bpy.data.objects.get("clouds")
    if not earth_obj:
        print("[Error] Earth object not found.")
        return

    omega = np.sqrt(MU / orbit_radius_km**3)
    earth_rot_rate = EARTH_ROTATION_RATE_RAD_S
    gmst0 = gmst_rad(start_time) if start_time else 0.0
    if start_time:
        print(f"[Earth] GMST at {start_time}: {np.degrees(gmst0):.3f} deg")
    else:
        print("[Earth] WARNING: no start_time; Earth's longitude will not match the epoch")
    times = timebase_seconds(seconds_total, total_frames)
    q_prev = None
    for frame, t in enumerate(times):
        rso_eci_km = get_rso_eci_km(orbit_radius_km, t, omega, orbit_inclination)
        earth_scene = to_scene_units_km(-rso_eci_km)
        earth_obj.location = earth_scene
        earth_obj.keyframe_insert(data_path="location", frame=frame)
        
        if add_rotation:
            # the Earth's full orientation (precession, nutation, rotation); without a
            # start_time, the GMST-free spin from the ECI X axis as before
            if start_time:
                earth_obj.rotation_mode = 'QUATERNION'
                q_prev = continuous_quaternion(earth_rotation_quaternion(start_time, t), q_prev)
                earth_obj.rotation_quaternion = q_prev
                earth_obj.keyframe_insert(data_path="rotation_quaternion", frame=frame)
            else:
                earth_obj.rotation_mode = 'XYZ'
                earth_obj.rotation_euler[2] = gmst0 + earth_rot_rate * t
                earth_obj.keyframe_insert(data_path="rotation_euler", frame=frame)

        # only animate atmo/clouds if not parented to Earth
        if atmo_obj and atmo_obj.parent is None:
            atmo_obj.location = earth_scene
            atmo_obj.keyframe_insert(data_path="location", frame=frame)
            if add_rotation:
                atmo_obj.rotation_mode = earth_obj.rotation_mode
                atmo_obj.rotation_quaternion = earth_obj.rotation_quaternion
                atmo_obj.rotation_euler = earth_obj.rotation_euler
                atmo_obj.keyframe_insert(data_path="rotation_quaternion" if start_time else "rotation_euler",
                                         frame=frame)
        if clouds_obj and clouds_obj.parent is None:
            clouds_obj.location = earth_scene
            clouds_obj.keyframe_insert(data_path="location", frame=frame)
            if add_rotation:
                clouds_obj.rotation_mode = earth_obj.rotation_mode
                clouds_obj.rotation_quaternion = earth_obj.rotation_quaternion
                clouds_obj.rotation_euler = earth_obj.rotation_euler
                clouds_obj.keyframe_insert(data_path="rotation_quaternion" if start_time else "rotation_euler",
                                           frame=frame)

    bpy.context.scene.frame_set(total_frames - 1)
    print(f"[Earth] Animation complete for {total_frames} frames")

# ======================
# RSO AND CHASER ANIMATION
# ======================

def animate_RSO_and_chaser(
    RSO_name,
    chaser_name,
    orbit_radius_km,
    inspection_orbit,
    delta_x,
    z0=0,
    seconds_total=5400,
    total_frames=300,
    orbit_inclination=0.0,
    sun_directions=None,
    output_path=None,
    overhead_name=None,
    plot_orbit=False,
    plot_path=None,
    export_chaser_transforms=False,
    export_object_transforms=False,
    save_frames=False,
    render_chaser=True,
    transforms_style="nerf",  # "nerf" | "opencv" | "both"
    resume_frame=None,
    config=None,
    frame_chunk_end=None,
):
    """Drive the full inspection-orbit pass: keyframe RSO + chaser, render, score, export.

    Walks the timebase frame by frame, placing the RSO at the origin and the
    chaser along the chosen inspection orbit (VBAR | COPLANAR | NMC | CORKSCREW),
    then optionally renders RGB/depth/masks, scores each viewpoint, tracks octree
    coverage, and exports camera/object transforms and COCO/YOLO annotations.

    delta_x: standoff distance (m). orbit_inclination: radians. sun_directions:
    precomputed per-frame data from animate_sun_light. Returns a dict of
    orbit-level quality metrics (mean/min/max score, coverage, octree payload).
    """

    from plotting_utils import plot_orbit_3d_and_lvlh_2d

    DEFAULT_OVERHEAD_OFFSET_KM = np.array([0, 1, 0.25])

    # RESUME_FRAME precedence:
    #   1) explicit resume_frame arg
    #   2) highest existing frame in output_path (chaser_images/)
    #   3) HILMI image dirs when there are no chaser frames
    def _scan_frames(directory):
        """Sorted frame numbers found as frame_NNNNN.png in directory."""
        if not directory or not os.path.isdir(directory):
            return []
        return sorted([
            int(f.split('_')[-1].split('.')[0])
            for f in os.listdir(directory)
            if f.startswith('frame_') and f.endswith('.png') and f.split('_')[-1].split('.')[0].isdigit()
        ])

    # rso_cam-masks-only redo: visit every frame so we can re-render the mask for
    # any frame whose chaser_cam image already exists (the resume-from-highest
    # logic would skip them). cfg isn't bound yet here, so read `config` directly.
    _redo_only_resume = bool((config or {}).get("rso_cam_masks_only", False)) or os.environ.get("DTE_RSO_CAM_MASKS_ONLY", "0") == "1"
    if _redo_only_resume:
        RESUME_FRAME = 0
        print("[DEBUG] rso_cam_masks_only=True; forcing RESUME_FRAME=0 to revisit all frames")
    elif resume_frame is not None:
        RESUME_FRAME = int(resume_frame)
        print(f"[DEBUG] Using caller-provided RESUME_FRAME: {RESUME_FRAME}")
    elif output_path is not None:
        existing_frames = _scan_frames(output_path)
        if not existing_frames and output_path:
            # no chaser frames — fall back to HILMI image dirs
            base = os.path.dirname(output_path)
            for hilmi_dir in hilmi_folders(config or {}, "images"):
                existing_frames = _scan_frames(os.path.join(base, hilmi_dir))
                if existing_frames:
                    print(f"[DEBUG] Resume from HILMI dir: {hilmi_dir}")
                    break
        RESUME_FRAME = max(existing_frames) + 1 if existing_frames else 0
        print(f"[DEBUG] output_path: {output_path}")
        print(f"[DEBUG] RESUME_FRAME: {RESUME_FRAME}")
    else:
        RESUME_FRAME = 0
        print(f"[DEBUG] output_path is None: RESUME_FRAME: {RESUME_FRAME}")

    RSO = bpy.data.objects.get(RSO_name)
    chaser = bpy.data.objects.get(chaser_name)
    overhead_cam = bpy.data.objects.get(overhead_name) if overhead_name else None

    if not RSO or not chaser:
        raise ValueError(f"[Error] Missing RSO ({RSO}) or Chaser ({chaser})")

    omega = calculate_angular_velocity(orbit_radius_km)
    # seconds_total already carries the VBAR long span (utils.get_orbit_duration), and
    # the Sun, Moon and Earth animations are keyframed against it, so deriving a
    # separate span here would put the RSO on a different clock than its lighting
    times = timebase_seconds(seconds_total, total_frames)
    
    delta_x_m = delta_x
    x_co, y_co, z_co = generate_orbits(inspection_orbit, times, omega, delta_x_m, float(z0 or 0.0))

    print(f"[DEBUG] delta_x_m: {delta_x_m}")
    print(f"[DEBUG] omega: {omega}")
    print("[DEBUG] First 3 orbit coords (meters):")
    for i in range(min(3, len(x_co))):
        print(f"  Frame {i}: x={x_co[i]:.3f}, y={y_co[i]:.3f}, z={z_co[i]:.3f}")
        dist = np.sqrt(x_co[i]**2 + y_co[i]**2 + z_co[i]**2)
        print(f"    Distance from origin: {dist:.3f} m")

    if plot_orbit:
        chaser_eci_list = []  # chaser ECI in BU
        chaser_lvlh_list = []
        shadow_type_list = []
        sun_hat_list = []

    frame_scores = []
    # per-component accumulators for interpretability
    comp_vis, comp_info, comp_shadow, comp_sun = [], [], [], []

    # build the visibility DB (octree/POI) once, now that RSO/chaser are known
    cfg = config if isinstance(config, dict) else (CONFIG if isinstance(CONFIG, dict) else {})
    cov_cfg = cfg.get("coverage", {})
    compute_octree = bool(cfg.get("compute_octree_coverage", cov_cfg.get("compute_octree_coverage", True)))
    plot_octree = bool(cfg.get("plot_octree_coverage", False))
    filter_eclipse = bool(cfg.get("filter_eclipse", False))
    n_poi = int(cov_cfg.get('n_poi', 10000))
    s2_deg = float(cov_cfg.get('s2_deg', 2.0))
    # RSO object is the parent mesh root for the visibility DB
    satellite_parent_obj = RSO
    if compute_octree:
        try:
            visdb = VisibilityDB.build(rso_obj=satellite_parent_obj, s2_step_deg=s2_deg, n_poi=n_poi)
            if visdb is not None:
                print(f"[OCT] built: POIs={visdb.poi_xyz.shape[0]}, S2_dirs={visdb.s2_dirs.shape[0]}")
            coverage_tracker = CoverageTracker(n_poi=visdb.poi_xyz.shape[0])
            info_tracker = InfoTracker(
                poi_xyz=visdb.poi_xyz,
                poi_normals=visdb.poi_normals,
                C=float(cov_cfg.get('mig_C', 1.0)),
                beta=float(cov_cfg.get('mig_beta', 1.5)),
                norm=float(cov_cfg.get('mig_norm', 0.25)),
            )
        except Exception as e:
            print(f"[WARN] Failed to build VisibilityDB: {e}")
            visdb = None
            coverage_tracker = CoverageTracker(n_poi=n_poi)
            info_tracker = None
    else:
        visdb = None
        coverage_tracker = None
        info_tracker = None
    # ======================
    # PER-POI UNION & HIT TRACKING
    # ======================
    if compute_octree and visdb is not None:
        N_POI = int(visdb.poi_xyz.shape[0])
        union_mask = np.zeros(N_POI, dtype=bool)
        hits_per_poi = np.zeros(N_POI, dtype=np.int32)
        poi_world = np.asarray(visdb.poi_xyz, dtype=np.float32)
    else:
        N_POI = 0
        union_mask = np.zeros(0, dtype=bool)
        hits_per_poi = np.zeros(0, dtype=np.int32)
        poi_world = np.zeros((0, 3), dtype=np.float32)

    per_frame_cov = []
    cam_positions_world = []              # per-frame camera position in world coords (for plotting)

    # labeling / mask-render config (DTE mode)
    label_cfg = {}
    if isinstance(cfg, dict):
        lbl = cfg.get("labeling", {})
        if isinstance(lbl, dict) and isinstance(lbl.get("dte"), dict):
            label_cfg = lbl.get("dte", {})
        elif isinstance(lbl, dict):
            label_cfg = lbl
    label_enable = bool(label_cfg.get("enable", False))
    render_masks = bool(label_cfg.get("render_masks", True))
    suppress_non_rso = bool(label_cfg.get("suppress_non_rso", True))
    mask_dirname = label_cfg.get("mask_output_dirname", "chaser_masks")

    # --- Dual-camera setup (chaser POV + RSO V-bar POV) ---
    dual_cam_enabled = bool((cfg or {}).get("dual_camera_setup", False))
    _dc_chaser_mesh = None
    _dc_rso_cam = None
    _dc_quat_log = None
    if dual_cam_enabled:
        try:
            from dual_camera import (
                CHASER_OBJ_NAME, RSO_CAM_NAME, QuaternionLog,
            )
            _dc_chaser_mesh = bpy.data.objects.get(CHASER_OBJ_NAME)
            _dc_rso_cam = bpy.data.objects.get(RSO_CAM_NAME)
            _dc_quat_log = QuaternionLog()
            if _dc_chaser_mesh is None:
                print("[dual_camera] WARNING: dual_camera_setup=True but "
                      f"object '{CHASER_OBJ_NAME}' not found (scene_setup hook missed?)")
            if _dc_rso_cam is None:
                print(f"[dual_camera] WARNING: dual_camera_setup=True but "
                      f"object '{RSO_CAM_NAME}' not found")
        except Exception as _dce:
            print(f"[dual_camera] WARNING: failed to attach refs: {_dce}")
            dual_cam_enabled = False
    labels_json = label_cfg.get("labels_json")
    # auto-resolve labels_json when unset or "auto"
    if not labels_json or str(labels_json).strip().lower() == "auto":
        try:
            rso_name = cfg.get("RSO_name") or RSO_name
            if rso_name:
                labels_json = f"labeling_tools/class_keys/labels_{rso_name}.json"
        except Exception:
            pass

    def _resolve_repo_path(path_value):
        if not path_value:
            return None
        try:
            p = Path(path_value)
            if p.is_absolute():
                return str(p)
            return str((Path(__file__).resolve().parents[1] / p).resolve())
        except Exception:
            return str(path_value)

    def _hex_to_rgba01(hx):
        hx = hx.strip().lstrip("#")
        return (int(hx[0:2], 16) / 255.0, int(hx[2:4], 16) / 255.0, int(hx[4:6], 16) / 255.0, 1.0)

    def _load_label_map(path_value):
        if not path_value:
            return []
        p = _resolve_repo_path(path_value)
        if not p or not os.path.exists(p):
            print(f"[LABEL] WARNING: labels_json not found: {p}")
            return []
        try:
            with open(p, "r", encoding="utf-8") as f:
                raw = json.load(f)
        except Exception as e:
            print(f"[LABEL] WARNING: failed to read labels_json: {e}")
            return []
        items = []
        for hx, meta in raw.items():
            name = meta.get("name") if isinstance(meta, dict) else str(meta)
            items.append((name, hx))
        return items

    label_items = _load_label_map(labels_json) if (label_enable and render_masks) else []
    label_names = {name for name, _ in label_items}
    try:
        resolved_labels = _resolve_repo_path(labels_json) if labels_json else None
        print(f"[LABEL] enable={label_enable} render_masks={render_masks} suppress_non_rso={suppress_non_rso}")
        print(f"[LABEL] labels_json={labels_json} resolved={resolved_labels} items={len(label_items)} mask_dirname={mask_dirname}")
    except Exception:
        pass

    def _is_under(obj, root):
        cur = obj
        while cur is not None:
            if cur == root:
                return True
            cur = getattr(cur, "parent", None)
        return False

    def _build_label_materials():
        mats = {}
        for name, hx in label_items:
            mat = bpy.data.materials.new(f"__MASK_{name}")
            mat.use_nodes = True
            nt = mat.node_tree
            for n in list(nt.nodes):
                nt.nodes.remove(n)
            emit = nt.nodes.new("ShaderNodeEmission")
            emit.inputs["Color"].default_value = _hex_to_rgba01(hx)
            emit.inputs["Strength"].default_value = 1.0
            out = nt.nodes.new("ShaderNodeOutputMaterial")
            nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
            mats[name] = mat
        return mats

    label_mats = _build_label_materials() if label_items else {}
    rso_root = RSO
    rso_meshes = [o for o in bpy.data.objects if o.type == "MESH" and _is_under(o, rso_root)]

    def _apply_mask_state():
        mat_stash = {}
        hide_stash = {}
        for o in bpy.data.objects:
            try:
                hide_stash[o.name] = (o.hide_render, o.hide_viewport)
            except Exception:
                pass
        if suppress_non_rso:
            for o in bpy.data.objects:
                if not _is_under(o, rso_root):
                    try:
                        o.hide_render = True
                    except Exception:
                        pass
        for o in rso_meshes:
            if o.name in label_names:
                # stash originals and overwrite each slot in-place so the
                # depsgraph tracks the change
                mat_stash[o.name] = [m for m in o.data.materials]
                label_mat = label_mats[o.name]
                for i in range(len(o.data.materials)):
                    o.data.materials[i] = label_mat
                try:
                    o.hide_render = False
                except Exception:
                    pass
            else:
                try:
                    o.hide_render = True
                except Exception:
                    pass
        return mat_stash, hide_stash

    def _restore_mask_state(mat_stash, hide_stash):
        for name, mats in mat_stash.items():
            obj = bpy.data.objects.get(name)
            if not obj or obj.type != "MESH":
                continue
            # restore each slot in-place to preserve slot count/indices
            for i, m in enumerate(mats):
                if i < len(obj.data.materials):
                    obj.data.materials[i] = m
        for name, states in hide_stash.items():
            obj = bpy.data.objects.get(name)
            if not obj:
                continue
            try:
                obj.hide_render, obj.hide_viewport = states
            except Exception:
                pass
        # force depsgraph update so Cycles re-syncs restored materials
        try:
            bpy.context.view_layer.update()
        except Exception:
            pass

    ema_state = {}  # keyed by chaser/camera name
    weights = cfg.get('scoring', {}).get('weights', None)
    ema_alpha = float(cfg.get('scoring', {}).get('ema_alpha', 0.2))
    # Standard color management (not Filmic) for physically accurate renders
    _scene_cm = bpy.context.scene
    _scene_cm.view_settings.view_transform = 'Standard'
    _scene_cm.view_settings.look = 'None'
    _scene_cm.view_settings.exposure = float(cfg.get('view_exposure_stops', 0.0) or 0.0)
    print(f"[COLOR] Set view_transform='Standard', look='None', exposure={_scene_cm.view_settings.exposure:g} stops")

    print(f"[DEBUG] Starting animate_RSO_and_chaser: orbit={inspection_orbit}, delta_x={delta_x}, total_frames={total_frames}")
    print(f"[DEBUG] times array length: {len(times)}")
    print(f"[DEBUG] output_path: {output_path}")
    print(f"[DEBUG] RESUME_FRAME: {RESUME_FRAME}")

    orbit_debug_info = []
    debug_append_count = 0

    # conservative camera FOV from intrinsics (min of x/y angle)
    cam = bpy.data.objects.get(chaser_name)
    if compute_octree and cam is not None:
        try:
            cam_params = calculate_camera_parameters(cam)
            fov_deg = float(np.degrees(min(cam_params['camera_angle_x'], cam_params['camera_angle_y'])))
            try:
                lens_mm = float(cam.data.lens)
                sensor_w = float(getattr(cam.data, 'sensor_width', float('nan')))
                sensor_h = float(getattr(cam.data, 'sensor_height', sensor_w))
                print(f"[OCT] FOV (deg) = {fov_deg:.2f}, lens(mm) = {lens_mm:.2f}, sensor_w(mm) = {sensor_w:.2f}, sensor_h(mm) = {sensor_h:.2f}")
            except Exception:
                print(f"[OCT] FOV (deg) = {fov_deg:.2f}")
        except Exception:
            fov_deg = 45.0
    else:
        fov_deg = 45.0

    per_frame_cov = per_frame_cov if 'per_frame_cov' in locals() else []
    # RSO attitude mode: "lvlh" = nadir-pointing, "spin" = inertial Z-spin,
    # "tumble" = multi-axis debris tumble, "yaw_only" = LVLH + yaw about nadir
    rso_attitude_mode = str(cfg.get("rso_attitude_mode", "lvlh")).lower().strip()
    rso_cam_fixed = bool(cfg.get("rso_cam_fixed", False))
    # optional spin about local Z: angle (deg), rate (deg/min -> deg/s)
    spin_angle_deg = float(cfg.get("rso_spin_angle_deg", 0.0) or 0.0)
    spin_rate_deg_s = float(cfg.get("rso_spin_rate_deg_min", 0.0) or 0.0) / 60.0
    spin_enabled = abs(spin_angle_deg) > 1e-12 or abs(spin_rate_deg_s) > 1e-12
    # yaw-only: LVLH nadir-point + rotation about body Z
    # (3 deg/min ~ 300 deg coverage over a 100-min LEO orbit)
    yaw_rate_deg_s = float(cfg.get("rso_yaw_rate_deg_min", 0.0) or 0.0) / 60.0
    yaw_angle0_deg = float(cfg.get("rso_yaw_angle_deg", 0.0) or 0.0)
    # tumble: body-frame angular velocity (deg/min per axis -> rad/s)
    tumble_wx = math.radians(float(cfg.get("rso_tumble_rate_x_deg_min", 0.0) or 0.0) / 60.0)
    tumble_wy = math.radians(float(cfg.get("rso_tumble_rate_y_deg_min", 0.0) or 0.0) / 60.0)
    tumble_wz = math.radians(float(cfg.get("rso_tumble_rate_z_deg_min", 0.0) or 0.0) / 60.0)
    tumble_omega_mag = math.sqrt(tumble_wx**2 + tumble_wy**2 + tumble_wz**2)
    if tumble_omega_mag > 1e-12:
        tumble_axis = mathutils.Vector((tumble_wx, tumble_wy, tumble_wz)).normalized()
    else:
        tumble_axis = mathutils.Vector((0.0, 0.0, 1.0))
    # tumble about a fixed body axis at a constant rate is one rotation by |w| (t - t0),
    # computed per frame in closed form (accumulating q @ dq in float32 drifted ~6e-8 rad
    # per frame)
    tumble_q = mathutils.Quaternion()  # identity at the first frame
    tumble_t0 = float(times[0]) if len(times) else 0.0
    tumble_ax = np.array([tumble_wx, tumble_wy, tumble_wz], dtype=np.float64) if tumble_omega_mag > 1e-12 \
        else np.array([0.0, 0.0, 1.0])
    tumble_ax = tumble_ax / np.linalg.norm(tumble_ax)
    # chaser pointing error: the boresight is not perfectly on the RSO. Same model and
    # config block as the SDA/ephemeris path (see camera_utils.PointingError); read from
    # the run config or from its camera block, and off unless a config turns it on.
    pointing_error = PointingError.from_config(cfg, cfg.get("camera") or {})
    pointing_error_log = []
    if pointing_error:
        _cam_cfg_pe = cfg.get("camera") or {}
        _rx = int(_cam_cfg_pe.get("resolution_x", 640) or 640)
        _lens = float(_cam_cfg_pe.get("lens_mm", 50.0) or 50.0)
        _sw = float(_cam_cfg_pe.get("sensor_width_mm", 36.0) or 36.0)
        # scale at the principal point (degrees per pixel), where the tracked RSO sits.
        # Not FOV/resolution: on a wide inspection lens that average understates the
        # center scale by several percent.
        _dpp = math.degrees(math.atan((_sw / max(1, _rx)) / _lens))
        print(f"[POINTING] Chaser pointing error: {pointing_error.describe(_dpp)}")
    if rso_cam_fixed:
        print("[RSO] Camera-fixed mode: RSO locked to LVLH (stationary w.r.t. LVLH cameras)")
        if rso_attitude_mode != "lvlh":
            print(f"[RSO] WARNING: rso_cam_fixed overrides rso_attitude_mode={rso_attitude_mode!r}; "
                  f"set rso_cam_fixed false for the target to move")
    elif rso_attitude_mode == "yaw_only":
        print(f"[YAW] LVLH + yaw about nadir: angle0={yaw_angle0_deg:.1f}°, rate={yaw_rate_deg_s * 60.0:.1f}°/min")
    elif rso_attitude_mode == "tumble":
        rates_dpm = (tumble_wx * 60.0 * 180.0 / math.pi,
                     tumble_wy * 60.0 * 180.0 / math.pi,
                     tumble_wz * 60.0 * 180.0 / math.pi)
        print(f"[TUMBLE] Enabled: body-frame rates (deg/min) X={rates_dpm[0]:.3f}, Y={rates_dpm[1]:.3f}, Z={rates_dpm[2]:.3f}")
    elif rso_attitude_mode == "lvlh":
        print("[RSO] Attitude mode: LVLH (nadir-pointing, body Z → Earth)")
    elif spin_enabled:
        print(f"[SPIN] Enabled: angle0={spin_angle_deg:.3f} deg, rate={spin_rate_deg_s * 60.0:.3f} deg/min ({spin_rate_deg_s:.4f} deg/s, axis=Z)")
    else:
        print("[RSO] Attitude mode: spin (no spin configured, identity orientation)")
    # log the locked FOV/POI settings so plotter and summary agree
    if compute_octree:
        try:
            print(f"[OCT] fov_deg(locked)={fov_deg:.2f}, s2_step_deg={s2_deg:.2f}, n_poi={n_poi}")
        except Exception:
            pass

    # ======================
    # HILMI CAMERA LVLH OFFSETS
    # ======================
    _hilmi_rig = hilmi_rig(config or {})
    _hilmi_lvlh_bu = hilmi_lvlh_offsets_bu(config or {}, bpy.data.objects.get(RSO_name))
    _hilmi_up_lvlh = {c["name"]: np.array(c["up_lvlh"], dtype=float) for c in _hilmi_rig}
    print(f"[HILMI] LVLH offsets (BU): { {k: v.tolist() for k, v in _hilmi_lvlh_bu.items()} }")

    # ======================
    # DEPTH RENDER SETUP (compositor: masked EXR + normalized masked PNG16)
    # ======================
    # Background Z = clip_end (huge), satellite Z ~ delta_x/SCENE_UNIT (tiny).
    # A Z-threshold mask (LessThan) zeroes the background without film_transparent
    # (which configure_render_settings resets to False).
    #
    #   Z ─┬─> LessThan(threshold) ──────────────> object_mask (1 on object, 0 on bg)
    #      ├─> Multiply(Z, object_mask) ──────────> EXR  (raw depth, bg=0)
    #      └─> MapRange([zmin,zmax]→[0,1]) ──┐
    #          Multiply(mapped, object_mask) ─┘──> PNG16 (normalized, bg=0)
    render_depth = bool(cfg.get("render_depth", False))
    _depth_nodes = []   # list of output file nodes to update base_path per render
    if render_depth and output_path:
        try:
            vl = bpy.context.view_layer
            vl.use_pass_z = True
            scene = bpy.context.scene
            scene.use_nodes = True
            tree = scene.node_tree

            # find or create the RenderLayers node
            _rl_node = None
            for _n in tree.nodes:
                if _n.type == 'R_LAYERS':
                    _rl_node = _n
                    break
            if _rl_node is None:
                _rl_node = tree.nodes.new("CompositorNodeRLayers")

            _depth_socket = _rl_node.outputs.get("Depth") or _rl_node.outputs.get("Z")
            if _depth_socket is None:
                print("[DEPTH] WARNING: No Depth/Z output on RenderLayers node", flush=True)
            else:
                # normalize over [0, delta_x_BU]; satellite Z is ~30-60% of
                # delta_x for NMC orbits, so this gives good spread
                _dist_bu = float(delta_x) / SCENE_UNIT_IN_METERS
                _zmin = 0.0
                _zmax = _dist_bu
                # anything beyond 10x delta_x is background
                _z_thresh = _dist_bu * 10.0
                print(f"[DEPTH] MapRange=[{_zmin:.6f}, {_zmax:.6f}] BU, "
                      f"bg_threshold={_z_thresh:.6f} BU "
                      f"(delta_x={delta_x}m)",
                      flush=True)

                # object mask: LessThan(Z, threshold) -> 1 where Z<thresh (object)
                _lt_node = tree.nodes.new("CompositorNodeMath")
                _lt_node.name = "__DTE_DEPTH_LT__"
                _lt_node.operation = 'LESS_THAN'
                tree.links.new(_depth_socket, _lt_node.inputs[0])
                _lt_node.inputs[1].default_value = _z_thresh

                # raw masked EXR: Multiply(Z, mask)
                _mul_exr = tree.nodes.new("CompositorNodeMath")
                _mul_exr.name = "__DTE_DEPTH_MUL_EXR__"
                _mul_exr.operation = 'MULTIPLY'
                tree.links.new(_depth_socket, _mul_exr.inputs[0])
                tree.links.new(_lt_node.outputs[0], _mul_exr.inputs[1])

                _depth_exr = tree.nodes.new("CompositorNodeOutputFile")
                _depth_exr.name = "__DTE_DEPTH_EXR__"
                _depth_exr.format.file_format = 'OPEN_EXR'
                _depth_exr.format.color_mode = 'BW'
                _depth_exr.format.color_depth = '32'
                _depth_exr.file_slots[0].path = "depth_"
                tree.links.new(_mul_exr.outputs[0], _depth_exr.inputs[0])

                # normalized masked PNG16: Multiply(MapRange(Z), mask)
                _map_node = tree.nodes.new("CompositorNodeMapRange")
                _map_node.name = "__DTE_DEPTH_MAP__"
                _map_node.use_clamp = True
                _map_node.inputs['From Min'].default_value = _zmin
                _map_node.inputs['From Max'].default_value = _zmax
                _map_node.inputs['To Min'].default_value = 0.0
                _map_node.inputs['To Max'].default_value = 1.0
                tree.links.new(_depth_socket, _map_node.inputs[0])

                _mul_png = tree.nodes.new("CompositorNodeMath")
                _mul_png.name = "__DTE_DEPTH_MUL_PNG__"
                _mul_png.operation = 'MULTIPLY'
                tree.links.new(_map_node.outputs[0], _mul_png.inputs[0])
                tree.links.new(_lt_node.outputs[0], _mul_png.inputs[1])

                _depth_png = tree.nodes.new("CompositorNodeOutputFile")
                _depth_png.name = "__DTE_DEPTH_PNG__"
                _depth_png.format.file_format = 'PNG'
                _depth_png.format.color_mode = 'BW'
                _depth_png.format.color_depth = '16'
                _depth_png.file_slots[0].path = "depth_"
                tree.links.new(_mul_png.outputs[0], _depth_png.inputs[0])

                _depth_nodes = [_depth_exr, _depth_png]
                print("[DEPTH] Compositor depth enabled "
                      "(Z-threshold masked EXR + normalized PNG16)", flush=True)
        except Exception as _e:
            print(f"[DEPTH] WARNING: Failed to set up depth nodes: {_e}", flush=True)
            import traceback; traceback.print_exc()
            _depth_nodes = []

    eclipse_skip_count = 0
    for frame, t in enumerate(times):
        # debug print on first, last, and every 25th frame
        if frame == 0 or frame == len(times) - 1 or frame % 25 == 0:
            eci_km_dbg = get_rso_eci_km(orbit_radius_km, t, omega, orbit_inclination)
            lvlh_km_dbg = np.array([x_co[frame], y_co[frame], z_co[frame]]) / 1000.0
            lvlh_to_eci_dbg = lvlh_to_eci_matrix(orbit_radius_km, omega, t, orbit_inclination)
            chaser_eci_km_dbg = lvlh_to_eci_dbg @ lvlh_km_dbg + eci_km_dbg
            print(f"[DEBUG][Frame {frame}] delta_x={delta_x}, t={t}, RSO_ECI_km={eci_km_dbg}, Chaser_ECI_km={chaser_eci_km_dbg}, dist_to_RSO_km={np.linalg.norm(chaser_eci_km_dbg - eci_km_dbg):.6f}")
        # chunk fast-forward: skip Blender work before RESUME_FRAME (every attitude,
        # tumble included, is analytic and needs no state)
        if frame < RESUME_FRAME:
            continue

        # chunk end: stop once past our assigned range
        if frame_chunk_end is not None and frame >= int(frame_chunk_end):
            print(f"[CHUNK] frame_chunk_end={frame_chunk_end} reached at frame {frame}, stopping loop")
            break

        # RSO ECI position at this time
        eci_km = get_rso_eci_km(orbit_radius_km, t, omega, orbit_inclination)

        # RSO is always at the origin
        RSO.location = (0, 0, 0)
        RSO.keyframe_insert(data_path="location", frame=frame)
        # LVLH->ECI rotation (drives both RSO attitude and chaser position)
        lvlh_to_eci = lvlh_to_eci_matrix(orbit_radius_km, omega, t, orbit_inclination)

        # RSO attitude
        if rso_cam_fixed or rso_attitude_mode == "lvlh":
            # LVLH-locked: body X->V-bar, Y->H-bar, Z->nadir.
            # rso_cam_fixed counter-rotates so the RSO appears stationary to
            # LVLH-tracking cameras
            R_mat = mathutils.Matrix(lvlh_to_eci.tolist()).to_3x3()
            RSO.rotation_mode = 'QUATERNION'
            RSO.rotation_quaternion = R_mat.to_quaternion()
            RSO.keyframe_insert(data_path="rotation_quaternion", frame=frame)
        elif rso_attitude_mode == "yaw_only":
            # LVLH nadir-point + yaw about body Z; q_lvlh aligns to LVLH,
            # q_yaw rotates about body Z in the body frame
            R_mat = mathutils.Matrix(lvlh_to_eci.tolist()).to_3x3()
            q_lvlh = R_mat.to_quaternion()
            yaw_rad = math.radians(yaw_angle0_deg + yaw_rate_deg_s * float(t))
            q_yaw = mathutils.Quaternion((0.0, 0.0, 1.0), yaw_rad)
            RSO.rotation_mode = 'QUATERNION'
            RSO.rotation_quaternion = q_lvlh @ q_yaw
            RSO.keyframe_insert(data_path="rotation_quaternion", frame=frame)
        elif rso_attitude_mode == "tumble":
            # multi-axis debris tumble about a fixed body axis: exact rotation at t
            if tumble_omega_mag > 1e-12:
                # angle and components in double, the angle reduced mod 4 pi (the period of
                # a quaternion), so float32 only rounds the final components
                half = 0.5 * math.fmod(tumble_omega_mag * (float(t) - tumble_t0), 4.0 * math.pi)
                sh = math.sin(half)
                tumble_q = mathutils.Quaternion((math.cos(half), tumble_ax[0] * sh, tumble_ax[1] * sh,
                                                 tumble_ax[2] * sh))
            RSO.rotation_mode = 'QUATERNION'
            RSO.rotation_quaternion = tumble_q
            RSO.keyframe_insert(data_path="rotation_quaternion", frame=frame)
        else:
            # inertial spin about world Z
            spin_rad = math.radians(spin_angle_deg + spin_rate_deg_s * float(t))
            RSO.rotation_mode = 'QUATERNION'
            RSO.rotation_quaternion = mathutils.Quaternion((0.0, 0.0, 1.0), spin_rad)
            RSO.keyframe_insert(data_path="rotation_quaternion", frame=frame)

        # chaser in LVLH -> ECI, then shift so RSO sits at the origin
        lvlh_km = np.array([x_co[frame], y_co[frame], z_co[frame]]) / 1000.0
        chaser_eci_km = lvlh_to_eci @ lvlh_km + eci_km
        chaser_scene = to_scene_units_km(chaser_eci_km - eci_km)
        chaser.location = chaser_scene
        chaser.keyframe_insert(data_path="location", frame=frame)

        # chaser camera: point at the RSO at the origin
        cam = bpy.data.objects.get("Chaser Cam")
        if cam:
            cam.location = chaser_scene
            cam.rotation_mode = 'QUATERNION'
            cam.rotation_quaternion = look_at_quaternion(
                from_point=cam.location,
                to_point=(0, 0, 0)
            )
            # imperfect tracking: mis-point the boresight before keyframing, so the RSO
            # wanders around the principal point instead of sitting pinned to it. Driven
            # by elapsed seconds t, so the wave is cadence-independent.
            if pointing_error:
                _pe = pointing_error.apply(cam, float(t))
                pointing_error_log.append(dict(frame=frame, t_s=float(t), **_pe))
            cam.keyframe_insert(data_path="location", frame=frame)
            cam.keyframe_insert(data_path="rotation_quaternion", frame=frame)

        # optional overhead camera
        if overhead_cam:
            overhead_cam.location = chaser_scene + to_scene_units_km(DEFAULT_OVERHEAD_OFFSET_KM)
            overhead_cam.keyframe_insert(data_path="location", frame=frame)

        # dual-camera: position chaser mesh + RSO V-bar camera
        if dual_cam_enabled and (_dc_chaser_mesh is not None or _dc_rso_cam is not None):
            try:
                from dual_camera import update_dual_cam_pose
                _rso_quat = RSO.rotation_quaternion.copy() if RSO else mathutils.Quaternion((1, 0, 0, 0))
                _q_entry = update_dual_cam_pose(
                    frame=frame,
                    chaser_mesh=_dc_chaser_mesh,
                    rso_cam=_dc_rso_cam,
                    rso_obj=RSO,
                    chaser_scene_bu=Vector(chaser_scene),
                    lvlh_to_eci_3x3=lvlh_to_eci,
                    rso_quat=_rso_quat,
                )
                if _dc_quat_log is not None:
                    _dc_quat_log.append(frame, _q_entry["chaser_q_xyzw"], _q_entry["rso_q_xyzw"])
            except Exception as _dce2:
                print(f"[dual_camera] frame {frame} pose update error: {_dce2}")

        # reposition HILMI cameras to track the rotating LVLH frame.
        # each camera's up vector is fixed in LVLH (see hilmi_rig) so the RSO
        # appears stationary under rso_cam_fixed
        for _hname, _offset_bu in _hilmi_lvlh_bu.items():
            _hcam = bpy.data.objects.get(_hname)
            if _hcam is None:
                continue
            _p_world = lvlh_to_eci @ _offset_bu   # RSO at origin
            _hcam.location = Vector(_p_world.tolist())
            _hcam.rotation_mode = 'QUATERNION'
            _hcam.rotation_quaternion = look_at_quaternion(
                from_point=_hcam.location,
                to_point=(0, 0, 0),
                up_axis=Vector((lvlh_to_eci @ _hilmi_up_lvlh[_hname]).tolist())
            )
            _hcam.keyframe_insert(data_path="location", frame=frame)
            _hcam.keyframe_insert(data_path="rotation_quaternion", frame=frame)

        # shader sun_dir update from the per-frame sun data
        if sun_directions:
            try:
                # [rso_to_sun_dir, earth_to_sun_dir, sun_vec_km, rso_eci_km]
                if len(sun_directions[frame]) >= 4:
                    sun_vec_km_frame = np.array(sun_directions[frame][2])
                    rso_eci_km_frame = np.array(sun_directions[frame][3])
                    update_hapke_sun_direction(frame, sun_vec_km_frame, rso_eci_km_frame)
                else:
                    print(f"[Warning] Frame {frame}: sun_directions format outdated, skipping shader update")
            except (IndexError, TypeError) as e:
                print(f"[Warning] Frame {frame}: Error accessing sun_directions: {e}")

    # collect debug data and compute viewpoint scores
        if sun_directions is not None:
            rso_to_sun_hat = np.array(sun_directions[frame][0])    # RSO->Sun
            earth_to_sun_hat = np.array(sun_directions[frame][1])  # Earth->Sun
        else:
            rso_to_sun_hat = np.array([1,0,0])
            earth_to_sun_hat = np.array([1,0,0])

        # shadow classification in scene geometry (RSO at origin, Earth at -eci_km).
        # shadow when Earth lies toward the Sun as seen from the RSO
        earth_scene_pos = to_scene_units_km(-eci_km)
        shadow_type = classify_shadow(earth_scene_pos, rso_to_sun_hat)

        # collect plot data even for filtered frames
        if plot_orbit:
            chaser_eci_BU = chaser_eci_km / 10.0
            chaser_eci_list.append(chaser_eci_BU)
            chaser_lvlh_list.append([meters_to_BU(x_co[frame]), meters_to_BU(y_co[frame]), meters_to_BU(z_co[frame])])
            sun_hat_list.append(rso_to_sun_hat)
            shadow_type_list.append(shadow_type)

        # track contiguous uneclipsed sequences (for metadata/IDs)
        if 'sequence_segments' not in locals():
            sequence_segments = []
            current_seq_start = None
            current_seq_end = None
            current_seq_count = 0

        # skip eclipse frames for scoring/rendering when requested (plot data already collected)
        if filter_eclipse and shadow_type == 'umbra':
            if current_seq_start is not None:
                sequence_segments.append({
                    "start_frame": int(current_seq_start),
                    "end_frame": int(current_seq_end if current_seq_end is not None else frame - 1),
                    "frame_count": int(current_seq_count),
                })
                current_seq_start = None
                current_seq_end = None
                current_seq_count = 0
            eclipse_skip_count += 1
            print(f"[FILTER] Skipping frame {frame} (umbra)")
            continue

        if current_seq_start is None:
            current_seq_start = frame
        current_seq_end = frame
        current_seq_count += 1

        # rso_cam-masks-only (env var or config): only re-render the rso_cam mask,
        # gated on chaser_cam frame existence so we redo only finished frames
        rso_cam_masks_only = dual_cam_enabled and (
            bool((cfg or {}).get("rso_cam_masks_only", False))
            or os.environ.get("DTE_RSO_CAM_MASKS_ONLY", "0") == "1"
        )

        # only render/save when save_frames is set
        if output_path and bool(save_frames) and bool(render_chaser):
            os.makedirs(output_path, exist_ok=True)
            output_file = os.path.join(output_path, f"frame_{frame:05}.png")
            if not rso_cam_masks_only:
                print(f"[DEBUG][Frame {frame}] Checking frame save: frame={frame}, RESUME_FRAME={RESUME_FRAME}, output_file='{output_file}'")
                print(f"[DEBUG][Frame {frame}] file_exists={os.path.exists(output_file)}, frame >= RESUME_FRAME={frame >= RESUME_FRAME}")
            if rso_cam_masks_only:
                _scen = Path(output_path).parent
                # wait for the main sweep to finish this frame's chaser RGB
                # (chaser_images/ flat or chaser_cam/images/ after restructure)
                chaser_done = (
                    os.path.exists(output_file)
                    or (_scen / "chaser_cam" / "images" / f"frame_{frame:05}.png").exists()
                )
                _do_iter = (frame >= RESUME_FRAME) and chaser_done
                # delete the stale mask so render_rso_cam_mask's file-exists
                # guard doesn't skip it
                if _do_iter:
                    _rso_mask_file = _scen / "rso_cam" / "masks" / f"mask_{frame:05}.png"
                    if _rso_mask_file.exists():
                        try:
                            _rso_mask_file.unlink()
                        except Exception:
                            pass
            else:
                _do_iter = (frame >= RESUME_FRAME) and not os.path.exists(output_file)
            if _do_iter:
                # dual-cam: render the RSO V-bar pass first (chaser mesh visible),
                # then hide the chaser mesh and render the chaser cam
                if dual_cam_enabled and _dc_rso_cam is not None:
                    try:
                        from dual_camera import (
                            show_chaser_for_rso_cam, render_rso_cam_rgb,
                            render_rso_cam_mask,
                        )
                        show_chaser_for_rso_cam(_dc_chaser_mesh)
                        # force frame eval so this frame's rso_cam keyframes
                        # (location+rotation) apply before render reads the transform
                        bpy.context.scene.frame_set(frame)
                        bpy.context.view_layer.update()
                        _scenario_root = Path(os.path.dirname(output_path))
                        if not rso_cam_masks_only:
                            render_rso_cam_rgb(
                                scene=bpy.context.scene,
                                rso_cam=_dc_rso_cam,
                                chaser_mesh=_dc_chaser_mesh,
                                rso_obj=RSO,
                                frame=frame,
                                scenario_root=_scenario_root,
                                depth_nodes=_depth_nodes,
                            )
                        # rso_cam per-component segmentation mask (same labels
                        # JSON as the chaser_cam mask render)
                        render_rso_cam_mask(
                            scene=bpy.context.scene,
                            rso_cam=_dc_rso_cam,
                            chaser_mesh=_dc_chaser_mesh,
                            frame=frame,
                            scenario_root=_scenario_root,
                            depth_nodes=_depth_nodes,
                            label_mats=label_mats if label_items else None,
                            label_names=label_names if label_items else None,
                        )
                    except Exception as _dce3:
                        print(f"[dual_camera] frame {frame} rso_cam render error: {_dce3}")
                        import traceback; traceback.print_exc()
                if not rso_cam_masks_only:
                    print(f"[DEBUG][Frame {frame}] RENDERING frame to '{output_file}'")
                    if _depth_nodes:
                        _chaser_depth_dir = os.path.join(os.path.dirname(output_path), "chaser_depth")
                        os.makedirs(_chaser_depth_dir, exist_ok=True)
                        for _dn in _depth_nodes:
                            _dn.base_path = _chaser_depth_dir
                            _dn.mute = False
                    # dual-cam: hide chaser mesh before the chaser-cam render,
                    # else the camera sits inside the chaser body
                    if dual_cam_enabled and _dc_chaser_mesh is not None:
                        try:
                            from dual_camera import hide_chaser_for_chaser_cam
                            hide_chaser_for_chaser_cam(_dc_chaser_mesh)
                        except Exception:
                            pass
                    bpy.context.scene.render.image_settings.file_format = 'PNG'
                    bpy.context.scene.frame_set(frame)
                    bpy.context.scene.render.filepath = output_file
                    bpy.context.scene.camera = bpy.data.objects.get("Chaser Cam")
                    bpy.ops.render.render(write_still=True)
                    print(f"Saved: '{output_file}'")
                    if os.path.exists(output_file):
                        print(f"[DEBUG][Frame {frame}] SUCCESS: File exists after render")
                    else:
                        print(f"[DEBUG][Frame {frame}] ERROR: File does not exist after render!")
            else:
                print(f"[DEBUG][Frame {frame}] SKIPPING frame render")
        else:
            reason = "save_frames=False" if not bool(save_frames) else "output_path is None"
            print(f"[DEBUG][Frame {frame}] {reason}, skipping render")

        # rso_cam-masks-only: skip the rest of the per-frame loop
        if rso_cam_masks_only:
            continue

        # HILMI camera renders.
        # LVLH axes: X=along-track (V-bar), Y=cross-track (H-bar), Z=nadir (R-bar)
        _hilmi_folder_map = {c["name"]: f"hilmi_{c['slug']}_images" for c in _hilmi_rig}
        hilmi_cfg = (config or {}).get('hilmi_cameras', {})
        if output_path and bool(save_frames) and hilmi_cfg.get('render', False):
            scene = bpy.context.scene
            orig_camera = scene.camera
            base_folder = os.path.dirname(output_path)
            scene.frame_set(frame)
            for cam_name, folder_name in _hilmi_folder_map.items():
                cam_obj = bpy.data.objects.get(cam_name)
                if cam_obj is None:
                    continue
                hilmi_out = os.path.join(base_folder, folder_name)
                os.makedirs(hilmi_out, exist_ok=True)
                hilmi_file = os.path.join(hilmi_out, f"frame_{frame:05}.png")
                if frame >= RESUME_FRAME and not os.path.exists(hilmi_file):
                    if _depth_nodes:
                        _hilmi_depth_dir = os.path.join(base_folder, folder_name.replace("_images", "_depth"))
                        os.makedirs(_hilmi_depth_dir, exist_ok=True)
                        for _dn in _depth_nodes:
                            _dn.base_path = _hilmi_depth_dir
                            _dn.mute = False
                    scene.camera = cam_obj
                    scene.render.filepath = hilmi_file
                    bpy.ops.render.render(write_still=True)
                    print(f"[HILMI] Saved: '{hilmi_file}'")
            scene.camera = orig_camera

            # export per-frame camera-to-body poses (needed for tumble cases)
            try:
                from camera_utils import export_hilmi_frame_pose
                _vc = hilmi_cfg.get('vision_convention', True)
                _frame_poses = export_hilmi_frame_pose(RSO, frame, vision_convention=_vc, cfg=config)
                if _frame_poses:
                    _poses_dir = os.path.join(base_folder, "hilmi_poses")
                    os.makedirs(_poses_dir, exist_ok=True)
                    _pose_file = os.path.join(_poses_dir, f"pose_{frame:05}.json")
                    import json as _json
                    with open(_pose_file, "w") as _pf:
                        _json.dump({"frame": frame,
                                    "convention": transform_convention(
                                        "body", "camera_to_body",
                                        CAMERA_AXES_OPENCV if _vc else CAMERA_AXES_BLENDER),
                                    "cameras": _frame_poses}, _pf, indent=2)
            except Exception as _e:
                print(f"[HILMI] Per-frame pose export error: {_e}")

        # optional mask render for labeling (chaser + HILMI cameras)
        if output_path and bool(save_frames) and label_enable and render_masks and label_items:
            for _dn in _depth_nodes:
                _dn.mute = True
            try:
                scenario_root_p = Path(output_path).parent
                # chaser mask
                chaser_mask_root = str(scenario_root_p / mask_dirname)
                os.makedirs(chaser_mask_root, exist_ok=True)
                chaser_mask_file = os.path.join(chaser_mask_root, f"mask_{frame:05}.png")
                need_chaser = not os.path.exists(chaser_mask_file) and bool(render_chaser)
                # HILMI masks
                _hilmi_mask_map = {c["name"]: f"hilmi_{c['slug']}_masks" for c in _hilmi_rig}
                hilmi_mask_todo = {}
                if hilmi_cfg.get('render', False):
                    for _hcam, _hfolder in _hilmi_mask_map.items():
                        if bpy.data.objects.get(_hcam) is None:
                            continue
                        d = str(scenario_root_p / _hfolder)
                        os.makedirs(d, exist_ok=True)
                        mf = os.path.join(d, f"mask_{frame:05}.png")
                        if not os.path.exists(mf):
                            hilmi_mask_todo[_hcam] = mf
                if need_chaser or hilmi_mask_todo:
                    scene = bpy.context.scene
                    prev_engine = scene.render.engine
                    prev_trans = scene.render.film_transparent
                    prev_fmt = scene.render.image_settings.file_format
                    prev_mode = scene.render.image_settings.color_mode
                    prev_path = scene.render.filepath
                    prev_samples = scene.cycles.samples
                    prev_filter_type = scene.cycles.pixel_filter_type
                    prev_filter_width = scene.cycles.filter_width
                    prev_use_denoising = scene.cycles.use_denoising
                    prev_view_transform = scene.view_settings.view_transform
                    prev_look = scene.view_settings.look
                    prev_camera = scene.camera
                    mat_stash, hide_stash = _apply_mask_state()
                    try:
                        scene.render.film_transparent = True
                        scene.render.image_settings.file_format = 'PNG'
                        scene.render.image_settings.color_mode = 'RGB'
                        scene.cycles.samples = 1
                        scene.cycles.pixel_filter_type = 'BOX'
                        scene.cycles.filter_width = 0.01
                        scene.cycles.use_denoising = False
                        try:
                            scene.view_settings.view_transform = 'Raw'
                        except Exception:
                            scene.view_settings.view_transform = 'Standard'
                        scene.view_settings.look = 'None'
                        if need_chaser:
                            scene.render.filepath = chaser_mask_file
                            bpy.ops.render.render(write_still=True)
                        for _hcam, _hmf in hilmi_mask_todo.items():
                            _hobj = bpy.data.objects.get(_hcam)
                            if _hobj is None:
                                continue
                            scene.camera = _hobj
                            scene.render.filepath = _hmf
                            bpy.ops.render.render(write_still=True)
                            print(f"[HILMI] Saved mask: '{_hmf}'")
                    finally:
                        _restore_mask_state(mat_stash, hide_stash)
                        scene.camera = prev_camera
                        scene.render.engine = prev_engine
                        scene.render.film_transparent = prev_trans
                        scene.render.image_settings.file_format = prev_fmt
                        scene.render.image_settings.color_mode = prev_mode
                        scene.render.filepath = prev_path
                        scene.cycles.samples = prev_samples
                        scene.cycles.pixel_filter_type = prev_filter_type
                        scene.cycles.filter_width = prev_filter_width
                        scene.cycles.use_denoising = prev_use_denoising
                        scene.view_settings.view_transform = prev_view_transform
                        scene.view_settings.look = prev_look
            except Exception as e:
                print(f"[LABEL] WARNING: mask render failed on frame {frame}: {e}")
            for _dn in _depth_nodes:
                _dn.mute = False

        # RSO-to-chaser unit vector
        rso_to_cam = (chaser_eci_km - eci_km)
        if np.linalg.norm(rso_to_cam) > 0:
            rso_to_cam = rso_to_cam / np.linalg.norm(rso_to_cam)
        else:
            rso_to_cam = np.array([1,0,0])

        # per-frame visibility and MIG if the visibility DB exists
        cam = bpy.data.objects.get(chaser_name)
        if compute_octree and visdb is not None and cam is not None:
            cam_T_world = cam.matrix_world.copy()
            # world-space query (S2 + BVH are in world coords)
            vis_mask = visdb.visible_pois_from_cam(cam_T_world=cam_T_world, fov_deg=fov_deg, debug=(frame == 0))
            coverage_tracker.update(vis_mask)
            # persist union & hits, and remember the camera pose in world coords
            if vis_mask is not None and getattr(vis_mask, 'size', 0):
                try:
                    union_mask |= vis_mask
                    hits_per_poi[vis_mask] += 1
                except Exception:
                    pass
            try:
                cam_positions_world.append(np.array(cam.matrix_world.to_translation()))
            except Exception:
                pass
            # per-frame coverage fraction (mean of boolean mask)
            if vis_mask is not None:
                try:
                    per_frame_cov.append(float(np.mean(vis_mask)))
                except Exception:
                    pass
            # frame-0 diagnostic for zero-visibility cases
            if frame == 0:
                n_poi = visdb.poi_xyz.shape[0] if visdb is not None else 0
                n_vis = int(vis_mask.sum()) if vis_mask is not None else 0
                print(f"[OCT] Frame0: n_poi={n_poi}, n_vis={n_vis}, fov_deg={fov_deg:.2f}")
            if info_tracker is not None:
                mig = info_tracker.frame_mig(
                    vis_mask=vis_mask,
                    cam_world=cam_T_world.translation,
                    cam_R_world=cam_T_world.to_3x3()
                )
            else:
                mig = 0.0
        else:
            vis_mask = None
            mig = 0.0

        cam = bpy.data.objects.get(chaser_name)
        rso_obj = bpy.data.objects.get(RSO_name)

        # RSO not found by exact name: try common names, then any mesh
        if rso_obj is None:
            print(f"[WARNING] RSO object '{RSO_name}' not found, searching for alternatives...")
            for alt_name in ['Cassini', 'Sentinel-6', 'Jason-1', 'RSO', 'Satellite']:
                rso_obj = bpy.data.objects.get(alt_name)
                if rso_obj:
                    print(f"[WARNING] Using '{alt_name}' as RSO object instead of '{RSO_name}'")
                    break

            if rso_obj is None:
                all_objects = [obj.name for obj in bpy.data.objects if obj.type == 'MESH']
                print(f"[ERROR] No RSO object found. Available mesh objects: {all_objects}")
                # fall back to the first mesh
                if all_objects:
                    rso_obj = bpy.data.objects.get(all_objects[0])
                    print(f"[WARNING] Using '{all_objects[0]}' as fallback RSO object")
        
        scene = bpy.context.scene
        # analytic object pixel fraction via camera_utils helper
        analytic_obj_frac = None
        distance_m = None
        try:
            if cam is not None and rso_obj is not None:
                scene = bpy.context.scene
                width = scene.render.resolution_x
                height = scene.render.resolution_y
                cam_data = cam.data
                sensor_w = getattr(cam_data, 'sensor_width', None)
                focal = getattr(cam_data, 'lens', None)
                # camera-to-RSO distance in meters
                cam_pos = np.array(cam.location)
                rso_pos = np.array(rso_obj.location)
                dist_BU = np.linalg.norm(cam_pos - rso_pos)
                distance_m = dist_BU * SCENE_UNIT_IN_METERS
                # target radius from cross-section DB, else bounding box
                try:
                    eq_radius_m = np.sqrt(get_satellite_cross_sectional_area(rso_obj.name, extended=True) / np.pi)
                except Exception:
                    try:
                        bbox = np.array([rso_obj.matrix_world @ mathutils.Vector(corner) for corner in rso_obj.bound_box])
                        bbox_center = np.mean(bbox, axis=0)
                        distances_from_center = np.linalg.norm(bbox - bbox_center, axis=1)
                        eq_radius_m = np.max(distances_from_center) * SCENE_UNIT_IN_METERS
                    except Exception:
                        eq_radius_m = None
                if eq_radius_m is not None and focal is not None and sensor_w is not None:
                    analytic_obj_frac = analytic_pixel_fraction_from_radius(eq_radius_m, float(focal), float(sensor_w), int(width), int(height), float(distance_m))
        except Exception:
            analytic_obj_frac = None

        # per-camera EMA state
        prev_ema = ema_state.get(chaser_name)

        # scoring inputs: weights + EMA come only from cfg
        ema_alpha = float((cfg.get("scoring") or {}).get("ema_alpha", 0.2))
        weights_cfg = (cfg.get("scoring") or {}).get("weights") or {}

        if frame == 0:
            if not weights_cfg:
                print("[WARN] scoring.weights missing in cfg; scorer will default to info=1.0")
            else:
                print(f"[DBG] Weights(cfg)={weights_cfg}")

        # fallback: load weights straight from project-root config.json
        if not weights_cfg:
            try:
                # local pathlib alias to avoid shadowing the module-level Path
                import pathlib as _pathlib
                proj_root = cfg.get('project_root')
                root = _pathlib.Path(proj_root) if proj_root else _pathlib.Path(__file__).resolve().parents[1]
                cfg_path = root / 'config.json'
                if cfg_path.exists():
                    with cfg_path.open('r', encoding='utf-8') as f:
                        file_cfg = json.load(f)
                        fb_weights = (file_cfg.get('scoring') or {}).get('weights') or {}
                        if fb_weights:
                            weights_cfg = fb_weights
                            print(f"[WARN] Loaded weights from config.json fallback: {weights_cfg}")
            except Exception as e:
                print(f"[WARN] Failed fallback load of weights: {e}")

        kw = {
            'shadow_class': shadow_type,
            'sun_dir': rso_to_sun_hat,
            'rso_to_cam': rso_to_cam,
            'analytic_obj_frac': float(analytic_obj_frac or 0.0),
            'distance_m': float(distance_m or 0.0),
            'ema_prev': prev_ema,
            'ema_alpha': ema_alpha,
            'weights': weights_cfg,
            # ECI positions in meters, for the earth-occlusion gate
            'cam_pos_eci': chaser_eci_km * 1000.0 if 'chaser_eci_km' in locals() else None,
            'rso_pos_eci': eci_km * 1000.0 if 'eci_km' in locals() else None,
            'earth_center_eci': np.array([0.0, 0.0, 0.0], dtype=float),
            'earth_radius_m': 6371000.0,
            'info_mig': float(mig),
            'debug_once': (frame == 0),
        }

        score_info = compute_viewpoint_score(**kw)

        raw = float(score_info.get('score_raw', 0.0))
        score_smooth = raw if (prev_ema is None) else (ema_alpha * raw + (1.0 - ema_alpha) * prev_ema)
        prev_ema = score_smooth
        frame_scores.append(score_smooth)
        ema_state[chaser_name] = float(score_smooth)

        # record component scalars for summary stats
        comp_info.append(float(score_info.get("info_mig", mig)))
        try:
            comp_vis.append(float(score_info.get("visibility", np.nan)))
        except Exception:
            comp_vis.append(np.nan)
        try:
            comp_sun.append(float(score_info.get("sun_term", np.nan)))
        except Exception:
            comp_sun.append(np.nan)

        # sample-frame score/metric debug
        if frame == 0 or frame == len(times) - 1 or frame % 50 == 0:
            print(f"[DEBUG][Frame {frame}] score_raw={raw:.6f}, score_smooth={float(score_smooth):.6f}, analytic_obj_frac={(analytic_obj_frac if analytic_obj_frac is not None else 'None')}, info_mig={float(mig):.3f}")

        if frame == 0:
            print(f"[DBG] score_raw={raw:.6f}, score_smooth={float(score_smooth):.6f}, info_mig={float(mig):.6f}, vis={float(analytic_obj_frac or 0.0):.6f}")

        orbit_debug_info.append({
            'orbit_type': inspection_orbit,
            'distance_m': delta_x,  # initial offset, not instantaneous distance
            'frame': frame,
            'RSO_ECI_km': np.array(eci_km).tolist() if hasattr(eci_km, 'tolist') else list(eci_km),
            'Chaser_ECI_km': np.array(chaser_eci_km).tolist() if hasattr(chaser_eci_km, 'tolist') else list(chaser_eci_km),
            'Chaser_rel_to_RSO_km': np.array(chaser_eci_km - eci_km).tolist() if hasattr(chaser_eci_km - eci_km, 'tolist') else list(chaser_eci_km - eci_km),
            'Sun_dir': np.array(rso_to_sun_hat).tolist() if hasattr(rso_to_sun_hat, 'tolist') else list(rso_to_sun_hat),
            'Shadow_type': shadow_type,
            'score_raw': raw,
            'score_smooth': score_smooth,
            'Score_details': score_info,
            'info_mig': float(mig),
            'coverage_pct': float(coverage_tracker.coverage_pct()) if coverage_tracker is not None else None,
            'analytic_object_fraction': float(analytic_obj_frac) if analytic_obj_frac is not None else None,
            'visibility': float(score_info.get('visibility', None)),
            'distance_to_RSO_km': float(np.linalg.norm(chaser_eci_km - eci_km))  # instantaneous distance
        })
        debug_append_count += 1

    # pointing error: per-frame boresight offset GT, so downstream work can tell a
    # mis-point apart from a real target motion
    if pointing_error and pointing_error_log and output_path:
        try:
            _pe_root = Path(os.path.dirname(output_path))
            _pe_root.mkdir(parents=True, exist_ok=True)
            with open(_pe_root / "pointing_error.json", "w") as _pef:
                json.dump({"model": pointing_error.as_dict(),
                           "frames": pointing_error_log}, _pef, indent=2)
            print(f"[POINTING] wrote pointing_error.json ({len(pointing_error_log)} frames)")
        except Exception as _pe_err:
            print(f"[POINTING] pointing_error.json write error: {_pe_err}")

    # dual-camera: write quaternions.json at end of frame loop
    if dual_cam_enabled and _dc_quat_log is not None and output_path:
        try:
            _scenario_root = Path(os.path.dirname(output_path))
            _dc_quat_log.write(_scenario_root)
        except Exception as _qe:
            print(f"[dual_camera] quaternions.json write error: {_qe}")

    # rso_cam COCO/YOLO export and chaser_cam restructure both run AFTER the
    # COCO/YOLO block below, so the export can still read chaser_images /
    # chaser_masks / rso_cam/masks at their flat paths.
    if rso_cam_fixed:
        print("[RSO] Attitude summary: camera-fixed (LVLH-locked, stationary w.r.t. cameras) for all frames")
    elif rso_attitude_mode == "tumble":
        q = tumble_q
        total_angle_deg = math.degrees(2.0 * math.acos(max(-1.0, min(1.0, q.w))))
        print(f"[TUMBLE] Summary: final_q=({q.w:.4f}, {q.x:.4f}, {q.y:.4f}, {q.z:.4f}), total_rotation={total_angle_deg:.1f} deg")
    elif rso_attitude_mode == "lvlh":
        print("[RSO] Attitude summary: LVLH nadir-pointing (body Z → Earth) for all frames")
    elif spin_enabled:
        try:
            spin_end_deg = spin_angle_deg + spin_rate_deg_s * float(times[-1] if len(times) else 0.0)
            q = RSO.rotation_quaternion
            z_final_deg = math.degrees(2.0 * math.atan2(q.z, q.w))
            print(f"[SPIN] Summary: start={spin_angle_deg:.3f} deg, expected_end={spin_end_deg:.3f} deg, final_z={z_final_deg:.3f} deg")
        except Exception as e:
            print(f"[SPIN] Summary unavailable: {e}")
    if eclipse_skip_count > 0:
        print(f"[FILTER] Eclipse filter: skipped {eclipse_skip_count}/{len(times)} frames (umbra), rendered {len(times) - eclipse_skip_count}")
    print(f"[ANIMATE_RSO] Orbit {inspection_orbit} @ {delta_x}m: collected {debug_append_count} debug entries")
    GRIDSEARCH_DEBUG.extend(orbit_debug_info)
    print(f"[ANIMATE_RSO] GRIDSEARCH_DEBUG now has {len(GRIDSEARCH_DEBUG)} total entries")

    # orbit-level quality summary, printed right after frame collection so it
    # shows even if later export/plotting raises or returns early
    try:
        if frame_scores:
            orbit_score_mean = float(_finite_mean(frame_scores))
            orbit_score_min = float(_finite_min(frame_scores))
            orbit_score_max = float(_finite_max(frame_scores))
            info_mean = float(_finite_mean(comp_info)) if comp_info else 0.0
            # coverage: union (ever-seen) vs average per-frame
            cov_union = float(coverage_tracker.coverage_pct() if coverage_tracker is not None else 0.0)
            cov_avg = float(np.mean(per_frame_cov)) if per_frame_cov else 0.0

            print("\n==== ORBIT QUALITY SCORE ====")
            print(f"Mean viewpoint score: {orbit_score_mean:.3f}")
            print(f"Min viewpoint score:  {orbit_score_min:.3f}")
            print(f"Max viewpoint score:  {orbit_score_max:.3f}")
            print(f"Mean info (MIG):      {info_mean:.3f}")
            print(f"Coverage pct (union): {cov_union:.3f}")
            print(f"Coverage pct (avg):   {cov_avg:.3f}")
        else:
            print("[WARN] No frame scores collected for orbit quality score.")
    except Exception as e:
        print(f"[WARN] Failed to compute orbit summary: {e}")

    # ======================
    # OCTREE COVERAGE: FREEZE + SAVE/PLOT
    # ======================
    if compute_octree and plot_octree:
        try:
            from viewpoint_scoring import save_octree_coverage_results
        except Exception:
            save_octree_coverage_results = None

        cov_union_summary = float(coverage_tracker.coverage_pct() if coverage_tracker is not None else 0.0)
        cov_avg_summary   = float(np.mean(per_frame_cov)) if per_frame_cov else 0.0

        oct_stats = {
            "coverage_fraction":       cov_union_summary,        # union (ever-seen)
            "coverage_union":          cov_union_summary,
            "coverage_avg_per_frame":  cov_avg_summary,
            "n_poi":                   int(N_POI),
            "hits_per_poi":            hits_per_poi.tolist(),
        }

        # output dir for coverage artefacts (next to renders when available)
        coverage_dir = None
        try:
            if output_path:
                coverage_dir = str((Path(output_path).parent / "coverage").resolve())
            else:
                coverage_dir = str(Path(bpy.path.abspath("//")) / "coverage")
        except Exception:
            coverage_dir = "coverage"

        # BU->m scaling for plotting; the scene unit is fixed, so use it rather than
        # inferring a scale from the first camera's distance (which is delta_x only
        # for COPLANAR, and half of it for NMC)
        bu_to_m = float(SCENE_UNIT_IN_METERS)

        try:
            if save_octree_coverage_results is not None:
                save_octree_coverage_results(
                    covered_mask=union_mask,
                    poi_world=poi_world,
                    stats=oct_stats,
                    dataset_dir=coverage_dir,
                    camera_positions_world=np.asarray(cam_positions_world, dtype=np.float32),
                    bu_to_m=bu_to_m,
                    orbit_type=inspection_orbit
                )
        except Exception as e:
            print(f"[OCTREE][Plot] Failed to save octree coverage results: {e}")

        # one canonical compare line (plotter reads stats['coverage_fraction'])
        try:
            print(f"[OCTREE][Plot] Coverage (union): {oct_stats['coverage_fraction']:.3f}")
            print(f"[OCTREE][Plot] Coverage (avg per frame): {oct_stats['coverage_avg_per_frame']:.3f}")
            print(f"[COVERAGE][COMPARE] Summary(union)={cov_union_summary:.3f} | Plotter(union)={oct_stats['coverage_fraction']:.3f} | Delta={abs(cov_union_summary - oct_stats['coverage_fraction']):.3f}")
        except Exception:
            pass

    # ======================
    # TRANSFORMS EXPORT
    # ======================
    if (export_chaser_transforms or export_object_transforms) and output_path is not None:
        image_files = sorted(glob.glob(os.path.join(output_path, "frame_*.png")))
        if not image_files:
            print("[Export] No images found; exporting poses for all frames without verifying image files.")

        # camera intrinsics (sensor_fit-aware fx/fy, OpenCV pixel-center principal point)
        cam = bpy.data.objects.get(chaser_name)
        scene = bpy.context.scene
        cam_data = cam.data
        _i = blender_camera_intrinsics(cam, scene)
        width, height = _i["w"], _i["h"]
        fx, fy = _i["fl_x"], _i["fl_y"]
        cx, cy = _i["cx"], _i["cy"]
        camera_angle_x, camera_angle_y = _i["camera_angle_x"], _i["camera_angle_y"]

        # shared intrinsics pack
        intr_pack = {
            "camera_angle_x": float(camera_angle_x),
            "fl_x": float(fx),
            "fl_y": float(fy),
            "cx": float(cx),
            "cy": float(cy),
            "w": int(width),
            "h": int(height),
        }

        # output containers per transforms_style / export type
        export_frames = cfg.get("export_transforms_frames", ["camera"])
        if isinstance(export_frames, str):
            export_frames = [s.strip() for s in export_frames.split(",") if s.strip()]
        export_frames = [s.lower() for s in export_frames] if isinstance(export_frames, list) else ["camera"]
        intr_only = bool(cfg.get("intrinsics_only", False))

        # camera transforms
        nerf_data = None
        opencv_data = None
        if export_chaser_transforms and "camera" in export_frames:
            if transforms_style in ("nerf", "both"):
                nerf_data = dict(**intr_pack)
                nerf_data["convention"] = transform_convention(
                    "world", "camera_to_world", CAMERA_AXES_BLENDER)
                nerf_data["frames"] = []
            if transforms_style in ("opencv", "both"):
                K = np.array([[fx, 0.0, cx],
                              [0.0, fy, cy],
                              [0.0, 0.0, 1.0]], dtype=float)
                opencv_data = dict(**intr_pack)
                opencv_data["convention"] = transform_convention(
                    "world", "world_to_camera", CAMERA_AXES_OPENCV)
                opencv_data["K"] = K.tolist()
                opencv_data["frames"] = []

        # world (Blender) and LVLH transforms
        world_data = None
        lvlh_data = None
        obj_world_data = None
        obj_lvlh_data = None
        if "world" in export_frames:
            if export_chaser_transforms:
                world_data = dict(**intr_pack)
                world_data["coordinate_system"] = "world"
                world_data["convention"] = transform_convention(
                    "world", "camera_to_world", CAMERA_AXES_BLENDER)
                world_data["frames"] = []
            if export_object_transforms:
                obj_world_data = {"object_name": RSO_name, "coordinate_system": "world",
                                  "convention": transform_convention("world", "object_to_world"),
                                  "frames": []}
        if "lvlh" in export_frames:
            if export_chaser_transforms:
                lvlh_data = dict(**intr_pack)
                lvlh_data["coordinate_system"] = "lvlh"
                lvlh_data["convention"] = transform_convention(
                    "lvlh", "camera_to_lvlh", CAMERA_AXES_BLENDER)
                lvlh_data["frames"] = []
            if export_object_transforms:
                obj_lvlh_data = {"object_name": RSO_name, "coordinate_system": "lvlh",
                                 "convention": transform_convention("lvlh", "object_to_lvlh"),
                                 "frames": []}
        # body-frame transforms (camera-to-RSO-body, composed from LVLH)
        body_data = None
        if "body" in export_frames and export_chaser_transforms:
            body_data = dict(**intr_pack)
            body_data["coordinate_system"] = "body"
            body_data["convention"] = transform_convention(
                "body", "camera_to_body", CAMERA_AXES_BLENDER)
            body_data["frames"] = []

        # OpenGL (NeRF) T_c2w and OpenCV (R|t) for one frame's camera
        def _poses_for_frame(cam_obj):
            R_w2cv, t_w2cv = matrix_world_to_opencv(cam_obj.matrix_world)
            return matrix_world_to_nerf(cam_obj.matrix_world), R_w2cv, t_w2cv

        # frames to export: from rendered images when present, else full range
        out_dir = os.path.dirname(output_path)
        frames_to_process = []
        if image_files:
            for img_path in image_files:
                frame_str = os.path.splitext(os.path.basename(img_path))[0].split("_")[-1]
                try:
                    frames_to_process.append(int(frame_str))
                except Exception:
                    continue
        else:
            # no chaser images — fall back to HILMI image dirs
            for _hdir in hilmi_folders(config or {}, "images"):
                _hpath = os.path.join(out_dir, _hdir)
                if os.path.isdir(_hpath):
                    for _hf in sorted(os.listdir(_hpath)):
                        if _hf.startswith("frame_") and _hf.endswith(".png"):
                            try:
                                frames_to_process.append(int(_hf.split("_")[-1].split(".")[0]))
                            except Exception:
                                continue
                    if frames_to_process:
                        frames_to_process = sorted(set(frames_to_process))
                        print(f"[Export] Using {len(frames_to_process)} frames from HILMI dir {_hdir}")
                        break
            if not frames_to_process:
                frames_to_process = list(range(total_frames))

        for frame in frames_to_process:
            # set the frame so the camera pose is correct
            scene.frame_set(frame)
            cam = bpy.data.objects.get(chaser_name)
            rso_obj = bpy.data.objects.get(RSO_name)
            T = np.array(cam.matrix_world)
            if T.shape != (4, 4):
                print(f"[Export] Skipping frame {frame}: camera matrix not 4x4, got shape {T.shape}")
                continue
            T_gl, R_cv, t_cv = _poses_for_frame(cam)
            rel_path = f"chaser_images/frame_{frame:05}.png"
            if not intr_only:
                if nerf_data is not None:
                    nerf_data["frames"].append({
                        "file_path": rel_path,
                        "transform_matrix": T_gl.tolist()
                    })
                if opencv_data is not None:
                    opencv_data["frames"].append({
                        "file_path": rel_path,
                        "R": R_cv.tolist(),
                        "t": t_cv.tolist()
                    })

                if world_data is not None:
                    world_data["frames"].append({
                        "file_path": rel_path,
                        "transform_matrix": T.tolist()
                    })
                if obj_world_data is not None and rso_obj is not None:
                    loc, rot, _scl = rso_obj.matrix_world.decompose()
                    R_obj = np.array(rot.to_matrix())
                    t_obj = np.array(loc)
                    T_obj = np.eye(4, dtype=float)
                    T_obj[0:3, 0:3] = R_obj
                    T_obj[0:3, 3] = t_obj
                    obj_world_data["frames"].append({
                        "file_path": rel_path,
                        "transform_matrix": T_obj.tolist()
                    })
                if lvlh_data is not None or obj_lvlh_data is not None or body_data is not None:
                    # LVLH basis in world, on the animation's own timebase
                    if 'times' in locals() and frame < len(times):
                        t = float(times[frame])
                    else:
                        t = frame_time_seconds(cfg, frame)

                    lvlh_to_w = lvlh_to_eci_matrix(orbit_radius_km, omega, t, orbit_inclination)

                    R_w2lvlh = lvlh_to_w.T
                    R_c2w = T[0:3, 0:3]
                    C_w = T[0:3, 3]
                    R_c2lvlh = R_w2lvlh @ R_c2w
                    C_lvlh = R_w2lvlh @ C_w
                    T_c2lvlh = np.eye(4, dtype=float)
                    T_c2lvlh[0:3, 0:3] = R_c2lvlh
                    T_c2lvlh[0:3, 3] = C_lvlh
                    if lvlh_data is not None:
                        lvlh_data["frames"].append({
                            "file_path": rel_path,
                            "transform_matrix": T_c2lvlh.tolist()
                        })
                    if obj_lvlh_data is not None and rso_obj is not None:
                        loc_o, rot_o, _scl_o = rso_obj.matrix_world.decompose()
                        R_o2w = np.array(rot_o.to_matrix())
                        C_ow = np.array(loc_o)
                        R_o2lvlh = R_w2lvlh @ R_o2w
                        C_olvlh = R_w2lvlh @ C_ow
                        T_o2lvlh = np.eye(4, dtype=float)
                        T_o2lvlh[0:3, 0:3] = R_o2lvlh
                        T_o2lvlh[0:3, 3] = C_olvlh
                        obj_lvlh_data["frames"].append({
                            "file_path": rel_path,
                            "transform_matrix": T_o2lvlh.tolist()
                        })
                    # body-frame: compose RSO LVLH rotation into the chaser
                    # LVLH transform -> camera-to-body
                    if body_data is not None and rso_obj is not None:
                        _lo, _ro, _so = rso_obj.matrix_world.decompose()
                        _R_rso_l = R_w2lvlh @ np.array(_ro.to_matrix())
                        R_c2b = _R_rso_l.T @ R_c2lvlh
                        C_b = _R_rso_l.T @ C_lvlh
                        T_c2b = np.eye(4, dtype=float)
                        T_c2b[0:3, 0:3] = R_c2b
                        T_c2b[0:3, 3] = C_b
                        body_data["frames"].append({
                            "file_path": rel_path,
                            "transform_matrix": T_c2b.tolist()
                        })

        out_dir = os.path.dirname(output_path)
        try:
            os.makedirs(out_dir, exist_ok=True)
        except Exception:
            pass
        if nerf_data is not None:
            nerf_path = os.path.join(out_dir, "transforms_nerf.json")
            with open(nerf_path, "w") as f:
                json.dump(nerf_data, f, indent=2)
            print(f"[Export] Saved NeRF/3DGS transforms to {nerf_path}")
        if opencv_data is not None:
            cv_path = os.path.join(out_dir, "transforms_opencv.json")
            with open(cv_path, "w") as f:
                json.dump(opencv_data, f, indent=2)
            print(f"[Export] Saved OpenCV/COLMAP transforms to {cv_path}")
        if world_data is not None and not intr_only:
            world_path = os.path.join(out_dir, "transforms_world.json")
            with open(world_path, "w") as f:
                json.dump(world_data, f, indent=2)
            print(f"[Export] Saved world transforms to {world_path}")
        if obj_world_data is not None and not intr_only:
            obj_world_path = os.path.join(out_dir, "object_transforms_world.json")
            with open(obj_world_path, "w") as f:
                json.dump(obj_world_data, f, indent=2)
            print(f"[Export] Saved object world transforms to {obj_world_path}")
        if lvlh_data is not None and not intr_only:
            lvlh_path = os.path.join(out_dir, "transforms_lvlh.json")
            with open(lvlh_path, "w") as f:
                json.dump(lvlh_data, f, indent=2)
            print(f"[Export] Saved LVLH transforms to {lvlh_path}")
        if obj_lvlh_data is not None and not intr_only:
            obj_lvlh_path = os.path.join(out_dir, "object_transforms_lvlh.json")
            with open(obj_lvlh_path, "w") as f:
                json.dump(obj_lvlh_data, f, indent=2)
            print(f"[Export] Saved object LVLH transforms to {obj_lvlh_path}")
        if body_data is not None and not intr_only:
            body_path = os.path.join(out_dir, "transforms_body.json")
            with open(body_path, "w") as f:
                json.dump(body_data, f, indent=2)
            print(f"[Export] Saved body-frame transforms to {body_path}")

        # HILMI camera transforms
        _hilmi_tf_cfg = (config or {}).get('hilmi_cameras', {})
        if _hilmi_tf_cfg.get('export', False):
            _hilmi_cams = {c["name"]: (f"hilmi_{c['slug']}_images", f"hilmi_{c['slug']}_transforms")
                           for c in hilmi_rig(config or {})}
            for h_cam_name, (h_img_dir, h_tf_dir) in _hilmi_cams.items():
                h_cam = bpy.data.objects.get(h_cam_name)
                if h_cam is None:
                    continue
                # intrinsics from this HILMI camera's own data
                _hi = blender_camera_intrinsics(h_cam, scene)
                h_fx, h_fy = _hi["fl_x"], _hi["fl_y"]
                h_cx, h_cy = _hi["cx"], _hi["cy"]
                h_intr = {
                    "camera_angle_x": float(_hi["camera_angle_x"]),
                    "fl_x": float(h_fx), "fl_y": float(h_fy),
                    "cx": float(h_cx), "cy": float(h_cy),
                    "w": int(_hi["w"]), "h": int(_hi["h"]),
                }
                h_K = _hi["K"]
                h_out = os.path.join(out_dir, h_tf_dir)
                os.makedirs(h_out, exist_ok=True)
                h_nerf = None
                h_opencv = None
                h_world = None
                h_lvlh = None
                if "camera" in export_frames:
                    if transforms_style in ("nerf", "both"):
                        h_nerf = dict(**h_intr, frames=[],
                                      convention=transform_convention("world", "camera_to_world",
                                                                      CAMERA_AXES_BLENDER))
                    if transforms_style in ("opencv", "both"):
                        h_opencv = dict(**h_intr, K=h_K.tolist(), frames=[],
                                        convention=transform_convention("world", "world_to_camera",
                                                                        CAMERA_AXES_OPENCV))
                if "world" in export_frames:
                    h_world = dict(**h_intr, coordinate_system="world", frames=[],
                                   convention=transform_convention("world", "camera_to_world",
                                                                   CAMERA_AXES_BLENDER))
                if "lvlh" in export_frames:
                    h_lvlh = dict(**h_intr, coordinate_system="lvlh", frames=[],
                                  convention=transform_convention("lvlh", "camera_to_lvlh",
                                                                  CAMERA_AXES_BLENDER))
                h_body = None
                if "body" in export_frames:
                    h_body = dict(**h_intr, coordinate_system="body", frames=[],
                                  convention=transform_convention("body", "camera_to_body",
                                                                  CAMERA_AXES_BLENDER))
                for frame in frames_to_process:
                    scene.frame_set(frame)
                    T_h = np.array(h_cam.matrix_world)
                    if T_h.shape != (4, 4):
                        continue
                    T_gl_h, R_cv_h, t_cv_h = _poses_for_frame(h_cam)
                    rel_path = f"{h_img_dir}/frame_{frame:05}.png"
                    if not intr_only:
                        if h_nerf is not None:
                            h_nerf["frames"].append({"file_path": rel_path, "transform_matrix": T_gl_h.tolist()})
                        if h_opencv is not None:
                            h_opencv["frames"].append({"file_path": rel_path, "R": R_cv_h.tolist(), "t": t_cv_h.tolist()})
                        if h_world is not None:
                            h_world["frames"].append({"file_path": rel_path, "transform_matrix": T_h.tolist()})
                        if h_lvlh is not None or h_body is not None:
                            if 'times' in locals() and frame < len(times):
                                _t = float(times[frame])
                            else:
                                _t = frame_time_seconds(cfg, frame)
                            _lvlh_w = lvlh_to_eci_matrix(orbit_radius_km, omega, _t, orbit_inclination)
                            _Rw2l = _lvlh_w.T
                            _Rc2l = _Rw2l @ T_h[0:3, 0:3]
                            _Cl = _Rw2l @ T_h[0:3, 3]
                            _Tc2l = np.eye(4, dtype=float)
                            _Tc2l[0:3, 0:3] = _Rc2l
                            _Tc2l[0:3, 3] = _Cl
                            if h_lvlh is not None:
                                h_lvlh["frames"].append({"file_path": rel_path, "transform_matrix": _Tc2l.tolist()})
                            if h_body is not None:
                                _lo_h, _ro_h, _so_h = RSO.matrix_world.decompose()
                                _R_rso_l_h = _Rw2l @ np.array(_ro_h.to_matrix())
                                R_c2b_h = _R_rso_l_h.T @ _Rc2l
                                C_b_h = _R_rso_l_h.T @ _Cl
                                T_c2b_h = np.eye(4, dtype=float)
                                T_c2b_h[0:3, 0:3] = R_c2b_h
                                T_c2b_h[0:3, 3] = C_b_h
                                h_body["frames"].append({"file_path": rel_path, "transform_matrix": T_c2b_h.tolist()})
                if h_nerf is not None:
                    with open(os.path.join(h_out, "transforms_nerf.json"), "w") as f:
                        json.dump(h_nerf, f, indent=2)
                if h_opencv is not None:
                    with open(os.path.join(h_out, "transforms_opencv.json"), "w") as f:
                        json.dump(h_opencv, f, indent=2)
                if h_world is not None and not intr_only:
                    with open(os.path.join(h_out, "transforms_world.json"), "w") as f:
                        json.dump(h_world, f, indent=2)
                if h_lvlh is not None and not intr_only:
                    with open(os.path.join(h_out, "transforms_lvlh.json"), "w") as f:
                        json.dump(h_lvlh, f, indent=2)
                if h_body is not None and not intr_only:
                    with open(os.path.join(h_out, "transforms_body.json"), "w") as f:
                        json.dump(h_body, f, indent=2)
                write_camera_intrinsics(h_out, h_cam_name)
                print(f"[Export] Saved HILMI {h_cam_name} transforms to {h_out}")

    if plot_orbit:
        chaser_count = len(chaser_eci_list) if 'chaser_eci_list' in locals() else 0
        print(f"[PLOT] plot_orbit={plot_orbit} chaser_eci_count={chaser_count} plot_path={plot_path}")
        if chaser_count > 0:
            # first-frame Earth->Sun direction drives the shadow-cone plot
            if sun_directions is not None:
                earth_to_sun_for_plot = np.array(sun_directions[0][1])
            else:
                earth_to_sun_for_plot = np.array([1,0,0])

            try:
                plot_target = plot_path or "orbit_plot.png"
                plot_dir = os.path.dirname(plot_target)
                if plot_dir:
                    os.makedirs(plot_dir, exist_ok=True)
            except Exception as e:
                print(f"[PLOT] Warning creating plot dir: {e}")

            plot_orbit_3d_and_lvlh_2d(
                chaser_eci_list,
                chaser_lvlh_list,
                shadow_type_list,
                earth_to_sun_for_plot,
                output_path=plot_target,
                scale=10
            )
        else:
            print("[PLOT] No chaser positions collected; skipping plot save")
        
    # ======================
    # ORBIT-LEVEL METRICS / RETURN
    # ======================
    if frame_scores:
        orbit_score_mean = float(_finite_mean(frame_scores))
        orbit_score_min = float(_finite_min(frame_scores))
        orbit_score_max = float(_finite_max(frame_scores))

        info_mean = float(_finite_mean(comp_info)) if comp_info else 0.0
        final_coverage = float(coverage_tracker.coverage_pct() if coverage_tracker is not None else np.nan)

        def _mean_or_zero(x):
            return _finite_mean(x)

        component_means = {
            "visibility_mean": _mean_or_zero(comp_vis),
            "info_mig_mean":   info_mean,
            "shadow_mean":     _mean_or_zero(comp_shadow),
            "sun_term_mean":   _mean_or_zero(comp_sun),
            "coverage_pct":    final_coverage,
        }

        # canonical octree coverage payload for the downstream plotter
        if compute_octree:
            try:
                cov_union_summary = float(final_coverage)
                cov_avg_summary = float(np.mean(per_frame_cov)) if per_frame_cov else 0.0
                covered_mask = (hits_per_poi > 0).astype(np.bool_)
                bu_to_m = float(SCENE_UNIT_IN_METERS)

                oct_stats = {
                    'coverage_fraction': cov_union_summary,
                    'coverage_union': cov_union_summary,
                    'coverage_avg_per_frame': cov_avg_summary,
                    'hits_per_poi': hits_per_poi.tolist(),
                    'n_poi': int(N_POI),
                    'orbit_type': inspection_orbit if 'inspection_orbit' in locals() else None,
                }
                octree_coverage_payload = {
                    'covered_mask': covered_mask,
                    'poi_world': poi_world,
                    'stats': oct_stats,
                    'camera_positions_world': np.asarray(cam_positions_world, dtype=np.float32),
                    'bu_to_m': bu_to_m,
                }
            except Exception:
                octree_coverage_payload = None
        else:
            octree_coverage_payload = None

        # finalize the trailing sequence segment
        try:
            if 'sequence_segments' in locals() and current_seq_start is not None:
                sequence_segments.append({
                    "start_frame": int(current_seq_start),
                    "end_frame": int(current_seq_end if current_seq_end is not None else current_seq_start),
                    "frame_count": int(current_seq_count),
                })
        except Exception:
            pass

        ret = {
            'mean_score': orbit_score_mean,
            'min_score': orbit_score_min,
            'max_score': orbit_score_max,
            'mean_info_mig': info_mean,
            'coverage_pct': final_coverage,
            'component_means': component_means,
            'octree_coverage_payload': octree_coverage_payload,
            'sequence_segments': sequence_segments if 'sequence_segments' in locals() else [],
        }

        # optional COCO / YOLO annotation export
        if label_enable and bool(label_cfg.get("export_coco", False)) and output_path:
            try:
                scenario_root = Path(output_path).parent
                labels_path = _resolve_repo_path(labels_json)
                if not labels_path or not os.path.exists(labels_path):
                    print(f"[LABEL] WARNING: labels_json missing; skipping COCO export: {labels_path}")
                else:
                    coco_script = (Path(__file__).resolve().parents[1] / "labeling_tools" / "masks_to_coco.py").resolve()
                    yolo_script = (Path(__file__).resolve().parents[1] / "labeling_tools" / "coco_to_yolo_grouped.py").resolve()
                    import subprocess as _sp
                    # per-camera annotation export
                    _ann_cameras = []
                    # in rso_cam_masks_only mode the main sweep already wrote the
                    # chaser_cam annotations, so skip them
                    _redo_only = bool((cfg or {}).get("rso_cam_masks_only", False)) or os.environ.get("DTE_RSO_CAM_MASKS_ONLY", "0") == "1"
                    if render_chaser and not _redo_only:
                        _ann_cameras.append(
                            (Path(output_path), scenario_root / mask_dirname, scenario_root / "chaser_annotations", "chaser"),
                        )
                    # dual-camera: rso_cam annotations (same multi-class labels JSON)
                    if dual_cam_enabled:
                        _rso_img = scenario_root / "rso_cam" / "images"
                        _rso_mask = scenario_root / "rso_cam" / "masks"
                        _rso_ann = scenario_root / "rso_cam" / "annotations"
                        if _rso_mask.exists():
                            _ann_cameras.append((_rso_img, _rso_mask, _rso_ann, "rso_cam"))
                    _hilmi_ann_cfg = (config or {}).get('hilmi_cameras', {})
                    if _hilmi_ann_cfg.get('render', False):
                        for _hkey, _himg, _hmask, _hann in [
                            (f"hilmi_{c['slug']}", f"hilmi_{c['slug']}_images", f"hilmi_{c['slug']}_masks", f"hilmi_{c['slug']}_annotations")
                            for c in hilmi_rig(config or {})
                        ]:
                            _ann_cameras.append(
                                (scenario_root / _himg, scenario_root / _hmask, scenario_root / _hann, _hkey)
                            )
                    for _a_img_dir, _a_mask_dir, _a_ann_dir, _a_label in _ann_cameras:
                        if not _a_mask_dir.exists():
                            print(f"[LABEL] {_a_label}: masks dir missing, skipping: {_a_mask_dir}")
                            continue
                        _a_ann_dir.mkdir(parents=True, exist_ok=True)
                        coco_out = _a_ann_dir / "annotations_coco.json"
                        cmd = [
                            sys.executable, str(coco_script),
                            "--mask_dir", str(_a_mask_dir),
                            "--rgb_dir", str(_a_img_dir),
                            "--labels", str(labels_path),
                            "--out", str(coco_out),
                            "--fps", str(float(cfg.get("framerate", 1))) if isinstance(cfg, dict) else "1.0",
                            "--video_name", scenario_root.name,
                            "--compressed_rle",
                        ]
                        _whole_obj_cfg = label_cfg.get("whole_object_label", {}) or {}
                        if bool(_whole_obj_cfg.get("enable", False)):
                            _wo_name = _whole_obj_cfg.get("name") or RSO_name
                            _wo_super = _whole_obj_cfg.get("supercategory", "object")
                            cmd += [
                                "--whole_object_name", str(_wo_name),
                                "--whole_object_supercategory", str(_wo_super),
                            ]
                        print(f"[LABEL] {_a_label} COCO export: {' '.join(cmd)}")
                        try:
                            _sp.run(cmd, check=False)
                        except Exception:
                            os.system(" ".join([f'\"{c}\"' if ' ' in c else c for c in cmd]))
                        if bool(label_cfg.get("export_yolo_grouped", False)):
                            # coco_to_yolo_grouped uses seq_dir/rgb_dirname, where
                            # rgb_dirname is the basename of images-dir. rso_cam
                            # images live at scenario/rso_cam/images, so seq_dir
                            # must be scenario/rso_cam, not scenario root
                            _yolo_root = (scenario_root / "rso_cam") if _a_label == "rso_cam" else scenario_root
                            cmd2 = [
                                sys.executable, str(yolo_script),
                                "--root", str(_yolo_root),
                                "--coco", str(coco_out),
                                "--images-dir", str(_a_img_dir),
                                "--output-dir", str(_a_ann_dir),
                                "--class-set", str(label_cfg.get("class_set", "fused")),
                            ]
                            print(f"[LABEL] {_a_label} YOLO export: {' '.join(cmd2)}")
                            try:
                                _sp.run(cmd2, check=False)
                            except Exception:
                                os.system(" ".join([f'\"{c}\"' if ' ' in c else c for c in cmd2]))
            except Exception as e:
                print(f"[LABEL] WARNING: annotation export failed: {e}")

        # dual-camera: fold chaser_* dirs into chaser_cam/ for symmetry. Runs
        # after COCO/YOLO export so it can still read chaser_images / chaser_masks
        # at flat paths. Skipped in rso_cam_masks_only mode (already restructured).
        _redo_only_final = bool((cfg or {}).get("rso_cam_masks_only", False)) or os.environ.get("DTE_RSO_CAM_MASKS_ONLY", "0") == "1"
        if dual_cam_enabled and output_path and not _redo_only_final:
            try:
                import shutil as _sh
                _scenario_root = Path(output_path).parent
                _cc = _scenario_root / "chaser_cam"
                _cc.mkdir(exist_ok=True)
                for _old, _new in [
                    ("chaser_images", "images"),
                    ("chaser_depth", "depth"),
                    ("chaser_masks", "masks"),
                    ("chaser_annotations", "annotations"),
                ]:
                    _src = _scenario_root / _old
                    _dst = _cc / _new
                    if _src.exists() and not _dst.exists():
                        _sh.move(str(_src), str(_dst))
                        print(f"[dual_camera] moved {_old} -> chaser_cam/{_new}")
            except Exception as _re:
                print(f"[dual_camera] chaser_cam restructure error: {_re}")

        return ret
    else:
        # no frame_scores (e.g. rso_cam_masks_only redo). Still run the post-loop
        # COCO export + folder restructure for the rso_cam masks, since the
        # if-branch above is normally the only place those fire.
        _redo_only_post = bool((config or {}).get("rso_cam_masks_only", False)) or os.environ.get("DTE_RSO_CAM_MASKS_ONLY", "0") == "1"
        if _redo_only_post and output_path and label_enable and bool(label_cfg.get("export_coco", False)):
            try:
                scenario_root = Path(output_path).parent
                labels_path = _resolve_repo_path(labels_json) if labels_json else None
                if labels_path and os.path.exists(labels_path) and dual_cam_enabled:
                    coco_script = (Path(__file__).resolve().parents[1] / "labeling_tools" / "masks_to_coco.py").resolve()
                    yolo_script = (Path(__file__).resolve().parents[1] / "labeling_tools" / "coco_to_yolo_grouped.py").resolve()
                    _rso_img = scenario_root / "rso_cam" / "images"
                    _rso_mask = scenario_root / "rso_cam" / "masks"
                    _rso_ann = scenario_root / "rso_cam" / "annotations"
                    if _rso_mask.exists():
                        # drop legacy single-class coco.json + yolo/ from a prior
                        # incomplete redo so the new multi-class output is canonical
                        for legacy in [_rso_ann / "coco.json"]:
                            if legacy.exists():
                                try: legacy.unlink()
                                except Exception: pass
                        legacy_yolo = _rso_ann / "yolo"
                        if legacy_yolo.is_dir():
                            try:
                                import shutil as _sh0
                                _sh0.rmtree(legacy_yolo)
                            except Exception:
                                pass
                        _rso_ann.mkdir(parents=True, exist_ok=True)
                        coco_out = _rso_ann / "annotations_coco.json"
                        import subprocess as _sp
                        cmd = [
                            sys.executable, str(coco_script),
                            "--mask_dir", str(_rso_mask),
                            "--rgb_dir", str(_rso_img),
                            "--labels", str(labels_path),
                            "--out", str(coco_out),
                            "--fps", str(float(cfg.get("framerate", 1))) if isinstance(cfg, dict) else "1.0",
                            "--video_name", scenario_root.name,
                            "--compressed_rle",
                        ]
                        _whole_obj_cfg = label_cfg.get("whole_object_label", {}) or {}
                        if bool(_whole_obj_cfg.get("enable", False)):
                            _wo_name = _whole_obj_cfg.get("name") or RSO_name
                            _wo_super = _whole_obj_cfg.get("supercategory", "object")
                            cmd += ["--whole_object_name", str(_wo_name),
                                    "--whole_object_supercategory", str(_wo_super)]
                        print(f"[LABEL] rso_cam COCO export (redo): {' '.join(cmd)}")
                        try:
                            _sp.run(cmd, check=False)
                        except Exception as _e1:
                            print(f"[LABEL] rso_cam COCO subprocess failed: {_e1}")
                        if bool(label_cfg.get("export_yolo_grouped", False)):
                            cmd2 = [
                                sys.executable, str(yolo_script),
                                # --root must be scenario_root/rso_cam: the script
                                # does seq_dir/rgb_dirname and rgb_dirname is the
                                # basename of --images-dir
                                "--root", str(scenario_root / "rso_cam"),
                                "--coco", str(coco_out),
                                "--images-dir", str(_rso_img),
                                "--output-dir", str(_rso_ann),
                                "--class-set", str(label_cfg.get("class_set", "fused")),
                            ]
                            print(f"[LABEL] rso_cam YOLO export (redo): {' '.join(cmd2)}")
                            try:
                                _sp.run(cmd2, check=False)
                            except Exception as _e2:
                                print(f"[LABEL] rso_cam YOLO subprocess failed: {_e2}")
            except Exception as _e:
                print(f"[LABEL] rso_cam redo annotation export error: {_e}")

        # empty payload when no frames were collected
        if compute_octree:
            try:
                covered_mask = (hits_per_poi > 0).astype(np.bool_)
                oct_stats = {
                    'coverage_fraction': 0.0,
                    'coverage_union': 0.0,
                    'coverage_avg_per_frame': 0.0,
                    'hits_per_poi': hits_per_poi.tolist() if 'hits_per_poi' in locals() else [],
                    'n_poi': int(N_POI) if 'N_POI' in locals() else 0,
                    'orbit_type': inspection_orbit if 'inspection_orbit' in locals() else None,
                }
                octree_coverage_payload = {
                    'covered_mask': covered_mask,
                    'poi_world': poi_world if 'poi_world' in locals() else np.zeros((0,3), dtype=np.float32),
                    'stats': oct_stats,
                    'camera_positions_world': np.asarray(cam_positions_world, dtype=np.float32) if 'cam_positions_world' in locals() else np.zeros((0,3), dtype=np.float32),
                    'bu_to_m': 1.0,
                }
            except Exception:
                octree_coverage_payload = None
        else:
            octree_coverage_payload = None

        return {
            'mean_score': None,
            'min_score': None,
            'max_score': None,
            'mean_info_mig': 0.0,
            'coverage_pct': 0.0,
            'octree_coverage_payload': octree_coverage_payload,
            'sequence_segments': sequence_segments if 'sequence_segments' in locals() else [],
        }

