"""DTE utilities: unit conversions (BU <-> m/km), orbital helpers, scenario-folder
naming, ephemeris/scene teardown, and Hipparcos star loading."""

import bpy
import os
import math
import numpy as np

# ======================
# SCENE CONSTANTS
# ======================
# Blender units: 1 BU = 10 km (for space scale simulation)
SCENE_UNIT_IN_METERS = 10000

# Orbit model and its constants live in orbit_utils, which is Blender-free; they are
# re-exported here because most modules take their orbital helpers from utils.
from orbit_utils import EARTH_RADIUS_KM, MU, get_rso_eci_km  # noqa: E402,F401
from orbit_utils import MEAN_SUN_DISTANCE_KM, SUN_RADIUS_KM, EARTH_ROTATION_RATE_RAD_S  # noqa: E402,F401

# Solar constants
BASE_SOLAR_ENERGY = 3.1416        # Baseline solar irradiance for Blender lighting

# ======================
# UNIT CONVERSION HELPERS
# ======================
def meters_to_BU(m):
    """Convert meters to Blender units (1 BU = 10 km)"""
    return m / SCENE_UNIT_IN_METERS

def BU_to_meters(bu):
    """Convert Blender units to meters"""
    return bu * SCENE_UNIT_IN_METERS

def km_to_BU(km):
    """Convert kilometers to Blender units"""
    return (km * 1000) / SCENE_UNIT_IN_METERS

def BU_to_km(bu):
    """Convert Blender units to kilometers"""
    return (bu * SCENE_UNIT_IN_METERS) / 1000

def to_scene_units_km(vec_km):
    """Convert vector in km to scene units"""
    return [km_to_BU(x) for x in vec_km]

def to_scene_units_m(vec_m):
    """Convert vector in meters to scene units"""
    return [meters_to_BU(x) for x in vec_m]

# ======================
# BLENDER DATA BLOCK DIAGNOSTICS
# ======================
def print_blender_data_block_counts(tag=None):
    """
    Print the counts of key Blender data blocks for memory leak diagnostics.
    Call this per frame or per combination to monitor for leaks.
    """
    import bpy
    print("\n=== Blender Data Block Counts{} ===".format(f" ({tag})" if tag else ""))
    print(f"Objects:     {len(bpy.data.objects)}")
    print(f"Meshes:      {len(bpy.data.meshes)}")
    print(f"Materials:   {len(bpy.data.materials)}")
    print(f"Images:      {len(bpy.data.images)}")
    print(f"NodeGroups:  {len(bpy.data.node_groups)}")
    print(f"Scenes:      {len(bpy.data.scenes)}")
    print(f"Collections: {len(bpy.data.collections)}")

# ======================
# MATH HELPERS
# ======================

def rotation_matrix_from_vectors(vec1, vec2):
    """
    Calculate rotation matrix to align vec1 with vec2.
    
    Args:
        vec1: First vector (numpy array)
        vec2: Second vector (numpy array)
    
    Returns:
        3x3 rotation matrix
    """
    a = vec1 / np.linalg.norm(vec1)
    b = vec2 / np.linalg.norm(vec2)
    v = np.cross(a, b)
    c = np.dot(a, b)
    if np.isclose(c, -1.0):
        return -np.eye(3)
    s = np.linalg.norm(v)
    kmat = np.array([[0, -v[2], v[1]],
                     [v[2], 0, -v[0]],
                     [-v[1], v[0], 0]])
    R = np.eye(3) + kmat + kmat @ kmat * ((1 - c) / (s**2 + 1e-9))
    return R

# ======================
# ORBITAL MECHANICS
# ======================
def get_orbit_duration(orbit_radius_km, orbit_multiplier=1, inspection_orbit=None, vbar_long_span=True):
    """
    Calculate total simulation time for the orbit.
    
    Args:
        orbit_radius_km: Orbital radius in kilometers
        orbit_multiplier: Number of orbital periods to simulate
        inspection_orbit: Type of inspection orbit ("VBAR", etc.)
        vbar_long_span: If True, VBAR orbits return 4π/omega (twice the period)
    
    Returns:
        Total simulation time in seconds
    """
    omega = np.sqrt(MU / orbit_radius_km**3)  # Angular velocity from Kepler's laws
    if inspection_orbit == 'VBAR' and vbar_long_span:
        return 4 * np.pi / omega  # Two periods for extended VBAR
    return orbit_multiplier * 2 * np.pi / omega  # One period


def compute_total_frames(
    orbit_radius_km: float,
    orbit_multiplier: int,
    inspection_orbit: str,
    vbar_long_span: bool,
    frames: int,
    framerate: float,
) -> tuple[int, float]:
    """
    Returns (total_frames, seconds_total). If frames == -1, uses framerate*orbit_duration, else uses frames.

    Args:
        orbit_radius_km: Orbital radius in kilometers
        orbit_multiplier: Number of orbital periods to simulate
        inspection_orbit: Orbit pattern string (e.g. 'VBAR')
        vbar_long_span: Whether to use extended VBAR duration
        frames: If -1 (or None) compute from framerate*duration, otherwise use this value
        framerate: Frames per second used to compute total when frames == -1

    Returns:
        (total_frames, seconds_total)
    """
    seconds_total = get_orbit_duration(
        orbit_radius_km=orbit_radius_km,
        orbit_multiplier=orbit_multiplier,
        inspection_orbit=inspection_orbit,
        vbar_long_span=vbar_long_span,
    )
    if frames is None or int(frames) == -1:
        total_frames = int(max(1, round(float(framerate) * seconds_total)))
    else:
        total_frames = int(max(1, frames))
    return total_frames, seconds_total

def _skyfield_time(when, offset_s=0.0, _cache={}):
    """Skyfield Time for a "YYYY-MM-DD HH:MM:SS" string, a datetime or a (y, m, d, H, M, S)
    sequence, plus offset_s seconds."""
    from skyfield.api import load as _sf_load
    ts = _cache.get("ts")
    if ts is None:
        ts = _cache["ts"] = _sf_load.timescale()
    if isinstance(when, str):
        ymd = [int(v) for v in when.split(" ")[0].split("-")]
        hms = [float(v) for v in when.split(" ")[1].split(":")]
        t = ts.utc(*ymd, *hms)
    elif isinstance(when, (list, tuple)):
        t = ts.utc(*when)
    else:
        t = ts.utc(when.year, when.month, when.day, when.hour, when.minute,
                   when.second + when.microsecond / 1e6)
    return t + float(offset_s) / 86400.0


def continuous_quaternion(q, prev):
    """q (w, x, y, z), sign-flipped if needed to lie in prev's hemisphere. q and -q are
    the same rotation, but keyframes are interpolated per component, so consecutive keys
    of opposite sign pass through a near-zero quaternion between frames."""
    if prev is not None and sum(a * b for a, b in zip(q, prev)) < 0.0:
        return tuple(-c for c in q)
    return tuple(q)


def earth_rotation_quaternion(when, offset_s=0.0):
    """The Earth's orientation as (w, x, y, z): its body frame (ITRS: +X through Greenwich,
    +Z the pole) to the scene's ICRF axes, with precession, nutation and polar-axis
    rotation (Skyfield). A plain GMST spin about the J2000 pole misplaces the ground by up
    to ~35 km (precession since 2000). `when` as in gmst_rad, plus offset_s seconds."""
    import mathutils
    from skyfield.framelib import itrs
    R = itrs.rotation_at(_skyfield_time(when, offset_s)).T
    q = mathutils.Matrix(R.tolist()).to_quaternion()
    return (q.w, q.x, q.y, q.z)


def gmst_rad(when, _cache={}):
    """Greenwich Mean Sidereal Time in radians for a UTC time.

    when is a "YYYY-MM-DD HH:MM:SS" string, a datetime, or a (year, month, day, hour,
    minute, second) sequence with a possibly fractional second. This is the angle the
    Earth mesh is rotated about Z so the sub-point geography matches the epoch; the
    inspection animation, the ephemeris mode and Validation/render_epic_match.py all
    take it from here, each with its own time source.
    """
    from skyfield.api import load as _sf_load
    ts = _cache.get("ts")
    if ts is None:
        ts = _cache["ts"] = _sf_load.timescale()
    if isinstance(when, str):
        date_ymd = [int(v) for v in when.split(" ")[0].split("-")]
        date_hms = [float(v) for v in when.split(" ")[1].split(":")]
        t = ts.utc(*date_ymd, *date_hms)
    elif isinstance(when, (list, tuple)):
        t = ts.utc(*when)
    else:
        t = ts.utc(when.year, when.month, when.day, when.hour, when.minute,
                   when.second + when.microsecond / 1e6)
    return math.radians(t.gmst * 15.0)


def timebase_seconds(seconds_total, total_frames):
    """Time (s) of every frame of a run; frame k is at times[k].

    The interval is seconds_total/total_frames, so with the frame count derived from
    the frame rate a frame lands every 1/framerate seconds and a full-period run ends
    one interval short of repeating its first orbital position. Every animated body
    reads this, so the Sun, Moon, Earth and RSO agree on what time a frame is.
    """
    return np.linspace(0.0, float(seconds_total), int(total_frames), endpoint=False)


def frame_time_seconds(cfg, frame):
    """Time (s) of one frame of a run config, on the same timebase as the animation."""
    framerate = float(cfg.get("framerate", 1) or 1)
    try:
        total_frames, seconds_total = compute_total_frames(
            orbit_radius_km=float(cfg["orbit_radius_km"]),
            orbit_multiplier=int(cfg.get("orbit_multiplier", 1)),
            inspection_orbit=cfg.get("inspection_orbit", "COPLANAR"),
            vbar_long_span=bool(cfg.get("vbar_long_span", True)),
            frames=int(cfg.get("frames", -1)),
            framerate=framerate,
        )
    except Exception:
        return float(frame) / framerate
    if total_frames < 1:
        return 0.0
    return float(frame) * float(seconds_total) / total_frames


def get_orbit_type_str(orbit_radius_km):
    """
    Classify orbit type based on altitude for output naming.
    
    Args:
        orbit_radius_km: Orbital radius in kilometers
    
    Returns:
        String describing orbit type ("LEO", "MEO", "GEO")
    """
    if orbit_radius_km < EARTH_RADIUS_KM + 2000:
        return "LEO"
    elif orbit_radius_km < EARTH_RADIUS_KM + 35786:
        return "MEO"
    else:
        return "GEO"

# ======================
# FILE SYSTEM HELPERS
# ======================
def build_scenario_folder(RSO_name, orbit_radius_km, inspection_orbit, delta_x, base_output_folder, create=True, cfg=None):
    """
    Create organized folder structure for different simulation scenarios.

    Args:
        RSO_name: Name of the resident space object
        orbit_radius_km: Orbital radius in kilometers
        inspection_orbit: Type of inspection orbit
        delta_x: Inspection distance in meters
        base_output_folder: Base directory for output
        create: Whether to create the directory (default True)
        cfg: Full config dict; when provided, extra tags are appended
             (attitude mode, eclipse filter, BRDF, etc.)

    Returns:
        Path to the created scenario folder
    """
    orbit_type_str = get_orbit_type_str(orbit_radius_km)
    parts = [RSO_name, orbit_type_str, inspection_orbit, f"dx{delta_x:.2f}"]
    if cfg is not None:
        # Attitude mode (append "fixed" when rso_cam_fixed counter-rotates the RSO)
        att = str(cfg.get("rso_attitude_mode", "lvlh")).lower().strip()
        if cfg.get("rso_cam_fixed", False):
            att += "fixed"
        if att == "tumble":
            max_rate = max(
                abs(float(cfg.get("rso_tumble_rate_x_deg_min", 0) or 0)),
                abs(float(cfg.get("rso_tumble_rate_y_deg_min", 0) or 0)),
                abs(float(cfg.get("rso_tumble_rate_z_deg_min", 0) or 0)),
            )
            if max_rate > 0:
                att += f"{max_rate:g}"
        elif att == "yaw_only":
            yaw_rate = abs(float(cfg.get("rso_yaw_rate_deg_min", 0) or 0))
            if yaw_rate > 0:
                att = f"yaw{yaw_rate:g}"
        parts.append(att)
        # Eclipse filter
        parts.append("ecl" if cfg.get("filter_eclipse", False) else "noecl")
        # BRDF
        if cfg.get("use_brdf", False):
            parts.append("brdf")
    scenario_name = "_".join(parts)
    save_folder = os.path.join(base_output_folder, scenario_name)
    if create:
        os.makedirs(save_folder, exist_ok=True)
    return save_folder

def load_ephemeris():
    """
    Load ephemeris data for Earth, Sun, and Moon.
    
    Returns:
        Tuple of (earth, sun, moon) ephemeris objects
    """
    from skyfield.api import load

    EPHEMERIS_FILE = bpy.path.abspath("//../Skyfield/de430t.bsp")
    eph = load(EPHEMERIS_FILE)
    return eph["earth"], eph["sun"], eph["moon"]

# ======================
# SCENE HELPERS
# ======================
def clear_scene():
    """Tear the scene down to a clean state for a fresh run.

    Removes objects, collections, materials, meshes, images, node groups and
    worlds, clears app handlers, purges orphans, and runs gc. Wrapped in
    try/except throughout since removal can raise depending on context/version.
    """
    import gc

    # Remove all objects
    for obj in list(bpy.data.objects):
        try:
            bpy.data.objects.remove(obj, do_unlink=True)
        except Exception:
            try:
                # fallback: select and delete via operator
                bpy.ops.object.select_all(action='DESELECT')
                obj.select_set(True)
                bpy.ops.object.delete(use_global=False)
            except Exception:
                pass

    # Remove collections
    for coll in list(bpy.data.collections):
        try:
            bpy.data.collections.remove(coll)
        except Exception:
            pass

    # Remove materials
    for mat in list(bpy.data.materials):
        try:
            bpy.data.materials.remove(mat, do_unlink=True)
        except Exception:
            try:
                bpy.data.materials.remove(mat)
            except Exception:
                pass

    # Remove node groups
    for ng in list(bpy.data.node_groups):
        try:
            bpy.data.node_groups.remove(ng)
        except Exception:
            pass

    # Remove meshes, curves, cameras, lamps, etc.
    for mesh in list(bpy.data.meshes):
        try:
            bpy.data.meshes.remove(mesh, do_unlink=True)
        except Exception:
            try:
                bpy.data.meshes.remove(mesh)
            except Exception:
                pass

    # Remove images
    for img in list(bpy.data.images):
        try:
            bpy.data.images.remove(img)
        except Exception:
            pass

    # Remove worlds
    for w in list(bpy.data.worlds):
        try:
            bpy.data.worlds.remove(w)
        except Exception:
            pass

    # Clear common app handlers that may persist between runs
    try:
        for h in (
            'frame_change_pre', 'frame_change_post', 'render_pre', 'render_post',
            'load_pre', 'load_post', 'depsgraph_update_pre', 'depsgraph_update_post'
        ):
            lst = getattr(bpy.app.handlers, h, None)
            if lst is not None and hasattr(lst, 'clear'):
                try:
                    lst.clear()
                except Exception:
                    # try replacing with empty list
                    try:
                        setattr(bpy.app.handlers, h, [])
                    except Exception:
                        pass
    except Exception:
        pass

    # Attempt to purge orphan data-blocks (may not be available in all versions)
    try:
        bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    except Exception:
        # ignore if operator not available or fails in this context
        pass

    # Final garbage collection pass
    gc.collect()

    print("[CLEAR] Cleared objects, collections, materials, node groups, meshes, images, worlds, and handlers.")

def clear_sunlight():
    """
    Remove any existing sun light to avoid conflicts.
    """
    sun_name = "SunLight"
    if sun_name in bpy.data.objects:
        bpy.data.objects.remove(bpy.data.objects[sun_name], do_unlink=True)
        print("Removed existing SunLight.")
    else:
        print("No SunLight found.")

def apply_all_transforms(obj):
    """Apply all transformations to an object."""
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

# ======================
# STAR UTILITIES
# ======================

def load_gaia_stars(csv_path, mag_limit=12.0):
    """Load a cached Gaia DR3 cone CSV (ra, dec, phot_g_mean_mag) as a DataFrame in the
    same shape load_hipparcos_stars returns (ra_degrees, ra_hours, dec_degrees,
    magnitude), filtered to mag <= mag_limit. Reaches deeper than Hipparcos (~mag 9);
    the cone is provisioned automatically by fetch_gaia_cone. Returns None on failure."""
    try:
        import pandas as pd
        from pathlib import Path
        if not Path(csv_path).exists():
            print(f"[Stars] gaia csv not found: {csv_path}")
            return None
        df = pd.read_csv(csv_path)
        df = df.rename(columns={"ra": "ra_degrees", "dec": "dec_degrees",
                                "phot_g_mean_mag": "magnitude"})
        df = df[df["magnitude"].notna() & (df["magnitude"] <= float(mag_limit))].copy()
        df["ra_hours"] = df["ra_degrees"] / 15.0
        print(f"[Stars] Gaia: {len(df)} stars (mag<={mag_limit}) from {Path(csv_path).name}")
        return df
    except Exception as e:
        print(f"[Stars] load_gaia_stars failed: {e}")
        return None


def fetch_gaia_cone(ra_deg, dec_deg, radius_deg, mag_limit=12.0, cache_dir=None):
    """Fetch (and cache) a Gaia DR3 cone as CSV via the ESA TAP service so star fields are
    self-provisioning on any machine with network access - no hand-placed catalog files.

    The cache dir resolves in order: cache_dir arg, $DTE_GAIA_CACHE, $SKYFIELD_DATA,
    ~/.cache/dte_gaia, then a temp dir - mirroring load_hipparcos_stars so a fresh machine
    just works. The filename is keyed by the rounded query, so an identical cone is reused
    instead of re-fetched. Returns the CSV path, or None on failure (caller falls back to
    Hipparcos)."""
    import os
    import subprocess
    import tempfile
    from pathlib import Path

    # resolve the first writable cache directory
    resolved = None
    for candidate in (cache_dir, os.environ.get("DTE_GAIA_CACHE"),
                      os.environ.get("SKYFIELD_DATA"), str(Path.home() / ".cache" / "dte_gaia")):
        if not candidate:
            continue
        try:
            p = Path(candidate).expanduser()
            p.mkdir(parents=True, exist_ok=True)
            test = p / ".write_test"
            test.write_text("x")
            test.unlink()
            resolved = p
            break
        except Exception:
            continue
    if resolved is None:
        resolved = Path(tempfile.mkdtemp(prefix="dte_gaia_"))

    out = resolved / (f"gaia_ra{ra_deg:.3f}_dec{dec_deg:.3f}"
                      f"_r{radius_deg:.3f}_m{mag_limit:.1f}.csv")
    if out.exists() and out.stat().st_size > 0:
        print(f"[Stars] Gaia cone cached: {out}")
        return str(out)

    adql = ("SELECT ra,dec,phot_g_mean_mag FROM gaiadr3.gaia_source "
            f"WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra_deg},{dec_deg},{radius_deg})) "
            f"AND phot_g_mean_mag<{mag_limit}")
    # fetch to a per-process temp then atomically rename, so a concurrent job never reads a
    # half-written cache file (renames are atomic on the same filesystem)
    tmp = out.with_name(f"{out.name}.{os.getpid()}.tmp")
    try:
        # urllib trips on the cluster's self-signed proxy chain; curl trusts the system bundle
        subprocess.run(["curl", "-sS", "https://gea.esac.esa.int/tap-server/tap/sync",
                        "--data-urlencode", "REQUEST=doQuery", "--data-urlencode", "LANG=ADQL",
                        "--data-urlencode", "FORMAT=csv", "--data-urlencode", f"QUERY={adql}",
                        "-o", str(tmp)], check=True, timeout=300)
        # validate it's the expected CSV, not an error page
        with open(tmp) as f:
            header = f.readline().strip().lower()
        if tmp.stat().st_size > 0 and header.startswith("ra,dec"):
            os.replace(tmp, out)
            print(f"[Stars] Gaia cone fetched (RA={ra_deg:.2f} Dec={dec_deg:.2f} "
                  f"r={radius_deg:.2f}deg mag<{mag_limit}) -> {out}")
            return str(out)
        print("[Stars] Gaia fetch returned unexpected content; falling back to Hipparcos")
    except Exception as e:
        print(f"[Stars] Gaia fetch failed ({e}); falling back to Hipparcos")
    try:
        if tmp.exists():
            tmp.unlink()
    except Exception:
        pass
    return None


def load_hipparcos_stars(mag_limit=6.0, cache_dir=None):
    """Load the Hipparcos catalog (filtered to mag <= mag_limit) as a DataFrame, or None on failure.

    Caches into a writable dir, resolved in order: cache_dir arg, $SKYFIELD_DATA,
    <repo_root>/Skyfield, then a temp dir (no reuse between runs). Clears a stale
    hip_main.dat.download and retries once.
    """
    try:
        from pathlib import Path
        import tempfile
        from skyfield.api import Loader
        from skyfield.data import hipparcos
    except Exception as e:
        print(f"[Error] Skyfield import failed: {e}")
        return None

    # Resolve cache directory
    resolved_cache = None
    if cache_dir:
        try:
            resolved_cache = Path(cache_dir).expanduser().resolve()
        except Exception:
            resolved_cache = Path(cache_dir)
    else:
        # Environment override
        env_dir = os.environ.get('SKYFIELD_DATA')
        if env_dir:
            try:
                resolved_cache = Path(env_dir).expanduser().resolve()
            except Exception:
                resolved_cache = Path(env_dir)
        if resolved_cache is None or not resolved_cache.exists():
            # Attempt to locate repo root by walking upward from this file for config.json
            def _find_root(start: Path) -> Path:
                for p in [start] + list(start.parents):
                    if (p / 'config.json').exists():
                        return p
                return start
            this_file_dir = Path(__file__).parent
            repo_root = _find_root(this_file_dir)
            candidate = repo_root / 'Skyfield'
            resolved_cache = candidate
    # Final fallback to tmp if not writable
    try:
        resolved_cache.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        print(f"[Stars][Warn] Cannot create cache dir {resolved_cache}: {e}; using temp dir")
        resolved_cache = Path(tempfile.mkdtemp(prefix='skyfield_cache_'))

    # Writability check
    try:
        test_file = resolved_cache / '.write_test'
        with open(test_file, 'w') as tf:
            tf.write('ok')
        test_file.unlink(missing_ok=True)
    except Exception as e:
        print(f"[Stars][Warn] Cache dir not writable {resolved_cache}: {e}; using temp dir")
        resolved_cache = Path(tempfile.mkdtemp(prefix='skyfield_cache_'))

    loader = Loader(str(resolved_cache))
    target_filename = resolved_cache / 'hip_main.dat'
    partial_filename = resolved_cache / 'hip_main.dat.download'

    def _attempt_load(allow_delete_partial=True):
        # Remove stale partial file if permission or partial download issues arise
        if allow_delete_partial and partial_filename.exists():
            try:
                partial_filename.unlink()
                print("[Stars] Removed stale partial Hipparcos download file.")
            except Exception as e_del:
                print(f"[Stars][Warn] Could not remove partial file: {e_del}")
        try:
            with loader.open(hipparcos.URL) as f:
                from skyfield.data import hipparcos as hip
                df_local = hip.load_dataframe(f)
            return df_local
        except PermissionError as pe:
            if allow_delete_partial:
                print(f"[Stars][Warn] PermissionError on first attempt: {pe}; retrying after cleanup...")
                return _attempt_load(allow_delete_partial=False)
            print(f"[Error] Permission denied accessing Hipparcos data even after retry: {pe}")
            return None
        except Exception as e_any:
            print(f"[Error] Unexpected error loading Hipparcos: {e_any}")
            return None

    df = None
    # If full file already present try to read it directly first to avoid re-download
    if target_filename.exists():
        try:
            # Re-use loader context for consistent parsing
            with open(target_filename, 'rb') as f:  # hipparcos loader accepts file object
                from skyfield.data import hipparcos as hip
                df = hip.load_dataframe(f)
        except Exception as e:
            print(f"[Stars][Warn] Failed reading existing hip_main.dat directly: {e}; re-downloading.")

    if df is None:
        df = _attempt_load()

    if df is None:
        return None

    # Filter by magnitude
    try:
        if 'magnitude' in df.columns:
            df = df[df['magnitude'] <= mag_limit]
        else:
            print("[Stars][Warn] 'magnitude' column missing; returning full dataset")
    except Exception as e:
        print(f"[Stars][Warn] Filtering by magnitude failed: {e}")

    print(f"[Stars] Loaded {len(df)} stars brighter than magnitude {mag_limit} (cache: {resolved_cache})")
    return df

def star_to_xyz(ra_hours, dec_degrees, radius=1000.0):
    """
    Convert star right ascension and declination to Cartesian coordinates.
    
    Args:
        ra_hours (float): Right ascension in hours
        dec_degrees (float): Declination in degrees
        radius (float): Distance from origin in scene units
        
    Returns:
        tuple: (x, y, z) coordinates
    """
    import math
    
    ra_rad = math.radians(ra_hours * 15.0)
    dec_rad = math.radians(dec_degrees)
    x = radius * math.cos(dec_rad) * math.cos(ra_rad)
    y = radius * math.cos(dec_rad) * math.sin(ra_rad)
    z = radius * math.sin(dec_rad)
    return (x, y, z)

# ======================
# CACHE/MEMORY MANAGEMENT
# ======================

def clear_blender_cache():
    """Clear Blender's internal caches and free memory to prevent accumulation issues."""
    try:
        # Clear animation data cache
        bpy.context.scene.frame_set(0)
        bpy.context.view_layer.update()
        
        # Clear mesh caches
        for mesh in bpy.data.meshes:
            mesh.update()
        
        # Clear material node tree caches
        for material in bpy.data.materials:
            if material.node_tree:
                material.node_tree.update_tag()
        
        # Clear any lingering animation data
        for obj in bpy.data.objects:
            if obj.animation_data:
                obj.animation_data.action = None
        
        # Force garbage collection
        import gc
        gc.collect()
        
        print("[CACHE] Cleared Blender caches and freed memory")
        
    except Exception as e:
        print(f"[CACHE] Warning: Error clearing cache: {e}")

def reset_gridsearch_debug():
    """Reset the global GRIDSEARCH_DEBUG list to prevent contamination from previous runs."""
    from viewpoint_scoring import GRIDSEARCH_DEBUG
    GRIDSEARCH_DEBUG.clear()
    print("[CACHE] Reset GRIDSEARCH_DEBUG to empty state")
