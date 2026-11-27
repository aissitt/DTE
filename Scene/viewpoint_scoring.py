"""Viewpoint scoring and coverage analysis for satellite inspection imaging:
ellipsoid/octree POI coverage, analytic viewpoint quality scoring, and the
supporting plotting/IO helpers."""

import numpy as np
import mathutils
import matplotlib.pyplot as plt
import os
import json
import re
try:
    from Scene.camera_utils import blender_camera_intrinsics
except Exception:
    from camera_utils import blender_camera_intrinsics

try:
    from Scene.plotting_utils import plot_poi_coverage
except Exception:
    from plotting_utils import plot_poi_coverage
from utils import SCENE_UNIT_IN_METERS
from typing import Optional, Tuple

from config_loader import run_config

def fit_minimum_volume_ellipsoid(points, tolerance=1e-5):
    """Minimum-volume enclosing ellipsoid via Khachiyan's algorithm (approximate).

    Returns (center, axes_lengths, rotation_matrix). Falls back to an axis-aligned
    bounding box when there are too few points or the linear algebra is singular.
    """
    points = np.asarray(points)
    if points.shape[0] < 9:
        # too few points; fall back to bounding box
        center = np.mean(points, axis=0)
        extents = np.ptp(points, axis=0) / 2
        return center, extents, np.eye(3)
    # center points for numerical stability
    mean = np.mean(points, axis=0)
    points_centered = points - mean
    d = points_centered.shape[1]
    N = points_centered.shape[0]
    Q = np.column_stack((points_centered, np.ones(N)))
    err = tolerance + 1.0
    u = np.ones(N) / N
    while err > tolerance:
        V = Q.T @ np.diag(u) @ Q
        try:
            Vinv = np.linalg.inv(V)
        except np.linalg.LinAlgError:
            # V singular; fall back to bounding box
            center = np.mean(points, axis=0)
            extents = np.ptp(points, axis=0) / 2
            return center, extents, np.eye(3)
        M = np.einsum('ij,jk,ki->i', Q, Vinv, Q.T)
        j = np.argmax(M)
        step_size = (M[j] - d - 1) / ((d + 1) * (M[j] - 1))
        new_u = (1 - step_size) * u
        new_u[j] += step_size
        err = np.linalg.norm(new_u - u)
        u = new_u
    center_local = u @ points_centered
    center = center_local + mean
    try:
        A = np.linalg.inv((points_centered - center_local).T @ np.diag(u) @ (points_centered - center_local) - np.eye(d) * tolerance) / d
        eigvals, eigvecs = np.linalg.eigh(A)
    except np.linalg.LinAlgError:
        # A singular; fall back to bounding box
        center = np.mean(points, axis=0)
        extents = np.ptp(points, axis=0) / 2
        return center, extents, np.eye(3)
    axes_lengths = 1.0 / np.sqrt(eigvals)
    return center, axes_lengths, eigvecs

def generate_ellipsoid_bins(n_theta=16, n_phi=8):
    """Fibonacci-lattice (equal-area) bin centers on a unit ellipsoid.

    Returns (theta, phi) arrays. n_bins = n_theta * n_phi is what actually
    drives the lattice.
    """
    n_bins = n_theta * n_phi  # n_theta/n_phi kept for back-compat; only the product matters
    indices = np.arange(0, n_bins) + 0.5
    phi = np.arccos(1 - 2*indices/n_bins)  # [0, pi]
    theta = 2 * np.pi * indices / ((1 + np.sqrt(5))/2)  # golden angle
    print(f"[Ellipsoid Coverage] generate_ellipsoid_bins: n_bins={n_bins} (Fibonacci lattice, equal-area)")
    return theta % (2*np.pi), phi

def ellipsoid_surface_point(a, b, c, theta, phi):
    """(x, y, z) on the ellipsoid for given theta, phi (theta/phi may be 1D arrays)."""
    x = a * np.cos(theta) * np.sin(phi)
    y = b * np.sin(theta) * np.sin(phi)
    z = c * np.cos(phi)
    pts = np.stack([x, y, z], axis=-1)
    return pts

def ray_ellipsoid_intersection(ray_origin, ray_dir, center, axes, R):
    """Ray/ellipsoid intersection; returns the near hit point (3D) or None.

    axes: (a, b, c). R: 3x3 rotation (columns = principal axes). ray_dir normalized.
    """
    # transform ray into the ellipsoid-aligned frame
    p = np.dot(R.T, ray_origin - center)
    d = np.dot(R.T, ray_dir)
    a2, b2, c2 = np.square(axes)
    A = (p[0] / a2) * d[0] + (p[1] / b2) * d[1] + (p[2] / c2) * d[2]
    B = (d[0] ** 2) / a2 + (d[1] ** 2) / b2 + (d[2] ** 2) / c2
    C = (p[0] ** 2) / a2 + (p[1] ** 2) / b2 + (p[2] ** 2) / c2 - 1
    # quadratic: B t^2 + 2A t + C = 0
    if abs(B) < 1e-12:
        # ray nearly parallel to surface; avoid divide-by-zero
        return None
    disc = A * A - B * C
    # allow a tiny negative disc from float error
    epsilon = 1e-10
    if disc < -epsilon:
        return None
    disc = max(0.0, disc)
    sqrt_disc = np.sqrt(disc)
    t1 = (-A + sqrt_disc) / B
    t2 = (-A - sqrt_disc) / B
    ts = [t for t in (t1, t2) if t >= 0]
    if not ts:
        return None
    t = min(ts)
    hit_local = p + t * d
    hit_world = np.dot(R, hit_local) + center
    return hit_world


def plot_ellipsoid_coverage(a, b, c, bin_centers, coverage, center, R, cam_positions=None, save_path=None, plot_title=None, coverage_fraction=None, orbit_type=None):
    """Plot ellipsoid, bins, and coverage (red=covered, blue=uncovered)."""
    fig = plt.figure(figsize=(10, 6))
    ax = fig.add_subplot(111, projection='3d')
    # ellipsoid wireframe, in meters
    a_m, b_m, c_m = a * SCENE_UNIT_IN_METERS, b * SCENE_UNIT_IN_METERS, c * SCENE_UNIT_IN_METERS
    u = np.linspace(0, 2 * np.pi, 40)
    v = np.linspace(0, np.pi, 20)
    ex = a_m * np.outer(np.cos(u), np.sin(v))
    ey = b_m * np.outer(np.sin(u), np.sin(v))
    ez = c_m * np.outer(np.ones_like(u), np.cos(v))
    ax.plot_wireframe(ex, ey, ez, color='grey', alpha=0.2, linewidth=0.5)
    # bin centers in meters (handles both grid and flat coverage)
    if bin_centers is not None:
        coverage_flat = coverage.flatten() if coverage.ndim > 1 else coverage
        bin_centers_m = bin_centers * SCENE_UNIT_IN_METERS
        ax.scatter(
            bin_centers_m[coverage_flat, 0],
            bin_centers_m[coverage_flat, 1],
            bin_centers_m[coverage_flat, 2],
            color='red', s=70, edgecolors='face', alpha=0.9, zorder=10, label='Covered'
        )
        ax.scatter(
            bin_centers_m[~coverage_flat, 0],
            bin_centers_m[~coverage_flat, 1],
            bin_centers_m[~coverage_flat, 2],
            color='blue', s=70, edgecolors='face', alpha=0.9, zorder=10, label='Uncovered'
        )
        ax.legend(loc='upper right')
    else:
        print("[Ellipsoid Coverage] Warning: bin_centers not available for plotting.")

    # camera positions, if provided
    if cam_positions is not None:
        n_total = len(cam_positions)
        n_show = min(12, n_total)
        if n_total > n_show:
            idxs = np.linspace(0, n_total - 1, n_show, dtype=int)
            cam_positions_sample = [cam_positions[i] for i in idxs]
        else:
            cam_positions_sample = cam_positions
        for cam_pos in cam_positions_sample:
            cam_pos_m = np.array(cam_pos) * SCENE_UNIT_IN_METERS
            ax.scatter(*cam_pos_m, color='red', marker='x', s=80, linewidths=2, zorder=20)
            center_m = center * SCENE_UNIT_IN_METERS
            ax.plot([cam_pos_m[0], center_m[0]], [cam_pos_m[1], center_m[1]], [cam_pos_m[2], center_m[2]], 'r--', lw=1.2, alpha=0.7, zorder=5)
    ax.set_xlabel('X [m]')
    ax.set_ylabel('Y [m]')
    ax.set_zlabel('Z [m]')
    # delta_x parsed from save_path filename if present
    delta_x = None
    if save_path is not None:
        m = re.search(r'_dx(\d+)', save_path)
        if m:
            delta_x = m.group(1)
    # custom title if given, else build one from coverage fraction + orbit_type
    if plot_title is not None:
        ax.set_title(plot_title)
    else:
        if coverage_fraction is None and bin_centers is not None:
            coverage_fraction = np.mean(coverage)
        title = "Ellipsoid Bin Coverage"
        print(f"[DEBUG] plot_ellipsoid_coverage orbit_type: {orbit_type} (type: {type(orbit_type)})")
        if orbit_type is not None and str(orbit_type).strip() != "":
            title += f" ({str(orbit_type)})"
        if delta_x:
            title += f" | Δx={delta_x}m"
        if coverage_fraction is not None:
            title += f" | Coverage: {coverage_fraction*100:.1f}%"
        ax.set_title(title)
    ax.set_box_aspect([a_m, b_m, c_m])
    ax.view_init(elev=18, azim=35)
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, bbox_inches='tight')
        print(f"[Ellipsoid Coverage] Plot saved to {save_path}")
        plt.close(fig)
    else:
        plt.show()

def save_ellipsoid_coverage_results(coverage, stats, dataset_dir, plot_filename="ellipsoid_coverage.png", matrix_filename="coverage_matrix.npy", stats_filename="coverage_stats.json", plot_title=None, orbit_type=None):
    """Save ellipsoid coverage results: matrix (.npy), stats (JSON), and plots."""
    os.makedirs(dataset_dir, exist_ok=True)
    np.save(os.path.join(dataset_dir, matrix_filename), coverage)
    stats_to_save = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in stats.items()}
    with open(os.path.join(dataset_dir, stats_filename), "w") as f:
        json.dump(stats_to_save, f, indent=2)
    print(f"[Ellipsoid Coverage] Coverage matrix and stats saved to {dataset_dir}")
    # plot without cameras
    plot_path = os.path.join(dataset_dir, plot_filename)
    ot = orbit_type if orbit_type is not None else stats.get('orbit_type', None)
    plot_ellipsoid_coverage(
        stats['ellipsoid_axes'][0], stats['ellipsoid_axes'][1], stats['ellipsoid_axes'][2],
        stats.get('bin_centers', None), coverage, stats['ellipsoid_center'], stats['ellipsoid_rotation'],
        cam_positions=None, save_path=plot_path, plot_title=plot_title, coverage_fraction=stats.get('area_weighted_coverage', None), orbit_type=ot
    )

    # plot with cameras if stats carries cam_positions
    cam_positions = stats.get('cam_positions', None)
    if cam_positions is not None:
        plot_path_cams = os.path.join(dataset_dir, plot_filename.replace('.png', '_with_cams.png'))
        ot = orbit_type if orbit_type is not None else stats.get('orbit_type', None)
        plot_ellipsoid_coverage(
            stats['ellipsoid_axes'][0], stats['ellipsoid_axes'][1], stats['ellipsoid_axes'][2],
            stats.get('bin_centers', None), coverage, stats['ellipsoid_center'], stats['ellipsoid_rotation'],
            cam_positions=cam_positions, save_path=plot_path_cams, plot_title=plot_title, coverage_fraction=stats.get('area_weighted_coverage', None), orbit_type=ot
        )

# Example usage for whole-orbit coverage:
# frame_camera_positions = {frame: [cam_pos1, cam_pos2, ...], ...}
# coverage, bin_centers, stats = analyze_ellipsoid_viewpoint_coverage_from_axes(
#     axes, camera_objs, center=center, rotation=rotation, n_theta=16, n_phi=8, plot=False
# )
# save_ellipsoid_coverage_results(coverage, stats, dataset_dir="Scene/Datasets/datasetnamex")

# Global debug collection for grid search
GRIDSEARCH_DEBUG = []

def phase_angle_score(sun_dir: np.ndarray, rso_to_cam: np.ndarray) -> Tuple[float, float]:
    """
    Returns (score in [0,1], alpha_deg).
    Smooth bump centered at side-lighting; avoids twitchy thresholds.
    """
    v1 = sun_dir / (np.linalg.norm(sun_dir) + 1e-9)
    v2 = rso_to_cam / (np.linalg.norm(rso_to_cam) + 1e-9)
    alpha = np.arccos(np.clip(np.dot(v1, v2), -1.0, 1.0))  # radians
    score = float(np.sin(alpha) ** 1.5)
    return score, float(np.degrees(alpha))

def visibility_from_fraction(analytic_obj_frac: float, k: float = 12.0, mid: float = 0.12) -> float:
    """
    Logistic saturation of pixel fraction.
    """
    x = np.clip(analytic_obj_frac, 0.0, 1.0)
    return float(1.0 / (1.0 + np.exp(-k * (x - mid))))

def oversized_rolloff(analytic_obj_frac: float, knee: float = 0.6, strength: float = 3.0) -> float:
    """
    Soft penalty if the target fills too much of the frame.
    """
    x = max(0.0, analytic_obj_frac - knee)
    return float(np.exp(-strength * x))

def distance_safety(distance_m: float, near_m: float = 5.0, far_m: float = 150.0) -> float:
    """
    Mild safety factor for extreme distances.
    """
    too_close = np.exp(-max(0.0, distance_m - near_m) / 2.0)
    too_far = np.exp(-max(0.0, far_m - distance_m) / 50.0)
    return float((1.0 - 0.7 * too_close) * (1.0 - 0.4 * too_far))

def _normalize_weights_compat(W_in: dict) -> dict:
    """Compatibility weight normalizer.

    - Map legacy 'parallax' -> 'info' when 'info' missing.
    - Drop 'shadow' additive weight.
    - If all weights sum to zero, fallback to info=1.0 so pipeline still produces scores.
    """
    W = dict(W_in or {})
    # Backward-compat: map 'parallax' -> 'info' when info not provided
    if ("info" not in W) and ("parallax" in W):
        try:
            W["info"] = float(W.get("parallax", 0.0))
        except Exception:
            W["info"] = 0.0
    # Remove legacy additive shadow weight if present
    W.pop("shadow", None)
    keep = ["visibility", "info", "sun"]
    Wk = {k: float(W.get(k, 0.0)) for k in keep}
    s = sum(Wk.values())
    if s <= 0.0:
        # Fallback so pipeline still works if caller forgot weights
        Wk = {"visibility": 0.0, "info": 1.0, "sun": 0.0}
    else:
        Wk = {k: (v / s) for k, v in Wk.items()}
    return Wk

def terminator_penalty(alpha_deg: float, strength: float = 0.15) -> float:
    """
    Light penalty for extreme front/back lighting.
    """
    a = np.radians(np.clip(alpha_deg, 0.0, 180.0))
    trough = (np.cos(a) ** 2)
    return float(1.0 - strength * trough)

def earth_occlusion_penalty(cam_pos_eci: np.ndarray, rso_pos_eci: np.ndarray,
                            earth_center_eci: np.ndarray, earth_radius_m: float,
                            margin_factor: float = 1.05) -> float:
    """
    Fast analytic check: distance from Earth center to the segment [cam, rso].
    Returns:
      1.0  -> clear line-of-sight (>= 1.05 R_earth from the LOS)
      0.0  -> strict occlusion (LOS pierces Earth: d <= R_earth)
      (R_earth, 1.05 R_earth) -> smooth quadratic ramp from 0 -> 1
    """
    a = cam_pos_eci - earth_center_eci
    b = rso_pos_eci - earth_center_eci
    ab = b - a
    t = np.clip(-np.dot(a, ab) / (np.dot(ab, ab) + 1e-9), 0.0, 1.0)
    closest = a + t * ab
    d = np.linalg.norm(closest)

    # Safety buffer around the Earth limb (configurable factor)
    margin = float(margin_factor) * earth_radius_m

    # Strict occlusion: LOS goes through Earth's sphere
    if d <= earth_radius_m:
        return 0.0
    # Fully clear
    if d >= margin:
        return 1.0

    # Smooth ramp in the annulus [R_earth, 1.05 R_earth]:
    # normalize to x in [0,1], where x=1 at Earth radius (worst) and x=0 at margin (clear)
    denom = max(margin - earth_radius_m, 1e-9)
    x = (margin - d) / denom
    return float(np.clip(1.0 - x * x, 0.0, 1.0))

def compute_viewpoint_score(
    *,
    shadow_class: str,
    sun_dir: np.ndarray,
    rso_to_cam: np.ndarray,
    analytic_obj_frac: float,
    distance_m: float,
    ema_prev: Optional[float] = None,
    ema_alpha: float = 0.2,
    weights: Optional[dict] = None,
    cam_pos_eci: Optional[np.ndarray] = None,
    rso_pos_eci: Optional[np.ndarray] = None,
    earth_center_eci: Optional[np.ndarray] = None,
    earth_radius_m: Optional[float] = None,
    **kwargs,
) -> dict:
    """Analytic viewpoint quality score for inspection imaging; returns a details dict."""
    shadow_val = {'sunlight': 1.0, 'penumbra': 0.5, 'umbra': 0.0}.get(shadow_class, 0.5)

    sun_score, alpha_deg = phase_angle_score(sun_dir, rso_to_cam)
    term_mult = terminator_penalty(alpha_deg)

    # analytic_obj_frac comes from camera_utils as-is; don't recompute here
    vis = visibility_from_fraction(analytic_obj_frac) * oversized_rolloff(analytic_obj_frac)
    dist_mult = distance_safety(distance_m)

    # earth occlusion multiplier: 1.0 unless the LOS test actually runs
    earth_mult = 1.0
    try:
        earth_limb_margin = float((run_config().get('scoring') or {}).get('earth_limb_margin', 1.05))
    except Exception:
        earth_limb_margin = 1.05
    try:
        if (cam_pos_eci is not None) and (rso_pos_eci is not None) and (earth_radius_m is not None):
            earth_mult = float(earth_occlusion_penalty(
                cam_pos_eci, rso_pos_eci, earth_center_eci, earth_radius_m,
                margin_factor=earth_limb_margin
            ))
    except Exception as e:
        print(f"[WARN] earth_occlusion_penalty failed: {e}")
        earth_mult = 1.0

    W = _normalize_weights_compat(weights or {})

    # sun contribution (pre-weight): sun phase * terminator
    sun_term = float(sun_score * term_mult)

    # gate by shadow state (sun_term already includes terminator)
    sun_gated = sun_term * shadow_val

    vis_comp = vis * dist_mult
    info_comp = float(kwargs.get("info_mig", 0.0))

    score_raw = (
        W["sun"] * sun_gated +
        W["info"] * info_comp +
        W["visibility"] * vis_comp
    )

    # warn if info term + weight are nonzero but the raw score came out zero
    # (usually earth_mult or clamping)
    if kwargs.get("debug_once", False):
        try:
            if (info_comp > 1e-9) and (W.get("info", 0.0) > 1e-9) and (score_raw < 1e-9):
                print("[SCOREDBG][WARN] info and weight are nonzero but raw=0; check earth_mult or clamps")
        except Exception:
            pass

    try:
        earth_mult = float(earth_mult)
    except Exception:
        earth_mult = 1.0

    # don't let earth_mult zero the score unless the LOS truly pierces Earth
    if earth_mult == 0.0:
        is_true_occlusion = False
        try:
            if cam_pos_eci is not None and rso_pos_eci is not None and earth_center_eci is not None and earth_radius_m is not None:
                try:
                    margin_factor = float((run_config().get('scoring') or {}).get('earth_limb_margin', 1.05))
                except Exception:
                    margin_factor = 1.05
                occ_val = earth_occlusion_penalty(cam_pos_eci, rso_pos_eci, earth_center_eci, earth_radius_m, margin_factor=margin_factor)
                is_true_occlusion = (occ_val <= 1e-9)
            else:
                is_true_occlusion = False
        except Exception:
            is_true_occlusion = False

        if not is_true_occlusion:
            if kwargs.get("debug_once", True):
                print("[SCOREDBG][WARN] earth_mult==0 but LOS not occluded; overriding earth_mult->1.0 to avoid zeroing score")
            earth_mult = 1.0

    score_raw = float(np.clip(score_raw, 0.0, 1.0)) * earth_mult

    score_smooth = score_raw if ema_prev is None else float(ema_alpha * score_raw + (1.0 - ema_alpha) * ema_prev)

    # optional one-time debug print (caller sets debug_once=True)
    if kwargs.get("debug_once", False):
        try:
            print(f"[SCOREDBG] W={W} sun_gated={sun_gated:.6f} info={info_comp:.6f} vis={vis_comp:.6f} earth_mult={earth_mult:.3f} raw={score_raw:.6f}")
        except Exception:
            # never fail scoring over a debug print
            pass

    return {
        "weights_used": {k: float(v) for k, v in W.items()},
        "sun_phase_deg": alpha_deg,
        "sun_term_gated": float(sun_gated),
        "info_mig": float(info_comp),
        "visibility": vis,
        "distance_multiplier": dist_mult,
        "terminator_multiplier": term_mult,
        "score_raw": float(score_raw),
        "score_smooth": score_smooth,
        "earth_multiplier": earth_mult,
    }


def print_octree_coverage_check(stats: dict):
    """Print union and average per-frame octree coverage from stats dict."""
    try:
        cov_union = float(stats.get('coverage_union', stats.get('coverage_fraction', 0.0)))
        cov_avg = float(stats.get('coverage_avg_per_frame', 0.0))
        print(f"[OCTREE] Coverage (union) = {cov_union:.3f}, Coverage (avg per frame) = {cov_avg:.3f}")
    except Exception:
        print(f"[OCTREE] Coverage stats unavailable: {stats}")

def print_gridsearch_debug_summary():
    """Print a summary of the grid-search debug data collected during scoring."""
    print("\n==== FULL GRID SEARCH DEBUG SUMMARY ====")
    print(f"Total entries in GRIDSEARCH_DEBUG: {len(GRIDSEARCH_DEBUG)}")
    
    if len(GRIDSEARCH_DEBUG) == 0:
        print("No debug data found. This means either:")
        print("1. No orbit animations were run with plot_orbit=True")
        print("2. The GRIDSEARCH_DEBUG list was not populated")
        return
    
    print("orbit_type, initial_offset_m, frame, actual_dist_to_RSO_km, analytic_obj_frac, obj_size_score, score, cam_focal_mm, cam_sensor_mm, cam_res, rso_radius_m, proj_pix_radius")
    
    # sample a subset of frames
    printed_count = 0
    for i, dbg in enumerate(GRIDSEARCH_DEBUG):
        # first, last, every 25th, and the first frame of each orbit
        should_print = (
            i == 0 or 
            i == len(GRIDSEARCH_DEBUG) - 1 or 
            i % 25 == 0 or
            dbg.get('frame', 0) == 0  # First frame of each orbit
        )

        if should_print:
            # pull analytic params from Score_details if present
            sd = dbg.get('Score_details', {})
            cam_focal = sd.get('cam_focal_length_mm', 'N/A')
            cam_sensor = sd.get('cam_sensor_size_mm', 'N/A')
            cam_res = sd.get('cam_resolution', 'N/A')
            rso_radius = sd.get('rso_radius_m', 'N/A')
            proj_pix_radius = sd.get('proj_pix_radius_circular', 'N/A')
            
            print(f"{dbg['orbit_type']}, {dbg['distance_m']}, {dbg['frame']}, {dbg['distance_to_RSO_km']:.2f}, "
                  f"{dbg.get('analytic_object_fraction', 'N/A')}, {dbg.get('visibility', 'N/A')}, {dbg['Viewpoint_score']:.3f}, "
                  f"{cam_focal}, {cam_sensor}, {cam_res}, {rso_radius}, {proj_pix_radius}")
            printed_count += 1
    
    print(f"\nShowed {printed_count} sample entries out of {len(GRIDSEARCH_DEBUG)} total entries.")
    
    # summary by orbit type and distance
    if len(GRIDSEARCH_DEBUG) > 0:
        print("\n==== ORBIT SUMMARY ====")
        orbit_summary = {}
        for dbg in GRIDSEARCH_DEBUG:
            key = f"{dbg['orbit_type']}_{dbg['distance_m']}m"
            if key not in orbit_summary:
                orbit_summary[key] = {
                    'scores': [],
                    'obj_fractions': [],
                    'obj_scores': [],
                    'actual_distances': []
                }
            orbit_summary[key]['scores'].append(dbg['Viewpoint_score'])
            orbit_summary[key]['actual_distances'].append(dbg['distance_to_RSO_km'])
            if dbg.get('analytic_object_fraction') is not None:
                orbit_summary[key]['obj_fractions'].append(dbg['analytic_object_fraction'])
            if dbg.get('visibility') is not None:
                orbit_summary[key]['obj_scores'].append(dbg['visibility'])
        
        print(f"{'Orbit_InitialOffset':<20} {'Mean_Score':<12} {'Mean_ObjFrac':<12} {'Mean_ObjScore':<12} {'Mean_ActualDist_km':<18}")
        for key, data in orbit_summary.items():
            mean_score = np.mean(data['scores']) if data['scores'] else 0
            mean_obj_frac = np.mean(data['obj_fractions']) if data['obj_fractions'] else 0
            mean_obj_score = np.mean(data['obj_scores']) if data['obj_scores'] else 0
            mean_actual_dist = np.mean(data['actual_distances']) if data['actual_distances'] else 0
            print(f"{key:<20} {mean_score:<12.4f} {mean_obj_frac:<12.6f} {mean_obj_score:<12.4f} {mean_actual_dist:<18.6f}")

def analyze_ellipsoid_viewpoint_coverage_from_axes(axes, camera_objs, center=None, rotation=None, n_theta=16, n_phi=8, plot=False, orbit_type=None):
    """Dimension-based ellipsoid binning + coverage analysis (no mesh fit needed).

    axes: (a, b, c) axis lengths. center defaults to origin, rotation to identity.
    Returns (coverage, bin_centers, stats).
    """
    a, b, c = axes
    if center is None:
        center = np.zeros(3)
    if rotation is None:
        rotation = np.eye(3)
    theta, phi = generate_ellipsoid_bins(n_theta, n_phi)
    bin_centers = ellipsoid_surface_point(a, b, c, theta, phi)
    bin_centers = (rotation @ bin_centers.T).T + center
    n_bins = len(theta)
    coverage = np.zeros(n_bins, dtype=bool)
    print(f"[Ellipsoid Coverage] analyze_ellipsoid_viewpoint_coverage_from_axes: coverage.shape={coverage.shape}, n_phi={n_phi}, n_theta={n_theta}")
    for cam in camera_objs:
        # cam.location and all geometry are in BU
        cam_pos = np.array(cam.location)
        if hasattr(cam, 'matrix_world'):
            cam_rot = cam.matrix_world.to_quaternion()
            world_to_cam = cam_rot.inverted()
        else:
            cam_dir = (center - cam_pos)
            cam_dir = cam_dir / np.linalg.norm(cam_dir)
            world_to_cam = None
        if hasattr(cam, 'data') and hasattr(cam.data, 'lens'):
            _intr = blender_camera_intrinsics(cam)
            fov_x = float(_intr["camera_angle_x"])
            fov_y = float(_intr["camera_angle_y"])
        else:
            fov_x = fov_y = np.radians(60.0)
        half_fov_x = fov_x / 2.0
        half_fov_y = fov_y / 2.0
        for bin_idx, bin_center in enumerate(bin_centers):
            to_bin = bin_center - cam_pos
            to_bin_norm = np.linalg.norm(to_bin)
            if to_bin_norm == 0:
                continue
            to_bin_dir = to_bin / to_bin_norm
            bin_center_local = np.linalg.inv(rotation) @ (bin_center - center)
            x_l, y_l, z_l = bin_center_local
            normal_local = np.array([x_l/(a*a), y_l/(b*b), z_l/(c*c)])
            normal_local /= np.linalg.norm(normal_local)
            normal_world = rotation @ normal_local
            to_cam = cam_pos - bin_center
            to_cam_norm = np.linalg.norm(to_cam)
            if to_cam_norm == 0:
                continue
            to_cam_dir = to_cam / to_cam_norm
            visible = np.dot(normal_world, to_cam_dir) > 0
            if not visible:
                continue
            if world_to_cam is not None:
                to_bin_cam = world_to_cam @ mathutils.Vector(to_bin_dir)
                x = to_bin_cam.x
                y = to_bin_cam.y
                z = to_bin_cam.z
                angle_x = np.arctan2(x, -z)
                angle_y = np.arctan2(y, -z)
                if abs(angle_x) <= half_fov_x and abs(angle_y) <= half_fov_y and z < 0:
                    coverage[bin_idx] = True
            else:
                angle = np.arccos(np.clip(np.dot(cam_dir, to_bin_dir), -1.0, 1.0))
                if angle <= half_fov_x:
                    coverage[bin_idx] = True
    area_weighted_coverage = np.mean(coverage)
    stats = {
        'ellipsoid_axes': (a, b, c),
        'ellipsoid_center': center,
        'ellipsoid_rotation': rotation,
        'coverage_matrix': coverage,
        'bin_centers': bin_centers,
        'area_weighted_coverage': area_weighted_coverage,
        'cam_positions': [np.array(cam.location).tolist() for cam in camera_objs],
        'n_bins': n_bins,
        'n_covered': int(np.sum(coverage)),
        'orbit_type': orbit_type
    }
    return coverage, bin_centers, stats


def save_octree_coverage_results(covered_mask, poi_world, stats,
                                 dataset_dir: str,
                                 plot_filename: str = "octree_coverage.png",
                                 overview_filename: str = "octree_coverage_overview.png",
                                 mask_filename: str = "poi_covered_mask.npy",
                                 stats_filename: str = "octree_coverage_stats.json",
                                 hits_filename: str = "hits_per_poi.npy",
                                 camera_positions_world: np.ndarray = None,
                                 bu_to_m: float = 1.0,
                                 orbit_type: str = None):
    """Save octree POI coverage results: mask/poi/hits (.npy), stats (JSON), and overview plots."""
    os.makedirs(dataset_dir, exist_ok=True)

    covered_mask = np.asarray(covered_mask, dtype=bool)
    poi_world = np.asarray(poi_world, dtype=np.float32)

    # sanity: payload length must match the advertised stats
    n_poi_payload = int(poi_world.shape[0]) if poi_world is not None and poi_world.size else 0
    n_poi_stats = int(stats.get('n_poi', n_poi_payload))
    print(f"[OCTREE][Sanity] payload n_poi={n_poi_payload}, stats.n_poi={n_poi_stats}")
    try:
        assert covered_mask.shape[0] == n_poi_stats, f"covered_mask length ({covered_mask.shape[0]}) != stats['n_poi'] ({n_poi_stats})"
    except AssertionError as e:
        print(f"[OCTREE][Sanity][ERROR] {e}")
        raise

    # coverage_fraction should equal mean(covered_mask) within tolerance
    calc_fraction = float(np.mean(covered_mask)) if covered_mask.size else 0.0
    if 'coverage_fraction' in stats:
        try:
            assert float(np.isclose(float(stats.get('coverage_fraction', 0.0)), calc_fraction, atol=1e-9)), (
                f"stats['coverage_fraction'] ({stats.get('coverage_fraction')}) != mean(covered_mask) ({calc_fraction})"
            )
        except AssertionError as e:
            print(f"[OCTREE][Sanity][ERROR] {e}")
            raise

    # print union/avg from the same stats dict (single source of truth)
    try:
        print_octree_coverage_check(stats)
    except Exception:
        pass

    # persist mask, poi_world, hits, stats
    np.save(os.path.join(dataset_dir, mask_filename), covered_mask.astype(np.bool_))
    np.save(os.path.join(dataset_dir, "poi_world.npy"), poi_world)
    np.save(os.path.join(dataset_dir, hits_filename), stats.get("hits_per_poi", None) or [])
    with open(os.path.join(dataset_dir, stats_filename), "w") as f:
        json.dump(stats, f, indent=2)
    pct = stats.get('coverage_fraction', calc_fraction) * 100.0
    print(f"[OCTREE][Plot] Using precomputed coverage payload | union={stats.get('coverage_fraction', calc_fraction):.3f}, avg={stats.get('coverage_avg_per_frame', 0.0):.3f}")
    cam_positions_world = np.asarray(camera_positions_world) if camera_positions_world is not None else np.zeros((0,3))
    rso_center = np.mean(poi_world, axis=0)
    poi_plot_m = (poi_world - rso_center[None,:]) * float(bu_to_m)
    cam_plot_m = (cam_positions_world - rso_center[None,:]) * float(bu_to_m) if len(cam_positions_world) else None

    # ellipsoid-style overview with cameras, coverage % in the title
    plot_path = os.path.join(dataset_dir, plot_filename)
    figA = plt.figure(figsize=(8,7))
    axA  = figA.add_subplot(111, projection='3d')
    title = f"POI Coverage ({orbit_type}) | Coverage: {pct:.1f}%"
    plot_poi_coverage(axA, poi_plot_m, covered_mask,
                      title=title,
                      camera_plot_m=cam_plot_m,
                      camera_x_every=8,
                      palette="ellipsoid")
    plt.savefig(plot_path, dpi=180, bbox_inches='tight'); plt.close(figA)

    # camera-free overview
    overview_path = os.path.join(dataset_dir, overview_filename)
    figB = plt.figure(figsize=(8,7))
    axB = figB.add_subplot(111, projection='3d')
    title2 = f"POI Coverage (no cams) ({orbit_type}) | Coverage: {pct:.1f}%"
    plot_poi_coverage(axB, poi_plot_m, covered_mask,
                      title=title2,
                      camera_plot_m=None,
                      palette="ellipsoid")
    plt.savefig(overview_path, dpi=180, bbox_inches='tight'); plt.close(figB)
