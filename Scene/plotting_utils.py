"""Plotting helpers for DTE: orbit visualization, shadow cones, and POI coverage."""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os


# keep x/y/z scales comparable so the spacecraft isn't squashed
def _set_axes_equal(ax):
    xs, ys, zs = ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()
    xmid, ymid, zmid = (sum(xs)/2, sum(ys)/2, sum(zs)/2)
    max_range = max(xs[1]-xs[0], ys[1]-ys[0], zs[1]-zs[0]) / 2
    ax.set_xlim3d([xmid - max_range, xmid + max_range])
    ax.set_ylim3d([ymid - max_range, ymid + max_range])
    ax.set_zlim3d([zmid - max_range, zmid + max_range])

from utils import (
    MU, EARTH_RADIUS_KM, rotation_matrix_from_vectors, get_orbit_duration
)

from orbit_utils import (
    generate_orbits, classify_shadow, SUN_RADIUS_KM, MEAN_SUN_DISTANCE_KM
)

def plot_shadow_cones(ax3d, sun_hat, blender_scene_scale=10):
    """Draw umbra and penumbra shadow cones on a 3D axis.

    sun_hat: unit vector from Earth to Sun. blender_scene_scale: km per BU.
    """
    sun_hat = np.array(sun_hat)
    earth_radius = EARTH_RADIUS_KM / blender_scene_scale
    sun_radius   = SUN_RADIUS_KM / blender_scene_scale
    sun_dist     = MEAN_SUN_DISTANCE_KM / blender_scene_scale

    umbra_angle    = np.arctan((sun_radius - earth_radius) / sun_dist)
    penumbra_angle = np.arctan((sun_radius + earth_radius) / sun_dist)

    cone_length = earth_radius * 10
    axis = -sun_hat / np.linalg.norm(sun_hat)
    tip = np.zeros(3)  # Earth's center

    # shared rotation: +Z to the shadow axis
    R = rotation_matrix_from_vectors(np.array([0, 0, 1]), axis)

    def plot_cone(angle, color, alpha, label=None):
        n_theta = 60
        n_h = 30
        theta = np.linspace(0, 2 * np.pi, n_theta)
        h = np.linspace(0, cone_length, n_h)
        theta_grid, h_grid = np.meshgrid(theta, h)
        r_grid = h_grid * np.tan(angle)
        x = r_grid * np.cos(theta_grid)
        y = r_grid * np.sin(theta_grid)
        z = h_grid
        # flatten to (N, 3), rotate onto the shadow axis
        xyz = np.stack([x, y, z], axis=-1).reshape(-1, 3)
        xyz_rot = (R @ xyz.T).T
        x_rot = xyz_rot[:, 0].reshape(n_h, n_theta) + tip[0]
        y_rot = xyz_rot[:, 1].reshape(n_h, n_theta) + tip[1]
        z_rot = xyz_rot[:, 2].reshape(n_h, n_theta) + tip[2]
        ax3d.plot_surface(x_rot, y_rot, z_rot, color=color, alpha=alpha, linewidth=0, shade=True, label=label)

    # Umbra cone (navy)
    plot_cone(umbra_angle, 'navy', 0.18, label='Umbra cone')
    # Penumbra cone (purple, slightly more transparent)
    plot_cone(penumbra_angle, 'purple', 0.10, label='Penumbra cone')

    # shadow axis
    ax3d.quiver(tip[0], tip[1], tip[2], axis[0], axis[1], axis[2], length=cone_length*1.1, color='k', linewidth=1.5, arrow_length_ratio=0.08)

    # circle at the umbra cone base, for reference
    base_h = cone_length
    base_r = base_h * np.tan(umbra_angle)
    circle_theta = np.linspace(0, 2 * np.pi, 100)
    base_circle = np.stack([base_r * np.cos(circle_theta), base_r * np.sin(circle_theta), np.full_like(circle_theta, base_h)], axis=-1)
    base_circle_rot = (R @ base_circle.T).T + tip
    ax3d.plot(base_circle_rot[:, 0], base_circle_rot[:, 1], base_circle_rot[:, 2], color='navy', alpha=0.5, linewidth=1.5)

    # annotate cone angles
    ax3d.text(tip[0], tip[1], tip[2] + earth_radius * 1.2, f'Umbra: {np.degrees(umbra_angle):.3f}°\nPenumbra: {np.degrees(penumbra_angle):.3f}°', color='k', fontsize=8)

def plot_orbit_3d_and_lvlh_2d(chaser_eci_list, chaser_lvlh_list, shadow_type_list, sun_hat, output_path=None, scale=10):
    """Combined 3D ECI + 2D LVLH orbit plot, colored by shadow condition.

    chaser_eci_list / chaser_lvlh_list: chaser positions (BU).
    shadow_type_list: per-position shadow state. sun_hat: Earth->Sun unit vector.
    scale: km per BU.
    """
    chaser_eci = np.array(chaser_eci_list)
    chaser_lvlh = np.array(chaser_lvlh_list)
    color_map = {'sunlight': 'red', 'penumbra': 'purple', 'umbra': 'blue'}

    fig = plt.figure(figsize=(16, 8))

    # 3D ECI subplot
    ax3d = fig.add_subplot(1, 2, 1, projection='3d')
    for i in range(len(chaser_eci) - 1):
        xs = chaser_eci[i:i+2, 0]
        ys = chaser_eci[i:i+2, 1]
        zs = chaser_eci[i:i+2, 2]
        color = color_map[shadow_type_list[i]]
        ax3d.plot(xs, ys, zs, color=color)

    # Earth sphere at origin (ECI frame)
    earth_radius = EARTH_RADIUS_KM / scale
    u, v = np.linspace(0, 2*np.pi, 100), np.linspace(0, np.pi, 100)
    x = earth_radius * np.outer(np.cos(u), np.sin(v))
    y = earth_radius * np.outer(np.sin(u), np.sin(v))
    z = earth_radius * np.outer(np.ones(np.size(u)), np.cos(v))
    ax3d.plot_surface(x, y, z, color='lightblue', alpha=0.3)

    # Shadow cones at origin (Earth center)
    plot_shadow_cones(ax3d, sun_hat, scale)

    ax3d.quiver(0, 0, 0, *sun_hat, length=earth_radius*5, color='gold', linewidth=2)
    ax3d.set_title("Chaser Orbit in ECI (3D)\n(Chaser plotted, Earth at origin)")
    ax3d.set_xlabel("X [BU]")
    ax3d.set_ylabel("Y [BU]")
    ax3d.set_zlabel("Z [BU]")
    ax3d.set_box_aspect([1, 1, 1])

    # 2D LVLH subplot
    ax2d = fig.add_subplot(1, 2, 2)
    for i in range(len(chaser_lvlh) - 1):
        x = chaser_lvlh[i:i+2, 0]
        z = chaser_lvlh[i:i+2, 2]
        color = color_map[shadow_type_list[i]]
        ax2d.plot(x, z, color=color, linewidth=1.5)

    ax2d.set_title("Chaser Orbit in LVLH (x–z plane)\n(Chaser plotted)")
    ax2d.set_xlabel("x [BU] (along-track)")
    ax2d.set_ylabel("z [BU] (radial)")
    ax2d.axhline(0, color='gray', linestyle='--', linewidth=0.5)
    ax2d.axvline(0, color='gray', linestyle='--', linewidth=0.5)
    ax2d.set_aspect('equal')
    ax2d.grid(True)

    legend_patches = [
        mpatches.Patch(color='red', label='Sunlight'),
        mpatches.Patch(color='purple', label='Penumbra'),
        mpatches.Patch(color='blue', label='Umbra')
    ]
    ax2d.legend(handles=legend_patches)

    if output_path is None:
        output_path = os.path.join(".", "orbit_combined_plot.png")
        
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"[PLOT SAVED] {output_path}")

def plot_lvlh_orbits_comparison(orbit_radius_km, total_frames=None, offsets=[20, 50, 100], orbit_types=None, output_path="lvlh_orbits_comparison.png", framerate=1):
    """Side-by-side plots of the different inspection orbit types.

    total_frames: if None, derived from framerate * orbit_duration; otherwise times
    are spread evenly across this many frames.
    offsets: inspection distances (m). orbit_types: which orbits to compare.
    """
    if orbit_types is None:
        orbit_types = ['COPLANAR', 'VBAR', 'NMC', 'CORKSCREW']
    omega = np.sqrt(MU / orbit_radius_km**3)
    if total_frames is None:
        # baseline frame count off one COPLANAR period; VBAR uses the longer 4pi/omega span below
        seconds_total = get_orbit_duration(orbit_radius_km, 1, 'COPLANAR')
        total_frames = int(max(1, round(seconds_total * framerate)))

    color_map = {
        'COPLANAR': 'green',
        'VBAR': 'blue',
        'NMC': 'purple',
        'CORKSCREW': 'orange'
    }
    label_map = {
        'COPLANAR': 'CC',
        'VBAR': 'V-bar',
        'NMC': 'NMC',
        'CORKSCREW': 'Corkscrew'
    }

    fig, axes = plt.subplots(1, len(orbit_types), figsize=(16, 4), squeeze=False)
    axes = axes[0]

    for idx, orbit_type in enumerate(orbit_types):
        if orbit_type == 'VBAR':
            times = np.linspace(0, 4 * np.pi / omega, total_frames, endpoint=False)
        else:
            times = np.linspace(0, 2 * np.pi / omega, total_frames, endpoint=False)
        
        ax = axes[idx]
        for offset in offsets:
            x, y, z = generate_orbits(orbit_type, times, omega, offset)
            ax.plot(x, z, color=color_map[orbit_type], label=f"{label_map[orbit_type]} ({offset}m)")
        
        # Mark the RSO position at origin
        ax.plot(0, 0, 'ro', label="RSO")
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Z (m)")
        ax.set_title(f"{label_map[orbit_type]} Orbit" if orbit_type != 'CORKSCREW' else "Corkscrew Orbit")
        ax.legend()
        ax.grid(True)
        ax.set_aspect('equal')

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close(fig)
    print(f"[PLOT SAVED] {output_path}")

def test_shadow_conditions():
    """Sanity-check umbra/penumbra classification against hand-picked positions.

    classify_shadow takes (earth_pos_scene, rso_to_sun_hat), where earth_pos_scene
    is Earth relative to the RSO at origin. Test cases are written as RSO-from-Earth
    positions, so earth_pos = -rso_pos.
    """
    print("\n=== TESTING SHADOW CONDITIONS ===")

    # Sun direction from RSO toward Sun: pointing in +X
    sun_hat = np.array([1.0, 0.0, 0.0])

    # (rso_x, rso_y, rso_z) in Earth-centred coords; earth_pos = -(...) goes to classify_shadow
    test_cases = [
        # [rso_x, rso_y, rso_z, expected, description]
        [-800, 0, 0, 'umbra', 'Directly behind Earth, on shadow axis'],
        [-800, 635, 0, 'penumbra', 'Behind Earth, in penumbra zone (635 BU from axis)'],
        [-800, 645, 0, 'sunlight', 'Behind Earth, outside penumbra'],
        [-1000, 0, 0, 'umbra', 'Far behind Earth, on shadow axis'],
        [-1000, 635, 0, 'penumbra', 'Far behind Earth, in penumbra zone (635 BU from axis)'],
        [-1000, 645, 0, 'sunlight', 'Far behind Earth, outside shadow'],
        [-800, 630, 0, 'umbra', 'Behind Earth, just inside umbra edge'],
        [-800, 638, 0, 'penumbra', 'Behind Earth, in narrow penumbra'],
        [800, 0, 0, 'sunlight', 'In front of Earth (day side)'],
        [0, 800, 0, 'sunlight', 'Beside Earth (day side)'],
    ]

    for i, (x, y, z, expected, description) in enumerate(test_cases):
        earth_pos = -np.array([x, y, z], dtype=float)
        result = classify_shadow(earth_pos, sun_hat)
        status = "pass" if result == expected else "FAIL"
        print(f"{status} Test {i+1}: {description}")
        print(f"   RSO position (old): ({x}, {y}, {z}) BU")
        print(f"   Earth pos (scene):  ({earth_pos[0]}, {earth_pos[1]}, {earth_pos[2]}) BU")
        print(f"   Expected: {expected}, Got: {result}")
        if result != expected:
            print("   *** MISMATCH! ***")
        print()

    print("=== SHADOW TEST COMPLETE ===\n")


def plot_poi_coverage(ax3d,
                      poi_plot_m: np.ndarray,
                      covered_mask: np.ndarray,
                      *,
                      title: str = "POI Coverage",
                      camera_plot_m: np.ndarray = None,
                      camera_x_every: int = 8,      # 'x' marker every N poses
                      palette: str = "ellipsoid",   # covered=red, uncovered=blue
                      hits_per_poi: np.ndarray = None,
                      view=(20, -60)):
    """Scatter-plot POIs in the world frame, ellipsoid-style.

    palette='ellipsoid' -> covered red, uncovered blue. hits_per_poi: if given, draw
    a heatmap instead. camera_plot_m: world-space camera positions to overlay.
    """
    poi_plot_m = np.asarray(poi_plot_m, np.float32)
    covered_mask = np.asarray(covered_mask, bool)

    # Heatmap when hits provided
    if hits_per_poi is not None:
        hp = np.asarray(hits_per_poi)
        sc = ax3d.scatter(poi_plot_m[:,0], poi_plot_m[:,1], poi_plot_m[:,2], c=hp, s=4, alpha=0.9)
        cb = plt.colorbar(sc, ax=ax3d, shrink=0.6, pad=0.05)
        cb.set_label("Hits per POI")
    else:
        unseen = poi_plot_m[~covered_mask]
        seen   = poi_plot_m[ covered_mask]
        if palette == "ellipsoid":
            col_seen, col_unseen = "red", "blue"
            lab_seen, lab_unseen = "Covered", "Uncovered"
        else:
            col_seen, col_unseen = "blue", "red"
            lab_seen, lab_unseen = "Seen", "Unseen"
        if unseen.size:
            ax3d.scatter(unseen[:,0], unseen[:,1], unseen[:,2], s=22, alpha=0.9, c=col_unseen, label=lab_unseen)
        if seen.size:
            ax3d.scatter(seen[:,0], seen[:,1], seen[:,2], s=22, alpha=0.9, c=col_seen, label=lab_seen)

    # Cameras overlay (lines from camera to RSO center + subsampled 'x' markers)
    if camera_plot_m is not None and len(camera_plot_m):
        P = np.asarray(camera_plot_m, np.float32)
        # Draw dashed lines from each camera to the RSO center (origin in these plot coords)
        origin = np.zeros(3, dtype=P.dtype)
        for i in range(len(P)):
            ax3d.plot([P[i,0], origin[0]], [P[i,1], origin[1]], [P[i,2], origin[2]], c="red", lw=0.8, ls="--", alpha=0.6)
        # subsample 'x' markers so plot remains readable for long trajectories
        idx = np.arange(0, len(P), max(1, int(camera_x_every)))
        if idx[-1] != len(P) - 1:
            idx = np.r_[idx, len(P) - 1]
        Q = P[idx]
        ax3d.scatter(Q[:,0], Q[:,1], Q[:,2], s=36, c="red", marker="x", alpha=0.9)

    ax3d.set_title(title)
    ax3d.set_xlabel("X [m]"); ax3d.set_ylabel("Y [m]"); ax3d.set_zlabel("Z [m]")
    ax3d.view_init(elev=view[0], azim=view[1])
    _set_axes_equal(ax3d)
    try:
        ax3d.legend(loc="best", fontsize=8)
    except Exception:
        pass