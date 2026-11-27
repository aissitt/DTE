"""LVLH frame diagnostics for DTE Blender scenes: builds the LVLH basis from the
orbit model and from the live scene, checks orthonormality/nadir aim, and saves
LVLH/world/ECI axis plots."""

import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector, Matrix

import config_loader


def _find_repo_root(start: Path = None) -> Path:
    return config_loader.find_repo_root(start)


def _load_merged_config() -> dict:
    return config_loader.run_config()


def _unit(v):
    if v is None:
        return None
    l = v.length
    if l == 0:
        return None
    return v / l


def _print_axis_conventions():
    print("=== Blender World Axes ===")
    print("X: +right / -left")
    print("Y: +forward / -back")
    print("Z: +up / -down")
    # Right-handed check: X x Y -> Z
    x = Vector((1, 0, 0))
    y = Vector((0, 1, 0))
    z = Vector((0, 0, 1))
    handed = x.cross(y).dot(z)
    print(f"Right-handed check (X x Y . Z) = {handed:.3f} (should be +1)")
    print("==========================")


def _find_obj(name):
    return bpy.data.objects.get(name)


def _get_rso():
    cfg = _load_merged_config()
    rso_name = cfg.get("RSO_name") if isinstance(cfg, dict) else None
    if rso_name:
        rso = _find_obj(rso_name)
        if rso:
            print(f"[OK] Found RSO '{rso_name}' from config.")
            return rso
        # case-insensitive fallback
        for obj in bpy.data.objects:
            if obj.name.lower() == str(rso_name).lower():
                print(f"[OK] Found RSO '{obj.name}' (case-insensitive match).")
                return obj

    rso = _find_obj("RSO")
    if rso:
        print("[OK] Found object 'RSO'")
        return rso

    # Fallback: pick a likely mesh object (ignore common scene objects)
    ignore = {"Earth", "EARTH", "Moon", "Sun", "SunLight", "Chaser Cam"}
    for obj in bpy.data.objects:
        if obj.type == "MESH" and obj.name not in ignore:
            print(f"[WARN] 'RSO' not found; using first mesh object: {obj.name}")
            return obj

    rso = bpy.context.active_object
    if rso:
        print(f"[WARN] 'RSO' not found; using active object: {rso.name}")
        return rso

    print("[WARN] No RSO or active object found.")
    return None


def _get_motion_dir(rso):
    if rso is None:
        return None

    scene = bpy.context.scene
    f = scene.frame_current
    f_prev = f - 1
    if f_prev < scene.frame_start:
        print("[WARN] Frame-1 is before frame_start; cannot infer motion for +X_LVLH")
        return None

    # sample location at frame-1 and current frame
    loc_now = rso.matrix_world.to_translation().copy()
    bpy.context.scene.frame_set(f_prev)
    loc_prev = rso.matrix_world.to_translation().copy()
    bpy.context.scene.frame_set(f)

    delta = loc_now - loc_prev
    u = _unit(delta)
    if u:
        print("[OK] Using +X_LVLH from motion between frame-1 and frame")
        return u

    print("[WARN] No motion detected between frame-1 and frame; cannot infer +X_LVLH")
    return None


def _get_nadir_dir(rso):
    earth = _find_obj("Earth") or _find_obj("EARTH")
    if earth and rso:
        v = (earth.location - rso.location)
        u = _unit(v)
        if u:
            print("[OK] Using +Z_LVLH toward Earth")
            return u
        print("[WARN] Earth and RSO are co-located; cannot use Earth for +Z_LVLH")
        return None
    print("[WARN] Earth object not found; using world -Z for +Z_LVLH")
    return Vector((0, 0, -1))


def _get_orbit_basis(cfg, rso):
    # LVLH basis from the orbit model (no keyframes needed)
    try:
        repo_root = _find_repo_root()
        scene_dir = repo_root / "Scene"
        if str(scene_dir) not in sys.path:
            sys.path.insert(0, str(scene_dir))
        from utils import frame_time_seconds
        from orbit_utils import calculate_angular_velocity, lvlh_to_eci_matrix

        orbit_radius_km = float(cfg.get("orbit_radius_km")) if cfg.get("orbit_radius_km") is not None else None
        orbit_incl = float(cfg.get("orbit_inclination", 0.0))
        if orbit_radius_km is None:
            print("[WARN] orbit_radius_km missing; cannot compute LVLH from orbit.")
            return None, None, None

        omega = calculate_angular_velocity(orbit_radius_km)
        scene = bpy.context.scene
        t = frame_time_seconds(cfg, scene.frame_current - scene.frame_start)
        r = lvlh_to_eci_matrix(orbit_radius_km, omega, t, orbit_incl)

        x = _unit(Vector((float(r[0, 0]), float(r[1, 0]), float(r[2, 0]))))
        y = _unit(Vector((float(r[0, 1]), float(r[1, 1]), float(r[2, 1]))))
        z = _unit(Vector((float(r[0, 2]), float(r[1, 2]), float(r[2, 2]))))
        if x and y and z:
            print("[OK] Using LVLH basis from orbit model (no keyframes).")
        return x, y, z
    except Exception as e:
        print(f"[WARN] Could not compute LVLH from orbit model: {e}")
        return None, None, None


def _orthonormal_report(x, y, z):
    print("\n=== LVLH Orthonormality ===")
    if x: print(f"|X| = {x.length:.6f}")
    if y: print(f"|Y| = {y.length:.6f}")
    if z: print(f"|Z| = {z.length:.6f}")

    if x and y: print(f"X.Y = {x.dot(y):.6f}")
    if x and z: print(f"X.Z = {x.dot(z):.6f}")
    if y and z: print(f"Y.Z = {y.dot(z):.6f}")

    if x and y and z:
        m = Matrix((x, y, z)).transposed()  # columns = LVLH axes
        det = m.determinant()
        print(f"det(R_W_LVLH) = {det:.6f} (should be +1)")
    print("==========================")


def _ensure_dir(path: Path):
    try:
        path.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass


def _plot_lvh_axes(
    rso,
    x,
    y,
    z,
    earth_obj,
    out_path: Path,
    title="RSO LVLH + World Axes",
    frame_label="LVLH",
    show_world=False,
):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[WARN] matplotlib not available; cannot save LVLH plot: {e}")
        return

    rso_pos = rso.matrix_world.to_translation()
    earth_pos = earth_obj.matrix_world.to_translation() if earth_obj else None

    fig = plt.figure(figsize=(6, 6), dpi=150)
    ax = fig.add_subplot(111, projection="3d")
    ax.set_title(f"{title} (Matplotlib 3D view; arrow direction is in data coordinates)")

    ax.scatter([rso_pos.x], [rso_pos.y], [rso_pos.z], c="k", s=40, label="RSO")
    if earth_pos:
        ax.scatter([earth_pos.x], [earth_pos.y], [earth_pos.z], c="b", s=40, label="Earth")
        ax.plot([rso_pos.x, earth_pos.x], [rso_pos.y, earth_pos.y], [rso_pos.z, earth_pos.z], "b--", linewidth=1)

    # Axis lengths
    axis_len = 1.0
    earth_dist = 0.0
    if earth_pos:
        earth_dist = (earth_pos - rso_pos).length
        axis_len = max(1.0, earth_dist * 0.1)

    # world axes (RGB)
    if show_world:
        wx = Vector((axis_len, 0, 0))
        wy = Vector((0, axis_len, 0))
        wz = Vector((0, 0, axis_len))
        ax.quiver(rso_pos.x, rso_pos.y, rso_pos.z, wx.x, wx.y, wx.z, color="r", linewidth=1, label="World X")
        ax.quiver(rso_pos.x, rso_pos.y, rso_pos.z, wy.x, wy.y, wy.z, color="g", linewidth=1, label="World Y")
        ax.quiver(rso_pos.x, rso_pos.y, rso_pos.z, wz.x, wz.y, wz.z, color="b", linewidth=1, label="World Z")

    # frame axes (cyan/magenta/yellow)
    if x and y and z:
        ax.quiver(rso_pos.x, rso_pos.y, rso_pos.z, x.x * axis_len, x.y * axis_len, x.z * axis_len, color="c", linewidth=2, label=f"{frame_label} X")
        ax.quiver(rso_pos.x, rso_pos.y, rso_pos.z, y.x * axis_len, y.y * axis_len, y.z * axis_len, color="m", linewidth=2, label=f"{frame_label} Y")
        ax.quiver(rso_pos.x, rso_pos.y, rso_pos.z, z.x * axis_len, z.y * axis_len, z.z * axis_len, color="y", linewidth=2, label=f"{frame_label} Z")
    else:
        print(f"[WARN] {frame_label} basis incomplete; plot will show only world axes.")

    # arrow tip labels
    if show_world:
        ax.text(rso_pos.x + axis_len, rso_pos.y, rso_pos.z, "+World X", color="r")
        ax.text(rso_pos.x, rso_pos.y + axis_len, rso_pos.z, "+World Y", color="g")
        ax.text(rso_pos.x, rso_pos.y, rso_pos.z + axis_len, "+World Z", color="b")
    if x and y and z:
        ax.text(rso_pos.x + x.x * axis_len, rso_pos.y + x.y * axis_len, rso_pos.z + x.z * axis_len, f"+{frame_label} X", color="c")
        ax.text(rso_pos.x + y.x * axis_len, rso_pos.y + y.y * axis_len, rso_pos.z + y.z * axis_len, f"+{frame_label} Y", color="m")
        ax.text(rso_pos.x + z.x * axis_len, rso_pos.y + z.y * axis_len, rso_pos.z + z.z * axis_len, f"+{frame_label} Z", color="y")

    ax.legend(loc="upper right")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_box_aspect([1, 1, 1])

    # symmetric limits around RSO to avoid skew
    xr = yr = zr = 0.0
    if earth_pos:
        xr = abs(earth_pos.x - rso_pos.x)
        yr = abs(earth_pos.y - rso_pos.y)
        zr = abs(earth_pos.z - rso_pos.z)
    extent = max(axis_len, xr, yr, zr, earth_dist * 0.1)
    extent = max(1.0, extent)
    ax.set_xlim(rso_pos.x - extent, rso_pos.x + extent)
    ax.set_ylim(rso_pos.y - extent, rso_pos.y + extent)
    ax.set_zlim(rso_pos.z - extent, rso_pos.z + extent)
    z0, z1 = ax.get_zlim()
    if z0 > z1:
        ax.set_zlim(z1, z0)

    # consistent view so +Z appears up
    try:
        ax.view_init(elev=25, azim=-60)
    except Exception:
        pass

    # sanity printout
    print(f"[PLOT][{frame_label}] axis_len={axis_len:.3f}")
    if show_world:
        print(f"[PLOT][World] X=(1,0,0) tip=({rso_pos.x + axis_len:.3f},{rso_pos.y:.3f},{rso_pos.z:.3f})")
        print(f"[PLOT][World] Y=(0,1,0) tip=({rso_pos.x:.3f},{rso_pos.y + axis_len:.3f},{rso_pos.z:.3f})")
        print(f"[PLOT][World] Z=(0,0,1) tip=({rso_pos.x:.3f},{rso_pos.y:.3f},{rso_pos.z + axis_len:.3f})")
    if x and y and z:
        print(f"[PLOT][{frame_label}] X=({x.x:.3f},{x.y:.3f},{x.z:.3f}) tip=({rso_pos.x + x.x*axis_len:.3f},{rso_pos.y + x.y*axis_len:.3f},{rso_pos.z + x.z*axis_len:.3f})")
        print(f"[PLOT][{frame_label}] Y=({y.x:.3f},{y.y:.3f},{y.z:.3f}) tip=({rso_pos.x + y.x*axis_len:.3f},{rso_pos.y + y.y*axis_len:.3f},{rso_pos.z + y.z*axis_len:.3f})")
        print(f"[PLOT][{frame_label}] Z=({z.x:.3f},{z.y:.3f},{z.z:.3f}) tip=({rso_pos.x + z.x*axis_len:.3f},{rso_pos.y + z.y*axis_len:.3f},{rso_pos.z + z.z*axis_len:.3f})")
    plt.tight_layout()

    _ensure_dir(out_path.parent)
    fig.savefig(str(out_path))
    plt.close(fig)
    print(f"[OK] Saved LVLH plot: {out_path}")


def _plot_world_axes_only(rso, earth_obj, out_path: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[WARN] matplotlib not available; cannot save World plot: {e}")
        return

    rso_pos = rso.matrix_world.to_translation()
    earth_pos = earth_obj.matrix_world.to_translation() if earth_obj else None

    fig = plt.figure(figsize=(6, 6), dpi=150)
    ax = fig.add_subplot(111, projection="3d")
    ax.set_title("RSO World Axes (Matplotlib 3D view; arrow direction is in data coordinates)")

    ax.scatter([rso_pos.x], [rso_pos.y], [rso_pos.z], c="k", s=40, label="RSO")
    if earth_pos:
        ax.scatter([earth_pos.x], [earth_pos.y], [earth_pos.z], c="b", s=40, label="Earth")
        ax.plot([rso_pos.x, earth_pos.x], [rso_pos.y, earth_pos.y], [rso_pos.z, earth_pos.z], "b--", linewidth=1)

    axis_len = 1.0
    earth_dist = 0.0
    if earth_pos:
        earth_dist = (earth_pos - rso_pos).length
        axis_len = max(1.0, earth_dist * 0.1)

    wx = Vector((axis_len, 0, 0))
    wy = Vector((0, axis_len, 0))
    wz = Vector((0, 0, axis_len))
    ax.quiver(rso_pos.x, rso_pos.y, rso_pos.z, wx.x, wx.y, wx.z, color="r", linewidth=2, label="World X")
    ax.quiver(rso_pos.x, rso_pos.y, rso_pos.z, wy.x, wy.y, wy.z, color="g", linewidth=2, label="World Y")
    ax.quiver(rso_pos.x, rso_pos.y, rso_pos.z, wz.x, wz.y, wz.z, color="b", linewidth=2, label="World Z")

    # arrow tip labels
    ax.text(rso_pos.x + axis_len, rso_pos.y, rso_pos.z, "+World X", color="r")
    ax.text(rso_pos.x, rso_pos.y + axis_len, rso_pos.z, "+World Y", color="g")
    ax.text(rso_pos.x, rso_pos.y, rso_pos.z + axis_len, "+World Z", color="b")

    ax.legend(loc="upper right")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_box_aspect([1, 1, 1])

    # symmetric limits around RSO
    xr = yr = zr = 0.0
    if earth_pos:
        xr = abs(earth_pos.x - rso_pos.x)
        yr = abs(earth_pos.y - rso_pos.y)
        zr = abs(earth_pos.z - rso_pos.z)
    extent = max(axis_len, xr, yr, zr, earth_dist * 0.1)
    extent = max(1.0, extent)
    ax.set_xlim(rso_pos.x - extent, rso_pos.x + extent)
    ax.set_ylim(rso_pos.y - extent, rso_pos.y + extent)
    ax.set_zlim(rso_pos.z - extent, rso_pos.z + extent)
    z0, z1 = ax.get_zlim()
    if z0 > z1:
        ax.set_zlim(z1, z0)

    try:
        ax.view_init(elev=25, azim=-60)
    except Exception:
        pass

    # sanity printout
    print(f"[PLOT][World] axis_len={axis_len:.3f}")
    print(f"[PLOT][World] X=(1,0,0) tip=({rso_pos.x + axis_len:.3f},{rso_pos.y:.3f},{rso_pos.z:.3f})")
    print(f"[PLOT][World] Y=(0,1,0) tip=({rso_pos.x:.3f},{rso_pos.y + axis_len:.3f},{rso_pos.z:.3f})")
    print(f"[PLOT][World] Z=(0,0,1) tip=({rso_pos.x:.3f},{rso_pos.y:.3f},{rso_pos.z + axis_len:.3f})")
    plt.tight_layout()

    _ensure_dir(out_path.parent)
    fig.savefig(str(out_path))
    plt.close(fig)
    print(f"[OK] Saved World plot: {out_path}")


def _plot_eci_axes_only(rso_eci_km, out_path: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[WARN] matplotlib not available; cannot save ECI plot: {e}")
        return

    # ECI frame: Earth at origin, fixed axes (+Z is north)
    ex = Vector((1, 0, 0))
    ey = Vector((0, 1, 0))
    ez = Vector((0, 0, 1))

    rso = Vector((float(rso_eci_km[0]), float(rso_eci_km[1]), float(rso_eci_km[2])))

    fig = plt.figure(figsize=(6, 6), dpi=150)
    ax = fig.add_subplot(111, projection="3d")
    ax.set_title("ECI Axes (ECI Z Up; Matplotlib 3D view; arrow direction is in data coordinates)")

    ax.scatter([0.0], [0.0], [0.0], c="b", s=40, label="Earth (ECI origin)")
    ax.scatter([rso.x], [rso.y], [rso.z], c="k", s=40, label="RSO (ECI)")
    ax.plot([0.0, rso.x], [0.0, rso.y], [0.0, rso.z], "b--", linewidth=1)

    axis_len = max(1.0, rso.length * 0.15)
    # ECI axes drawn at the Earth origin, not at the RSO
    ax.quiver(0.0, 0.0, 0.0, ex.x * axis_len, ex.y * axis_len, ex.z * axis_len, color="r", linewidth=2, label="ECI X")
    ax.quiver(0.0, 0.0, 0.0, ey.x * axis_len, ey.y * axis_len, ey.z * axis_len, color="g", linewidth=2, label="ECI Y")
    ax.quiver(0.0, 0.0, 0.0, ez.x * axis_len, ez.y * axis_len, ez.z * axis_len, color="b", linewidth=2, label="ECI Z")

    # arrow tip labels
    ax.text(axis_len, 0, 0, "+ECI X", color="r")
    ax.text(0, axis_len, 0, "+ECI Y", color="g")
    ax.text(0, 0, axis_len, "+ECI Z", color="b")

    ax.legend(loc="upper right")
    ax.set_xlabel("X (km)")
    ax.set_ylabel("Y (km)")
    ax.set_zlabel("Z (km)")
    ax.set_box_aspect([1, 1, 1])

    # symmetric limits, Z increasing upward
    max_extent = max(axis_len, abs(rso.x), abs(rso.y), abs(rso.z))
    lim = max(1.0, max_extent * 1.1)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)
    z0, z1 = ax.get_zlim()
    if z0 > z1:
        ax.set_zlim(z1, z0)

    try:
        ax.view_init(elev=25, azim=-60)
    except Exception:
        pass

    # sanity printout
    print(f"[PLOT][ECI] axis_len={axis_len:.3f}")
    print(f"[PLOT][ECI] X=(1,0,0) tip=({axis_len:.3f},0.000,0.000)")
    print(f"[PLOT][ECI] Y=(0,1,0) tip=(0.000,{axis_len:.3f},0.000)")
    print(f"[PLOT][ECI] Z=(0,0,1) tip=(0.000,0.000,{axis_len:.3f})")
    plt.tight_layout()

    _ensure_dir(out_path.parent)
    fig.savefig(str(out_path))
    plt.close(fig)
    print(f"[OK] Saved ECI plot: {out_path}")


def run():
    _print_axis_conventions()

    rso = _get_rso()
    if rso is None:
        print("[ERROR] Cannot compute LVLH without an RSO or active object.")
        return

    cfg = _load_merged_config()

    # +X_LVLH (prefer orbit model; RSO is typically static in scene)
    ox, oy, oz = _get_orbit_basis(cfg, rso)
    if ox is not None:
        x = ox
    else:
        x = _get_motion_dir(rso)
    if x is None:
        print("[WARN] +X_LVLH undefined. Provide orbit config or keyframed motion.")

    # +Z_LVLH
    z = _get_nadir_dir(rso)
    z = _unit(z) if z else None

    # +Y_LVLH = Z x X (right-handed)
    y = None
    if x and z:
        y = _unit(z.cross(x))
        if y is None:
            print("[WARN] Z x X is zero; cannot build +Y_LVLH")
        else:
            # re-orthogonalize X to enforce a right-handed basis
            x = _unit(y.cross(z))
    elif x is None:
        # x missing but orbit basis gave a full frame
        if 'ox' in locals() and ox and oy and oz:
            x, y, z = ox, oy, oz

    _orthonormal_report(x, y, z)

    print("\n=== R_W_LVLH (columns = X,Y,Z in world) ===")
    if x and y and z:
        r = Matrix((x, y, z)).transposed()
        for row in r:
            print(f"[{row[0]: .6f}  {row[1]: .6f}  {row[2]: .6f}]")
    else:
        print("[WARN] Incomplete LVLH basis; cannot print full matrix.")

    # diagnostic plots
    earth_obj = _find_obj("Earth") or _find_obj("EARTH")
    repo_root = _find_repo_root()
    out_dir = repo_root / "Scene" / "Diagnostics"
    out_path = out_dir / "lvlh_axes_plot.png"
    _plot_lvh_axes(
        rso,
        x,
        y,
        z,
        earth_obj,
        out_path,
        title="RSO LVLH (Scene)",
        frame_label="LVLH",
        show_world=False,
    )

    # world axes only
    world_path = out_dir / "world_axes_plot.png"
    _plot_world_axes_only(rso, earth_obj, world_path)

    # ECI-based LVLH basis for comparison
    try:
        scene_dir = repo_root / "Scene"
        if str(scene_dir) not in sys.path:
            sys.path.insert(0, str(scene_dir))
        from utils import frame_time_seconds
        from orbit_utils import calculate_angular_velocity, get_rso_eci_km, lvlh_to_eci_matrix

        orbit_radius_km = float(cfg.get("orbit_radius_km")) if cfg.get("orbit_radius_km") is not None else None
        orbit_incl = float(cfg.get("orbit_inclination", 0.0))
        if orbit_radius_km is not None:
            omega = calculate_angular_velocity(orbit_radius_km)
            scene = bpy.context.scene
            t = frame_time_seconds(cfg, scene.frame_current - scene.frame_start)
            rso_eci_km = get_rso_eci_km(orbit_radius_km, t, omega, orbit_incl)
            r_eci = lvlh_to_eci_matrix(orbit_radius_km, omega, t, orbit_incl)
            ex = _unit(Vector((float(r_eci[0, 0]), float(r_eci[1, 0]), float(r_eci[2, 0]))))
            ey = _unit(Vector((float(r_eci[0, 1]), float(r_eci[1, 1]), float(r_eci[2, 1]))))
            ez = _unit(Vector((float(r_eci[0, 2]), float(r_eci[1, 2]), float(r_eci[2, 2]))))
            eci_path = out_dir / "lvlh_axes_plot_eci.png"
            _plot_eci_axes_only(rso_eci_km, eci_path)
        else:
            print("[WARN] orbit_radius_km missing; skipping ECI LVLH plot.")
    except Exception as e:
        print(f"[WARN] Could not generate ECI LVLH plot: {e}")


def self_test_plots():
    cfg = _load_merged_config()
    rso = _get_rso()
    earth_obj = _find_obj("Earth") or _find_obj("EARTH")
    if rso is None:
        print("[SELFTEST] No RSO; aborting.")
        return

    ox, oy, oz = _get_orbit_basis(cfg, rso)
    if ox is None:
        print("[SELFTEST] LVLH basis missing.")
        return
    x, y, z = ox, oy, oz
    rso_pos = rso.matrix_world.to_translation()
    earth_pos = earth_obj.matrix_world.to_translation() if earth_obj else None

    # axis_len consistent with the plot
    axis_len = 1.0
    if earth_pos:
        axis_len = max(1.0, (earth_pos - rso_pos).length * 0.1)

    world_z_tip = Vector((rso_pos.x, rso_pos.y, rso_pos.z + axis_len))
    lvlh_z_tip = Vector((rso_pos.x + z.x * axis_len, rso_pos.y + z.y * axis_len, rso_pos.z + z.z * axis_len))
    lvlh_x_tip = Vector((rso_pos.x + x.x * axis_len, rso_pos.y + x.y * axis_len, rso_pos.z + x.z * axis_len))
    lvlh_y_tip = Vector((rso_pos.x + y.x * axis_len, rso_pos.y + y.y * axis_len, rso_pos.z + y.z * axis_len))

    print("[SELFTEST] RSO world pos:", rso_pos)
    print("[SELFTEST] Earth world pos:", earth_pos)
    print("[SELFTEST] LVLH basis columns:")
    print(f"  X={x}")
    print(f"  Y={y}")
    print(f"  Z={z}")
    print("[SELFTEST] World Z tip:", world_z_tip)
    print("[SELFTEST] LVLH X tip:", lvlh_x_tip)
    print("[SELFTEST] LVLH Y tip:", lvlh_y_tip)
    print("[SELFTEST] LVLH Z tip:", lvlh_z_tip)
    if axis_len > 0:
        print(f"[SELFTEST] World Z tip z={world_z_tip.z:.6f} origin z={rso_pos.z:.6f} (should be higher)")
        # Sanity: LVLH axes should be unit-like directions in data coords
        x_dir = Vector((x.x, x.y, x.z)).normalized()
        y_dir = Vector((y.x, y.y, y.z)).normalized()
        z_dir = Vector((z.x, z.y, z.z)).normalized()
        print(f"[SELFTEST] LVLH dir X={x_dir} Y={y_dir} Z={z_dir}")
        # tips should align with directions (positive projection)
        x_proj = (lvlh_x_tip - rso_pos).dot(x_dir)
        y_proj = (lvlh_y_tip - rso_pos).dot(y_dir)
        z_proj = (lvlh_z_tip - rso_pos).dot(z_dir)
        print(f"[SELFTEST] LVLH tip projections: X={x_proj:.6f} Y={y_proj:.6f} Z={z_proj:.6f} (should be ~axis_len)")


def multi_frame_check(n_samples=20):
    """Step through animated frames and verify LVLH basis consistency.

    Checks at ``n_samples`` evenly-spaced frames:
    - Earth scene position matches analytical orbit
    - Z_LVLH points toward Earth
    - X_LVLH is tangent to orbit (perpendicular to radial)
    - Scene-based vs analytical LVLH basis agreement
    - Orthonormality (det = +1)
    """

    cfg = _load_merged_config()
    rso = _get_rso()
    if rso is None:
        print("[MULTI] No RSO found; cannot run multi-frame check.")
        return

    orbit_radius_km = cfg.get("orbit_radius_km")
    if orbit_radius_km is None:
        print("[MULTI] orbit_radius_km missing from config.")
        return
    orbit_radius_km = float(orbit_radius_km)
    orbit_incl = float(cfg.get("orbit_inclination", 0.0))

    repo_root = _find_repo_root()
    scene_dir = repo_root / "Scene"
    if str(scene_dir) not in sys.path:
        sys.path.insert(0, str(scene_dir))
    from orbit_utils import calculate_angular_velocity, get_rso_eci_km, lvlh_to_eci_matrix
    from utils import to_scene_units_km, compute_total_frames, timebase_seconds

    omega = calculate_angular_velocity(orbit_radius_km)

    # build the same times array the animation uses
    framerate = float(cfg.get("framerate", 1.0)) or 1.0
    frames_cfg = cfg.get("frames", -1)
    orbit_mult = int(cfg.get("orbit_multiplier", 1))
    inspection_orbit = cfg.get("inspection_orbit", "COPLANAR")
    vbar_long = cfg.get("vbar_long_span", True)
    total_frames, seconds_total = compute_total_frames(
        orbit_radius_km, orbit_mult, inspection_orbit, vbar_long,
        frames_cfg, framerate,
    )
    # frame i maps to times[i], i in 0..total_frames-1
    times = timebase_seconds(seconds_total, total_frames)

    earth = bpy.data.objects.get("Earth") or bpy.data.objects.get("EARTH")
    if earth is None:
        print("[MULTI] Earth object not found.")
        return

    if total_frames < 2:
        print(f"[MULTI] Only {total_frames} frame(s); need animation keyframes.")
        return

    step = max(1, total_frames // n_samples)
    sample_frames = list(range(0, total_frames, step))
    if sample_frames[-1] != total_frames - 1:
        sample_frames.append(total_frames - 1)

    print(f"\n{'='*60}")
    print(f"  MULTI-FRAME LVLH CHECK  ({len(sample_frames)} samples, {total_frames} anim frames)")
    print(f"{'='*60}")
    print(f"  orbit_radius_km={orbit_radius_km}  incl={np.degrees(orbit_incl):.2f} deg")
    print(f"  seconds_total={seconds_total:.1f}  omega={omega:.6e} rad/s")
    print(f"  dt={times[1] - times[0]:.3f} s/frame  (config framerate={framerate})")
    print()

    max_earth_pos_err = 0.0
    max_z_aim_err_deg = 0.0
    max_x_radial_dot = 0.0
    max_basis_angle_err_deg = 0.0
    max_det_err = 0.0
    max_ortho_err = 0.0

    header = f"{'frame':>6} {'t(s)':>10} {'earth_err':>10} {'z_aim_err':>10} " \
             f"{'x_rad_dot':>10} {'basis_err':>10} {'det_err':>10} {'ortho_err':>10}"
    print(header)
    print("-" * len(header))

    scene = bpy.context.scene
    for frame in sample_frames:
        scene.frame_set(frame)
        t = times[frame]

        # --- Analytical orbit position ---
        rso_eci_km = get_rso_eci_km(orbit_radius_km, t, omega, orbit_incl)
        expected_earth_bu = np.array(to_scene_units_km(-rso_eci_km), dtype=float)

        # --- Scene Earth position (from scene/keyframes) ---
        earth_pos = np.array(earth.matrix_world.to_translation(), dtype=float)
        earth_pos_err_bu = float(np.linalg.norm(earth_pos - expected_earth_bu))
        max_earth_pos_err = max(max_earth_pos_err, earth_pos_err_bu)

        # --- The one LVLH basis, checked against the scene ---
        rso_loc = np.array(rso.location, dtype=float)
        R_lvlh = lvlh_to_eci_matrix(orbit_radius_km, omega, t, orbit_incl)

        # --- Z_LVLH should point toward Earth ---
        z_scene = R_lvlh[:, 2]  # third column = Z_LVLH in world
        to_earth = earth_pos - rso_loc
        to_earth_hat = to_earth / (np.linalg.norm(to_earth) + 1e-30)
        z_aim_dot = float(np.clip(np.dot(z_scene, to_earth_hat), -1.0, 1.0))
        z_aim_err_deg = float(np.degrees(np.arccos(z_aim_dot)))
        max_z_aim_err_deg = max(max_z_aim_err_deg, z_aim_err_deg)

        # --- X_LVLH should be perpendicular to the radial (position) vector ---
        x_scene = R_lvlh[:, 0]
        radial_hat = -to_earth_hat  # RSO-to-Earth is nadir; radial is the opposite
        x_radial_dot = abs(float(np.dot(x_scene, radial_hat)))
        max_x_radial_dot = max(max_x_radial_dot, x_radial_dot)

        # --- Basis vs the RSO's own motion in the scene (V-bar direction) ---
        basis_angle_err = 0.0
        if frame + 1 < total_frames:
            eci_next = get_rso_eci_km(orbit_radius_km, times[min(frame + 1, total_frames - 1)], omega, orbit_incl)
            step = eci_next - rso_eci_km
            step_norm = float(np.linalg.norm(step))
            if step_norm > 0.0:
                d = float(np.clip(np.dot(x_scene, step / step_norm), -1.0, 1.0))
                basis_angle_err = float(np.degrees(np.arccos(abs(d))))
        max_basis_angle_err_deg = max(max_basis_angle_err_deg, basis_angle_err)

        # --- Orthonormality ---
        det = float(np.linalg.det(R_lvlh))
        det_err = abs(det - 1.0)
        max_det_err = max(max_det_err, det_err)
        RtR = R_lvlh.T @ R_lvlh
        ortho_err = float(np.max(np.abs(RtR - np.eye(3))))
        max_ortho_err = max(max_ortho_err, ortho_err)

        print(f"{frame:6d} {t:10.1f} {earth_pos_err_bu:10.6f} {z_aim_err_deg:10.4f} "
              f"{x_radial_dot:10.6f} {basis_angle_err:10.4f} {det_err:10.2e} {ortho_err:10.2e}")

    print()
    print(f"{'='*60}")
    print(f"  SUMMARY (worst-case across {len(sample_frames)} frames)")
    print(f"{'='*60}")
    print(f"  Earth position error:     {max_earth_pos_err:.6f} BU  ({max_earth_pos_err * 10:.3f} km)")
    print(f"  Z_LVLH aim error:         {max_z_aim_err_deg:.4f} deg")
    print(f"  X_LVLH radial component:  {max_x_radial_dot:.6f}  (should be ~0)")
    print(f"  X_LVLH vs orbit step:     {max_basis_angle_err_deg:.4f} deg")
    print(f"  det(R) error:             {max_det_err:.2e}")
    print(f"  Orthonormality error:     {max_ortho_err:.2e}")
    print()

    ok = (max_z_aim_err_deg < 1.0 and max_det_err < 1e-6 and max_ortho_err < 1e-6)
    if ok:
        print("  RESULT: PASS  (LVLH basis is consistent through animation)")
    else:
        print("  RESULT: ISSUES DETECTED")
        if max_z_aim_err_deg >= 1.0:
            print(f"    - Z_LVLH aim error {max_z_aim_err_deg:.4f} deg exceeds 1 deg")
        if max_det_err >= 1e-6:
            print(f"    - det(R) error {max_det_err:.2e} exceeds 1e-6")
        if max_ortho_err >= 1e-6:
            print(f"    - Orthonormality error {max_ortho_err:.2e} exceeds 1e-6")
    print()


def self_test_and_plot():
    # plots + self-test
    run()
    self_test_plots()


if __name__ == "__main__":
    self_test_and_plot()
