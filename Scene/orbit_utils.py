"""Orbital mechanics and coordinate transforms for DTE: Clohessy-Wiltshire
relative motion, LVLH/ECI frames, inspection-orbit generation, and eclipse
(shadow) classification."""

import numpy as np

EARTH_RADIUS_KM = 6371.0
MU = 398600.4418  # Earth's gravitational parameter in km^3/s^2
SUN_RADIUS_KM = 695700.0
MEAN_SUN_DISTANCE_KM = 149_597_870.7  # 1 AU
SIDEREAL_DAY_S = 23.9344696 * 3600.0
EARTH_ROTATION_RATE_RAD_S = 2.0 * np.pi / SIDEREAL_DAY_S


# ======================
# ORBITAL MECHANICS
# ======================

def generate_orbits(orbit_type, times, omega, delta_x, z0=0):
    """Inspection orbit from Clohessy-Wiltshire dynamics.

    orbit_type: COPLANAR | VBAR | NMC | CORKSCREW.
    times: time array (s). omega: mean motion (rad/s).
    delta_x: standoff distance (m).
    z0: initial radial offset (m, LVLH +Z, toward the Earth). The along-track velocity
        gains 2 omega z0, which cancels the drift a radial offset would otherwise add, so
        a closed pattern stays closed and V-bar keeps its designed drift rate.
    Returns (x, y, z) position arrays in meters, in the LVLH frame.
    """
    vx = 2 * omega * z0
    if orbit_type == 'COPLANAR':
        return CW(times, -delta_x, 0, z0, vx, 0, 0, omega)
    elif orbit_type == 'VBAR':
        return CW(times, -delta_x / 2, 0, z0, vx - omega * delta_x / (6 * np.pi), 0, 0, omega)
    elif orbit_type == 'NMC':
        return CW(times, -delta_x / 2, 0, z0, vx, 0, omega * delta_x / 4, omega)
    elif orbit_type == 'CORKSCREW':
        inclination = 45 * np.pi / 180
        return CW(times, -delta_x, 0, z0, vx, delta_x * omega * np.sin(inclination), -delta_x * omega * np.sin(inclination), omega)
    else:
        raise ValueError(f"Unknown orbit type: {orbit_type}")

def CW(t, x0, y0, z0, x0dot, y0dot, z0dot, omega):
    """Closed-form Clohessy-Wiltshire relative motion; returns (x, y, z) at time t.

    Initial position/velocity are in the LVLH frame (x along-track, y cross-track,
    z radial). t in s, omega in rad/s.
    """
    x = (4 * x0dot / omega - 6 * z0) * np.sin(omega * t) - 2 * z0dot / omega * np.cos(omega * t) + (6 * omega * z0 - 3 * x0dot) * t + (x0 + 2 * z0dot / omega)
    y = y0 * np.cos(omega * t) + (y0dot / omega) * np.sin(omega * t)
    z = (2 * x0dot / omega - 3 * z0) * np.cos(omega * t) + z0dot / omega * np.sin(omega * t) + (4 * z0 - 2 * x0dot / omega)
    return x, y, z


# ======================
# COORDINATE TRANSFORMATIONS
# ======================

def get_rso_eci_km(orbit_radius_km, t, omega, orbit_inclination=0.0):
    """RSO position in ECI (km) at time t on the circular-orbit model.

    orbit_inclination in radians. This is also where the Earth is placed in the scene,
    at -r, so it fixes the geometry the whole pipeline works in.
    """
    theta = omega * t
    return np.array([
        orbit_radius_km * np.cos(theta),
        orbit_radius_km * np.sin(theta) * np.cos(orbit_inclination),
        orbit_radius_km * np.sin(theta) * np.sin(orbit_inclination)
    ])


def rso_eci_state_km(orbit_radius_km, omega, t, orbit_inclination=0.0):
    """RSO ECI position (km) and velocity (km/s) at time t on the circular-orbit model.

    The position is get_rso_eci_km and the velocity is its time derivative, so the orbit
    the Earth is placed from and the frame the cameras are placed in stay consistent.
    """
    theta = omega * t
    r_km = get_rso_eci_km(orbit_radius_km, t, omega, orbit_inclination)
    v_km_s = orbit_radius_km * omega * np.array([
        -np.sin(theta),
        np.cos(theta) * np.cos(orbit_inclination),
        np.cos(theta) * np.sin(orbit_inclination),
    ])
    return r_km, v_km_s


def lvlh_to_eci_matrix(orbit_radius_km, omega, t, orbit_inclination=0.0):
    """LVLH->ECI rotation (3x3) at time t; columns are the LVLH axes in ECI.

    X is along-track (velocity), Y is cross-track (the negative orbit normal) and Z is
    nadir. The scene shares the ECI axes, since the RSO sits at the origin and Earth is
    keyframed at -r_ECI, so the same matrix takes LVLH into Blender world coordinates.

    This is the only LVLH construction in the pipeline: camera placement, the LVLH and
    body pose exports and the diagnostics all call it, so the basis a camera is placed
    with and the basis its pose is exported in cannot drift apart. Reading nadir from the
    scene and along-track from a zero-inclination model, as earlier code did, gives a
    non-orthogonal basis at any nonzero inclination.
    """
    r_km, v_km_s = rso_eci_state_km(orbit_radius_km, omega, t, orbit_inclination)
    z_lvlh = -r_km / np.linalg.norm(r_km)
    x_lvlh = v_km_s - np.dot(v_km_s, z_lvlh) * z_lvlh
    x_lvlh = x_lvlh / np.linalg.norm(x_lvlh)
    y_lvlh = np.cross(z_lvlh, x_lvlh)
    return np.column_stack([x_lvlh, y_lvlh, z_lvlh])


# ======================
# SHADOW CLASSIFICATION
# ======================

def classify_shadow(earth_pos_scene, light_source_dir,
                    earth_radius_km=EARTH_RADIUS_KM, sun_radius_km=SUN_RADIUS_KM,
                    sun_dist_km=MEAN_SUN_DISTANCE_KM, blender_scale_km_per_unit=10):
    """Eclipse state of the RSO: 'sunlight', 'penumbra', or 'umbra'.

    Decided by the angular overlap of the Earth disk and the Sun disk as seen
    from the RSO.

    earth_pos_scene: Earth center relative to RSO, in BU (to_scene_units_km(-eci_km)).
    light_source_dir: unit vector from the RSO toward the Sun (rso_to_sun_hat).
    earth_radius_km / sun_radius_km / sun_dist_km: physical sizes and distance (km).
    blender_scale_km_per_unit: km per BU (default 10).
    """
    earth_pos = np.array(earth_pos_scene, dtype=float)
    sun_dir   = np.array(light_source_dir, dtype=float)
    sun_dir   = sun_dir / np.linalg.norm(sun_dir)

    earth_dist_bu = np.linalg.norm(earth_pos)
    if earth_dist_bu < 1e-10:
        return 'sunlight'

    earth_dir = earth_pos / earth_dist_bu

    # Angular radius of the Earth disk from the RSO
    earth_radius_bu = earth_radius_km / blender_scale_km_per_unit
    if earth_radius_bu >= earth_dist_bu:
        return 'umbra'                              # Inside Earth (degenerate)
    alpha_earth = np.arcsin(earth_radius_bu / earth_dist_bu)

    # Angular radius of the Sun disk (orbit radius << Sun distance)
    alpha_sun = np.arcsin(min(sun_radius_km / sun_dist_km, 1.0))

    # Angular separation between Earth center and Sun, from the RSO
    cos_sep = np.clip(np.dot(earth_dir, sun_dir), -1.0, 1.0)
    sep     = np.arccos(cos_sep)

    if sep >= alpha_earth + alpha_sun:
        result = 'sunlight'        # Disks don't overlap
    elif sep <= abs(alpha_earth - alpha_sun):
        result = 'umbra'           # Earth fully covers the Sun
    else:
        result = 'penumbra'        # Partial overlap
    return result


# ======================
# ORBITAL ANALYSIS
# ======================

def calculate_orbital_period(orbit_radius_km):
    """Circular orbital period (s) from Kepler's third law."""
    return 2 * np.pi * np.sqrt(orbit_radius_km**3 / MU)

def calculate_angular_velocity(orbit_radius_km):
    """Circular mean motion (rad/s)."""
    return np.sqrt(MU / orbit_radius_km**3)

