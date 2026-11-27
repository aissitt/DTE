"""Beta-dependent body orientation for satellites whose attitude law depends on the Sun.

Some spacecraft fly one of two orientations depending on the solar beta angle (the angle
between the Sun direction and the orbit plane). ICESat and ICESat-2 fly "airplane" (solar
array axis across the orbit plane) at low |beta| and yaw 90 deg into "sailboat" (array
axis in the orbit plane) above a threshold. A CAD/Sat_Dimensions.json entry describes this
with

    "AttitudeModesDeg": {"airplane": [rx, ry, rz], "sailboat": [rx, ry, rz]},
    "SailboatAboveBetaDeg": 32

where each rotation is the XYZ Euler body rotation (deg) that import_objects bakes into
the mesh, as BodyRotationDeg does for a fixed orientation. A mode may have a
"<mode>_negative_beta" variant for spacecraft that yaw 180 deg when beta changes sign
(ICESat-2 keeps its single wing on the sunward side and its radiator in shade); it is
used when beta < 0. A mode the entry does not define is an error, not a silent default. The run config key
rso_array_mode ("auto", "airplane" or "sailboat") overrides the choice; "auto" picks by
|beta| at the first frame. Blender-free, so dte and the tests use the same rule.
"""

import math
from pathlib import Path

import numpy as np

import orbit_utils

MODES = ("airplane", "sailboat")


def beta_deg(cfg, root):
    """Solar beta angle (deg) at the first frame of a run, or None if it cannot be computed."""
    if str(cfg.get("inspection_orbit", "")).upper() == "EPHEMERIS_CSV":
        try:
            import mission_csv
            d = mission_csv.load_mission_csv(cfg["ephemeris_csv"])
            r, v, sun = d["target_pos_km"][0], d["target_vel_kms"][0], d["sun_pos_km"][0]
        except Exception:
            return None
    else:
        try:
            from skyfield.api import load
            from skyfield.jpllib import SpiceKernel
            radius = float(cfg["orbit_radius_km"])
            omega = orbit_utils.calculate_angular_velocity(radius)
            r, v = orbit_utils.rso_eci_state_km(radius, omega, 0.0, float(cfg.get("orbit_inclination", 0.0)))
            eph = SpiceKernel(str(Path(root) / cfg.get("ephemeris_file", "Skyfield/de430t.bsp")))
            date, clock = str(cfg["start_time"]).split(" ")
            y, mo, dd = (int(x) for x in date.split("-"))
            hh, mm, ss = (float(x) for x in clock.split(":"))
            t = load.timescale().utc(y, mo, dd, hh, mm, ss)
            sun = (eph["sun"].at(t) - eph["earth"].at(t)).position.km
        except Exception:
            return None
    n = np.cross(r, v)
    n = n / np.linalg.norm(n)
    s = np.asarray(sun, float) / np.linalg.norm(sun)
    return math.degrees(math.asin(float(np.clip(n @ s, -1.0, 1.0))))


def body_rotation_deg(entry, cfg, root):
    """(rotation or None, mode or None, beta or None) for a catalog entry and a run config.

    Entries without AttitudeModesDeg keep their fixed BodyRotationDeg."""
    modes = (entry or {}).get("AttitudeModesDeg")
    if not isinstance(modes, dict):
        rot = (entry or {}).get("BodyRotationDeg")
        return (tuple(float(x) for x in rot) if rot else None), None, None
    choice = str(cfg.get("rso_array_mode", "auto") or "auto").lower()
    beta = beta_deg(cfg, root)
    if choice == "auto":
        if beta is None:
            raise ValueError(f"{entry.get('Satellite')}: solar beta could not be computed to choose its attitude "
                             f"mode; set rso_array_mode to airplane or sailboat")
        choice = "sailboat" if abs(beta) > float(entry.get("SailboatAboveBetaDeg", 32.0)) else "airplane"
    if beta is not None and beta < 0 and f"{choice}_negative_beta" in modes:
        choice = f"{choice}_negative_beta"
    if choice not in modes:
        raise ValueError(f"rso_array_mode {choice!r} is not one of {', '.join(sorted(modes))} for "
                         f"{entry.get('Satellite')}")
    return tuple(float(x) for x in modes[choice]), choice, beta
