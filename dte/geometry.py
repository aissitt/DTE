"""Run geometry without Blender: frame count, eclipse, chaser range, field of view and
target size in pixels, computed with the pipeline's own functions (Scene/orbit_utils and
Scene/utils) so the numbers are the ones a render will have."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import REPO, scene_import

EARTH_RADIUS_KM = 6371.0


def canon(name):
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


def satellite_entry(name, repo=REPO):
    """The CAD/Sat_Dimensions.json entry for a name or alias, matched the way
    import_objects does (case and punctuation ignored), or None."""
    dims = json.loads((Path(repo) / "CAD" / "Sat_Dimensions.json").read_text())
    entries = dims if isinstance(dims, list) else dims.get("satellites", [])
    want = canon(name)
    for e in entries:
        if want == canon(e.get("Satellite", "")) or want in {canon(a) for a in e.get("Aliases", []) or []}:
            return e
    return None


def bounding_radius_m(name, repo=REPO):
    """Half the diagonal of the catalog dimensions (the curated generator's radius), or None."""
    e = satellite_entry(name, repo)
    if not e:
        return None
    return 0.5 * math.sqrt(sum((e[k] / 100.0) ** 2 for k in ("Depth_cm", "Length_cm", "Height_cm")))


def field_of_view_deg(cam):
    """(horizontal, vertical) FOV of the chaser camera: square sensor, sensor_fit AUTO, so the
    sensor width spans the larger image dimension."""
    lens = float(cam.get("lens_mm", 50.0))
    sw = float(cam.get("sensor_width_mm", 36.0))
    rx = int(cam.get("resolution_x", 640))
    ry = int(cam.get("resolution_y", rx))
    big = max(rx, ry)
    w, h = sw * rx / big, sw * ry / big
    return math.degrees(2 * math.atan(w / 2 / lens)), math.degrees(2 * math.atan(h / 2 / lens))


def pixels_across(radius_m, range_m, cam):
    """Pixels spanned by a sphere of radius_m at range_m, at the principal-point scale."""
    lens = float(cam.get("lens_mm", 50.0))
    sw = float(cam.get("sensor_width_mm", 36.0))
    rx = int(cam.get("resolution_x", 640))
    ry = int(cam.get("resolution_y", rx))
    px_per_rad = lens / (sw / max(rx, ry))
    ang = math.asin(min(1.0, radius_m / range_m)) if range_m > 0 else math.pi / 2
    return 2 * math.tan(ang) * px_per_rad


def hilmi_rig(cfg):
    """Rig cameras as {name, slug, pos_m} in LVLH meters before the bounding-radius push.
    Same rules as camera_utils.hilmi_rig, which needs Blender to import."""
    hc = cfg.get("hilmi_cameras", {}) or {}
    v, h = float(hc.get("vbar_offset_m", 5.5)), float(hc.get("hbar_offset_m", 4.5))
    rig = [("HILMI_C1", "vbar_fwd", (v, 0, 0)), ("HILMI_C2", "vbar_aft", (-v, 0, 0)),
           ("HILMI_C3", "hbar_pos", (0, h, 0)), ("HILMI_C4", "hbar_neg", (0, -h, 0))]
    r = hc.get("rbar_offset_m")
    if r is not None and float(r) != 0.0:
        rig += [("HILMI_C5", "rbar_nadir", (0, 0, float(r))), ("HILMI_C6", "rbar_zenith", (0, 0, -float(r)))]
    for i, e in enumerate(hc.get("extra", []) or []):
        rig.append((str(e.get("name", f"HILMI_X{i + 1}")), str(e.get("slug", f"extra{i + 1}")),
                    tuple(float(x) for x in e["pos_m"])))
    return [{"name": n, "slug": s, "pos_m": p} for n, s, p in rig]


def hilmi_distance_m(offset_m, radius_m):
    """Rig camera range from the RSO centre: hilmi_lvlh_offsets_bu pushes each non-zero axis
    outward by the bounding radius."""
    pushed = [x + math.copysign(radius_m, x) if abs(x) > 1e-9 else 0.0 for x in offset_m]
    return math.sqrt(sum(x * x for x in pushed))


def cameras_rendered(cfg):
    hc = cfg.get("hilmi_cameras", {}) or {}
    hilmi = len(hilmi_rig(cfg)) if (hc.get("enable", False) and hc.get("render", True)) else 0
    return (1 if cfg.get("render_chaser", True) else 0), hilmi


@dataclass
class Timing:
    total_frames: int
    seconds_total: float
    period_s: float
    dt_s: float


def timing(cfg):
    utils = scene_import("utils")
    orbit = scene_import("orbit_utils")
    n, sec = utils.compute_total_frames(
        orbit_radius_km=float(cfg["orbit_radius_km"]), orbit_multiplier=int(cfg.get("orbit_multiplier", 1)),
        inspection_orbit=cfg.get("inspection_orbit", "COPLANAR"),
        vbar_long_span=bool(cfg.get("vbar_long_span", True)), frames=int(cfg.get("frames", -1)),
        framerate=float(cfg.get("framerate", 1) or 1))
    return Timing(int(n), float(sec), float(orbit.calculate_orbital_period(float(cfg["orbit_radius_km"]))),
                  float(sec) / int(n))


def times_s(t):
    return scene_import("utils").timebase_seconds(t.seconds_total, t.total_frames)


def chaser_lvlh_m(cfg, ts):
    """Chaser position in LVLH meters at each time (RSO at the origin), as animation_core does."""
    orbit = scene_import("orbit_utils")
    omega = orbit.calculate_angular_velocity(float(cfg["orbit_radius_km"]))
    x, y, z = orbit.generate_orbits(cfg.get("inspection_orbit", "COPLANAR"), np.asarray(ts), omega,
                                    float(cfg.get("delta_x", 20)), float(cfg.get("z0", 0) or 0))
    return np.stack([np.broadcast_to(x, ts.shape), np.broadcast_to(y, ts.shape),
                     np.broadcast_to(z, ts.shape)], axis=1)


def eclipse(cfg, ts, repo=REPO):
    """Per-frame 'sunlight' / 'penumbra' / 'umbra' with the pipeline's Skyfield Sun and
    orbit_utils.classify_shadow. Returns None when the ephemeris file is missing."""
    from skyfield.api import load
    from skyfield.jpllib import SpiceKernel
    orbit = scene_import("orbit_utils")
    eph_path = Path(repo) / cfg.get("ephemeris_file", "Skyfield/de430t.bsp")
    if not eph_path.exists():
        return None
    eph = SpiceKernel(str(eph_path))
    date, clock = str(cfg["start_time"]).split(" ")
    y, mo, d = (int(v) for v in date.split("-"))
    hh, mm, ss = (float(v) for v in clock.split(":"))
    t = load.timescale().utc(y, mo, d, hh, mm, ss + np.asarray(ts, float))
    sun = (eph["sun"].at(t) - eph["earth"].at(t)).position.km.T
    r = float(cfg["orbit_radius_km"])
    omega = orbit.calculate_angular_velocity(r)
    incl = float(cfg.get("orbit_inclination", 0.0))
    out = []
    for k, tk in enumerate(ts):
        eci = orbit.get_rso_eci_km(r, tk, omega, incl)
        to_sun = sun[k] - eci
        out.append(orbit.classify_shadow(-eci / 10.0, to_sun / np.linalg.norm(to_sun)))
    return np.array(out)


def earth_limb_km(cfg):
    """Distance from the RSO to the Earth's limb: the far clip must reach past it."""
    r = float(cfg["orbit_radius_km"])
    return math.sqrt(max(0.0, r * r - EARTH_RADIUS_KM ** 2))


def scenario_folder(cfg):
    utils = scene_import("utils")
    return utils.build_scenario_folder(cfg.get("RSO_name"), float(cfg["orbit_radius_km"]),
                                       cfg.get("inspection_orbit"), float(cfg.get("delta_x", 20)),
                                       cfg.get("output_path", ""), create=False, cfg=cfg)
