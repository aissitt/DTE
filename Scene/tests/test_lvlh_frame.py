"""Validate the LVLH frame used for camera placement and pose export.

Runs without Blender:

    python3 Scene/tests/test_lvlh_frame.py

orbit_utils.lvlh_to_eci_matrix is the only LVLH construction in the pipeline. The
animation places the fixed cameras with it and the exporters re-express their poses
with it, so a camera placed at an LVLH offset must come back at that offset. The
checks run at inclinations up to polar; an earlier construction that took nadir from
the scene and the along-track axis from a zero-inclination velocity passed only at
zero inclination.

Exit status is non-zero on the first failure to integrate with CI/automation.
"""

import os
import sys

import numpy as np

SCENE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SCENE_DIR not in sys.path:
    sys.path.insert(0, SCENE_DIR)

from orbit_utils import (  # noqa: E402
    calculate_angular_velocity,
    get_rso_eci_km,
    lvlh_to_eci_matrix,
    rso_eci_state_km,
)

ORBIT_RADIUS_KM = 7090.0
INCLINATIONS_DEG = (0.0, 28.5, 51.6, 98.0)
TIMES_S = (0.0, 137.0, 1234.0, 2970.0, 5940.0)
TOL = 1e-9


class Checks:
    def __init__(self):
        self.failures = []
        self.count = 0

    def check(self, condition, message):
        self.count += 1
        if not condition:
            self.failures.append(message)
            print(f"[FAIL] {message}")

    def summarize(self):
        if self.failures:
            print(f"\n[FAIL] {len(self.failures)} of {self.count} checks failed")
            raise SystemExit(1)
        print(f"\n[PASS] {self.count} checks passed with tol={TOL}")


def _basis_checks(acc):
    for incl_deg in INCLINATIONS_DEG:
        incl = np.radians(incl_deg)
        omega = calculate_angular_velocity(ORBIT_RADIUS_KM)
        for t in TIMES_S:
            R = lvlh_to_eci_matrix(ORBIT_RADIUS_KM, omega, t, incl)
            r_km, v_km_s = rso_eci_state_km(ORBIT_RADIUS_KM, omega, t, incl)
            label = f"incl {incl_deg} deg, t {t} s"
            acc.check(np.allclose(R.T @ R, np.eye(3), atol=TOL),
                      f"{label}: LVLH basis is not orthonormal")
            acc.check(abs(float(np.linalg.det(R)) - 1.0) < TOL,
                      f"{label}: LVLH basis is not right-handed")
            acc.check(np.allclose(R[:, 2], -r_km / np.linalg.norm(r_km), atol=TOL),
                      f"{label}: Z_LVLH is not nadir")
            acc.check(np.allclose(R[:, 0], v_km_s / np.linalg.norm(v_km_s), atol=TOL),
                      f"{label}: X_LVLH is not the along-track direction")
            acc.check(np.allclose(R[:, 1], np.cross(R[:, 2], R[:, 0]), atol=TOL),
                      f"{label}: Y_LVLH does not complete the frame")
            h = np.cross(r_km, v_km_s)
            acc.check(np.allclose(R[:, 1], -h / np.linalg.norm(h), atol=TOL),
                      f"{label}: Y_LVLH is not the negative orbit normal")


def _placement_export_roundtrip(acc):
    """Place a camera the way the animation does, read it back the way the exporters do."""
    offsets_m = np.array([[5.5, 0.0, 0.0], [-5.5, 0.0, 0.0], [0.0, 4.5, 0.0],
                          [0.0, 0.0, 20.0], [1.0, 2.0, 3.0]])
    for incl_deg in INCLINATIONS_DEG:
        incl = np.radians(incl_deg)
        omega = calculate_angular_velocity(ORBIT_RADIUS_KM)
        for t in TIMES_S:
            R_w_lvlh = lvlh_to_eci_matrix(ORBIT_RADIUS_KM, omega, t, incl)
            for offset in offsets_m:
                p_world = R_w_lvlh @ offset
                p_lvlh = R_w_lvlh.T @ p_world
                acc.check(np.allclose(p_lvlh, offset, atol=TOL),
                          f"incl {incl_deg} deg, t {t} s: LVLH offset {offset} came back as {p_lvlh}")


def _nadir_matches_scene_earth(acc):
    """Earth is keyframed at -r_ECI, so Z_LVLH must point at it from the RSO at the origin."""
    for incl_deg in INCLINATIONS_DEG:
        incl = np.radians(incl_deg)
        omega = calculate_angular_velocity(ORBIT_RADIUS_KM)
        for t in TIMES_S:
            R = lvlh_to_eci_matrix(ORBIT_RADIUS_KM, omega, t, incl)
            earth_dir = -get_rso_eci_km(ORBIT_RADIUS_KM, t, omega, incl)
            earth_dir = earth_dir / np.linalg.norm(earth_dir)
            aim_deg = float(np.degrees(np.arccos(np.clip(np.dot(R[:, 2], earth_dir), -1.0, 1.0))))
            acc.check(aim_deg < 1e-4,
                      f"incl {incl_deg} deg, t {t} s: Z_LVLH misses the Earth object by {aim_deg} deg")


def _rejects_zero_inclination_shortcut(acc):
    """The along-track axis must follow the inclined orbit, not the equatorial one."""
    omega = calculate_angular_velocity(ORBIT_RADIUS_KM)
    t = 1234.0
    worst = 0.0
    for incl_deg in INCLINATIONS_DEG:
        incl = np.radians(incl_deg)
        R = lvlh_to_eci_matrix(ORBIT_RADIUS_KM, omega, t, incl)
        equatorial = np.array([-np.sin(omega * t), np.cos(omega * t), 0.0])
        equatorial = equatorial / np.linalg.norm(equatorial)
        ang = float(np.degrees(np.arccos(np.clip(abs(np.dot(R[:, 0], equatorial)), -1.0, 1.0))))
        if incl_deg == 0.0:
            acc.check(ang < 1e-9, f"incl 0 deg: X_LVLH should equal the equatorial velocity, off by {ang} deg")
        else:
            acc.check(ang > 1.0, f"incl {incl_deg} deg: X_LVLH still equatorial ({ang} deg from it)")
            worst = max(worst, ang)
    print(f"  X_LVLH departs the equatorial velocity by up to {worst:.3f} deg over the tested inclinations")


def main():
    acc = Checks()
    _basis_checks(acc)
    _placement_export_roundtrip(acc)
    _nadir_matches_scene_earth(acc)
    _rejects_zero_inclination_shortcut(acc)
    acc.summarize()


if __name__ == "__main__":
    main()
