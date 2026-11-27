"""The Moon's orientation: IAU WGCCRE rotation model (Archinal et al. 2011, Report of the
IAU Working Group on Cartographic Coordinates and Rotational Elements: 2009), the Moon's
mean-Earth/polar-axis model with its periodic terms. Body frame: +X = prime meridian
(mean sub-Earth point), +Z = north pole, so the textures' longitude 0 faces Earth with
the real libration. numpy + math only (runs inside Blender).
"""
import math

import numpy as np
# E1..E13 in degrees: (constant, rate per day)
_E = [(125.045, -0.0529921), (250.089, -0.1059842), (260.008, 13.0120009), (176.625, 13.3407154),
      (357.529, 0.9856003), (311.589, 26.4057084), (134.963, 13.0649930), (276.617, 0.3287146),
      (34.226, 1.7484877), (15.134, -0.1589763), (119.743, 0.0036096), (239.961, 0.1643573),
      (25.053, 12.9590088)]
# coefficients for E1..E13 (0 where a term is absent)
_A_SIN = [-3.8787, -0.1204, 0.0700, -0.0172, 0.0, 0.0072, 0.0, 0.0, 0.0, -0.0052, 0.0, 0.0, 0.0043]
_D_COS = [1.5419, 0.0239, -0.0278, 0.0068, 0.0, -0.0029, 0.0009, 0.0, 0.0, 0.0008, 0.0, 0.0, -0.0009]
_W_SIN = [3.5610, 0.1208, -0.0642, 0.0158, 0.0252, -0.0066, -0.0047, -0.0046, 0.0028, 0.0052,
          0.0040, 0.0019, -0.0044]


def pole_and_meridian_deg(d_tdb: float) -> tuple[float, float, float]:
    """(alpha0, delta0, W) in degrees at d_tdb days from J2000.0 (TDB)."""
    T = d_tdb / 36525.0
    E = np.radians([c + r * d_tdb for c, r in _E])
    alpha0 = 269.9949 + 0.0031 * T + float(np.dot(_A_SIN, np.sin(E)))
    delta0 = 66.5392 + 0.0130 * T + float(np.dot(_D_COS, np.cos(E)))
    W = 38.3213 + 13.17635815 * d_tdb - 1.4e-12 * d_tdb ** 2 + float(np.dot(_W_SIN, np.sin(E)))
    return alpha0, delta0, W


def _rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def body_to_icrf(d_tdb: float) -> np.ndarray:
    """Rotation from the Moon's body frame to ICRF (the orbital domain's world axes):
    R = Rz(alpha0 + 90°) Rx(90° - delta0) Rz(W)."""
    a, d, w = np.radians(pole_and_meridian_deg(d_tdb))
    return _rz(a + np.pi / 2) @ _rx(np.pi / 2 - d) @ _rz(w)


def body_to_scene_quaternion(skyfield_time):
    """(w, x, y, z) of the Moon's body frame in the scene's ICRF axes at a Skyfield Time."""
    import mathutils
    R = body_to_icrf(float(skyfield_time.tdb) - 2451545.0)
    q = mathutils.Matrix(R.tolist()).to_quaternion()
    return (q.w, q.x, q.y, q.z)
