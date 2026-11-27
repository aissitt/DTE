"""Load an OAISYS SDA mission CSV that drives the scene from a recorded ephemeris,
in place of analytic orbit generation + Skyfield. One row per frame (1 Hz here).

Columns: EphemerisDate, Target_{X,Y,Z,Vx,Vy,Vz,qw,qx,qy,qz},
Chaser_{X,Y,Z,qw,qx,qy,qz}, Moon_{X,Y,Z}, Sun_{X,Y,Z}, Lighting.
Positions are ECI (J2000) in km; quaternions are scalar-first (w,x,y,z).

EXTRA TARGETS: a multi-target run appends more target blocks after those columns,
named by NORAD id - Target_36605_{X,Y,Z,Vx,Vy,Vz,qw,qx,qy,qz}. Any number of them is
picked up automatically and returned in "targets", with the unsuffixed Target_* block
first. target_pos_km / target_quat stay pointed at that first block so single-target
callers are unaffected.
"""
import csv as _csv
from datetime import datetime

import numpy as np


def _parse_time(s):
    # "2026-06-16 13:18:47.000" -> datetime
    return datetime.fromisoformat(s.strip())


def load_mission_csv(path):
    """Read a mission CSV into per-frame arrays.

    Returns a dict: n, time (list of datetime), and float arrays
    target_pos_km (n,3), target_vel_kms (n,3), target_quat (n,4, wxyz),
    chaser_pos_km (n,3), chaser_quat (n,4, wxyz), moon_pos_km (n,3),
    sun_pos_km (n,3), lighting (n,).
    """
    with open(path, newline="") as f:
        rows = list(_csv.DictReader(f))
    if not rows:
        raise ValueError(f"empty mission CSV: {path}")

    def col(name):
        return np.array([float(r[name]) for r in rows], dtype=float)

    def vec(prefix, comps=("X", "Y", "Z")):
        return np.stack([col(f"{prefix}_{c}") for c in comps], axis=1)

    def quat(prefix):
        return np.stack([col(f"{prefix}_{c}") for c in ("qw", "qx", "qy", "qz")], axis=1)

    # discover extra target blocks: Target_<id>_X etc. the id is whatever sits between
    # "Target_" and the component, so NORAD ids, names, anything.
    extra = []
    for k in rows[0].keys():
        if k.startswith("Target_") and k.endswith("_X"):
            tid = k[len("Target_"):-len("_X")]
            if tid and all(f"Target_{tid}_{c}" in rows[0]
                           for c in ("Y", "Z", "qw", "qx", "qy", "qz")):
                extra.append(tid)
    targets = [{"id": None, "prefix": "Target",
                "pos_km": vec("Target"), "quat": quat("Target")}]
    for tid in extra:
        targets.append({"id": tid, "prefix": f"Target_{tid}",
                        "pos_km": vec(f"Target_{tid}"), "quat": quat(f"Target_{tid}")})

    return {
        "n": len(rows),
        "targets": targets,
        "n_targets": len(targets),
        "time": [_parse_time(r["EphemerisDate"]) for r in rows],
        "target_pos_km": vec("Target"),
        "target_vel_kms": vec("Target", ("Vx", "Vy", "Vz")),
        "target_quat": quat("Target"),
        "chaser_pos_km": vec("Chaser"),
        "chaser_quat": quat("Chaser"),
        "moon_pos_km": vec("Moon"),
        "sun_pos_km": vec("Sun"),
        "lighting": col("Lighting"),
    }
