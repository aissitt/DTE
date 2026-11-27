#!/usr/bin/env python3
"""Build a COLMAP text model from ground-truth chaser poses for 3DGS.

For each scene in --manifest: <out>/<regime>/<scene>/images -> chaser_images (symlink),
sparse/0/cameras.txt (PINHOLE from transforms_body.json), images.txt (world-to-camera
in the RSO body frame, metres, OpenCV axes) and points3D.txt (random points uniform in
a sphere of 1.1 x the RSO bounding radius, the NeRF-synthetic initialisation).
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

BLENDER_TO_CV = np.diag([1.0, -1.0, -1.0])


def rotmat2qvec(R):
    m = R
    t = np.trace(m)
    if t > 0:
        s = 0.5 / math.sqrt(t + 1.0)
        return np.array([0.25 / s, (m[2, 1] - m[1, 2]) * s, (m[0, 2] - m[2, 0]) * s, (m[1, 0] - m[0, 1]) * s])
    i = int(np.argmax(np.diag(m)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = 2.0 * math.sqrt(1.0 + m[i, i] - m[j, j] - m[k, k])
    q = np.zeros(4)
    q[0] = (m[k, j] - m[j, k]) / s
    q[1 + i] = 0.25 * s
    q[1 + j] = (m[j, i] + m[i, j]) / s
    q[1 + k] = (m[k, i] + m[i, k]) / s
    return q


ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--radius-m", type=float, required=True)
ap.add_argument("--n-points", type=int, default=100000)
ap.add_argument("--out-manifest", required=True)
args = ap.parse_args()

rng = np.random.default_rng(7)
lines = []
for scene in map(Path, Path(args.manifest).read_text().split()):
    tb = json.loads((scene / "transforms_body.json").read_text())
    unit = float(tb["convention"]["blender_unit_in_meters"])
    dst = Path(args.out) / scene.parent.parent.name / scene.name
    sp = dst / "sparse" / "0"
    sp.mkdir(parents=True)
    (dst / "images").symlink_to(scene / "chaser_images")
    (sp / "cameras.txt").write_text(
        f"1 PINHOLE {tb['w']} {tb['h']} {tb['fl_x']} {tb['fl_y']} {tb['cx']} {tb['cy']}\n")
    have = {p.name for p in (scene / "chaser_images").glob("*.png")}
    rows = []
    for i, fr in enumerate(sorted(tb["frames"], key=lambda f: f["file_path"])):
        name = Path(fr["file_path"]).name
        if name not in have:
            continue
        T = np.array(fr["transform_matrix"], dtype=float)
        R_c2w = T[:3, :3] @ BLENDER_TO_CV
        c = T[:3, 3] * unit
        R_w2c = R_c2w.T
        t = -R_w2c @ c
        q = rotmat2qvec(R_w2c)
        rows.append(f"{i + 1} {q[0]} {q[1]} {q[2]} {q[3]} {t[0]} {t[1]} {t[2]} 1 {name}\n\n")
    (sp / "images.txt").write_text("".join(rows))
    v = rng.normal(size=(args.n_points, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    p = v * (1.1 * args.radius_m * rng.random(args.n_points) ** (1 / 3))[:, None]
    (sp / "points3D.txt").write_text("".join(
        f"{j + 1} {x:.5f} {y:.5f} {z:.5f} 128 128 128 0\n" for j, (x, y, z) in enumerate(p)))
    print(scene.parent.parent.name, scene.name, len(rows), "frames", flush=True)
    lines.append(str(dst))
Path(args.out_manifest).write_text("\n".join(lines) + "\n")
