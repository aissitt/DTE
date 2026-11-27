#!/usr/bin/env python3
"""Score HLoc + COLMAP reconstructions of the curated test scenes against ground truth.

For each scene in --manifest (absolute scene paths), reads the largest COLMAP model
under <hloc_root>/<regime>/<scene>/sparse/0 (or its models/N sub-models) and the
ground-truth chaser poses in <scene>/transforms_body.json (camera-to-RSO-body,
Blender camera axes). Reports:
    registered fraction   registered chaser frames / rendered chaser frames
    n_points3d            points in the selected model
    n_models              number of sub-models HLoc produced
    rot_err_*             per-frame geodesic rotation error (deg) after a Sim(3)
                          Umeyama alignment of camera centres (estimate -> GT)
    rot_err_ralign_*      same after a rotation-only (chordal mean) alignment,
                          which stays defined when camera centres are degenerate
    rre_*                 alignment-free relative rotation error (deg) between
                          consecutive registered frames
    ate_rel               RMS camera-centre error after Sim(3), divided by the RMS
                          distance of the GT centres from their mean
"""

from __future__ import annotations

import argparse
import csv
import json
import struct
from pathlib import Path

import numpy as np

BLENDER_TO_CV = np.diag([1.0, -1.0, -1.0])


def qvec2rotmat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * z * x + 2 * w * y],
        [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
        [2 * z * x - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y]])


def read_images_bin(path: Path) -> dict:
    out = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            struct.unpack("<I", f.read(4))
            q = struct.unpack("<4d", f.read(32))
            t = struct.unpack("<3d", f.read(24))
            struct.unpack("<I", f.read(4))
            name = b""
            while True:
                c = f.read(1)
                if c == b"\x00":
                    break
                name += c
            n2d = struct.unpack("<Q", f.read(8))[0]
            f.read(n2d * 24)
            out[name.decode()] = (qvec2rotmat(q), np.array(t))
    return out


def count_bin(path: Path) -> int:
    if not path.is_file():
        return 0
    with open(path, "rb") as f:
        return struct.unpack("<Q", f.read(8))[0]


def model_dirs(sparse0: Path) -> list[Path]:
    dirs = [sparse0] if (sparse0 / "images.bin").is_file() else []
    if (sparse0 / "models").is_dir():
        dirs += sorted(d for d in (sparse0 / "models").iterdir() if (d / "images.bin").is_file())
    return dirs


def umeyama(src: np.ndarray, dst: np.ndarray):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var_s = (xs ** 2).sum() / len(src)
    s = np.trace(np.diag(D) @ S) / var_s if var_s > 0 else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


def chordal_align(R_gt: list, R_est: list) -> np.ndarray:
    M = sum(g @ e.T for g, e in zip(R_gt, R_est))
    U, _, Vt = np.linalg.svd(M)
    S = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        S[2, 2] = -1
    return U @ S @ Vt


def angle_deg(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0))))


def stats(prefix: str, v: list) -> dict:
    if not v:
        return {f"{prefix}_mean": float("nan"), f"{prefix}_median": float("nan"), f"{prefix}_p90": float("nan")}
    a = np.asarray(v)
    return {f"{prefix}_mean": float(a.mean()), f"{prefix}_median": float(np.median(a)),
            f"{prefix}_p90": float(np.percentile(a, 90))}


def eval_scene(scene_dir: Path, hloc_dir: Path) -> dict:
    n_raw = len(list((scene_dir / "chaser_images").glob("*.png")))
    row = {"scene": scene_dir.name, "regime": scene_dir.parent.parent.name, "n_raw": n_raw,
           "n_registered": 0, "registered_frac": 0.0, "n_points3d": 0, "n_models": 0, "status": "no_model"}
    dirs = model_dirs(hloc_dir / "sparse" / "0")
    row["n_models"] = len([d for d in dirs if d.parent.name == "models"]) or len(dirs)
    if not dirs:
        return row
    best = max(dirs, key=lambda d: count_bin(d / "images.bin"))
    est = read_images_bin(best / "images.bin")
    row.update(n_registered=len(est), registered_frac=len(est) / n_raw if n_raw else 0.0,
               n_points3d=count_bin(best / "points3D.bin"), model_dir=str(best))

    gt_json = json.loads((scene_dir / "transforms_body.json").read_text())
    gt = {}
    for fr in gt_json["frames"]:
        T = np.array(fr["transform_matrix"], dtype=float)
        gt[Path(fr["file_path"]).name] = (T[:3, :3] @ BLENDER_TO_CV, T[:3, 3])
    names = sorted(n for n in est if n in gt)
    row["n_matched_gt"] = len(names)
    if len(names) < 3:
        row["status"] = "too_few_matched"
        return row

    R_est_c2w = [est[n][0].T for n in names]
    c_est = np.array([-est[n][0].T @ est[n][1] for n in names])
    R_gt = [gt[n][0] for n in names]
    c_gt = np.array([gt[n][1] for n in names])

    s, R, t = umeyama(c_est, c_gt)
    c_al = (s * (R @ c_est.T)).T + t
    spread = np.sqrt(((c_gt - c_gt.mean(0)) ** 2).sum(1).mean())
    row["ate_rel"] = float(np.sqrt(((c_al - c_gt) ** 2).sum(1).mean()) / spread) if spread > 0 else float("nan")
    row["gt_centre_sv_ratio"] = float(np.linalg.svd(c_gt - c_gt.mean(0), compute_uv=False)[1] /
                                      max(np.linalg.svd(c_gt - c_gt.mean(0), compute_uv=False)[0], 1e-12))
    row.update(stats("rot_err", [angle_deg(g.T @ (R @ e)) for g, e in zip(R_gt, R_est_c2w)]))
    Ra = chordal_align(R_gt, R_est_c2w)
    row.update(stats("rot_err_ralign", [angle_deg(g.T @ (Ra @ e)) for g, e in zip(R_gt, R_est_c2w)]))
    rre = []
    for i in range(len(names) - 1):
        rel_gt = R_gt[i].T @ R_gt[i + 1]
        rel_est = R_est_c2w[i].T @ R_est_c2w[i + 1]
        rre.append(angle_deg(rel_gt.T @ rel_est))
    row.update(stats("rre", rre))
    row["status"] = "ok"
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--hloc-root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    scenes = [Path(l.strip()) for l in Path(args.manifest).read_text().splitlines() if l.strip()]
    rows = []
    for sd in scenes:
        hd = Path(args.hloc_root) / sd.parent.parent.name / sd.name
        r = eval_scene(sd, hd)
        rows.append(r)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}))
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
