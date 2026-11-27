"""
Convert DTE ground-truth camera poses (transforms_opencv.json) into a COLMAP
sparse/0 text reconstruction (cameras.txt, images.txt, points3D.txt) so the
splatting trainers (3DGS / 2DGS / 3DCS / TS / TS+ / MeshSplatting) ingest GT
poses with no SfM step.

DTE's transforms_opencv.json already stores, per frame, the OpenCV world->camera
extrinsics (R, t) computed from the Blender camera matrix_world (see
Scene/animation_core.py:_poses_for_frame), plus the shared intrinsics
(fl_x, fl_y, cx, cy, w, h). That file is self-contained; this converter is pure
post-processing (no Blender), so it is unit-testable.

COLMAP conventions produced:
  cameras.txt : one shared PINHOLE camera (CAMERA_ID 1): fx fy cx cy
  images.txt  : per image  ->  IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME
                qvec = quaternion(R_world->cam), tvec = t_world->cam  (COLMAP's
                native convention: X_cam = R X_world + t). Each image record is
                followed by an (empty) POINTS2D line, as COLMAP expects.
  points3D.txt: from an optional sampled init cloud (see sample_mesh_init.py);
                otherwise written empty. The GS COLMAP reader uses points3D only
                for the initial point cloud and ignores tracks.

Usage:
    python transforms_to_colmap.py \
        --transforms <scene>/transforms_opencv.json \
        --out <scene>/sparse/0 \
        [--points <scene>/points3D.ply] \
        [--image-prefix chaser_images]
"""
import argparse
import json
import os
import numpy as np


def rotmat2qvec(R):
    """Rotation matrix -> COLMAP quaternion (qw, qx, qy, qz), qw >= 0.
    Canonical COLMAP implementation (read_write_model.py)."""
    Rxx, Ryx, Rzx, Rxy, Ryy, Rzy, Rxz, Ryz, Rzz = R.flat
    K = np.array([
        [Rxx - Ryy - Rzz, 0, 0, 0],
        [Ryx + Rxy, Ryy - Rxx - Rzz, 0, 0],
        [Rzx + Rxz, Rzy + Ryz, Rzz - Rxx - Ryy, 0],
        [Ryz - Rzy, Rzx - Rxz, Rxy - Ryx, Rxx + Ryy + Rzz],
    ]) / 3.0
    eigvals, eigvecs = np.linalg.eigh(K)
    qvec = eigvecs[[3, 0, 1, 2], np.argmax(eigvals)]
    if qvec[0] < 0:
        qvec *= -1
    return qvec


def qvec2rotmat(q):
    """Quaternion (qw,qx,qy,qz) -> rotation matrix (for round-trip checks)."""
    w, x, y, z = q
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)],
    ])


def read_points_ply(path):
    """Read a binary/ascii PLY of xyz(+rgb) vertices -> (xyz[N,3], rgb[N,3] uint8)."""
    from plyfile import PlyData
    ply = PlyData.read(path)
    v = ply["vertex"].data
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float64)
    if all(c in v.dtype.names for c in ("red", "green", "blue")):
        rgb = np.stack([v["red"], v["green"], v["blue"]], axis=1).astype(np.uint8)
    else:
        rgb = np.full((xyz.shape[0], 3), 128, np.uint8)
    return xyz, rgb


def write_cameras_txt(path, fx, fy, cx, cy, W, H, camera_id=1):
    with open(path, "w") as f:
        f.write("# Camera list with one line of data per camera:\n")
        f.write("#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        f.write("# Number of cameras: 1\n")
        f.write(f"{camera_id} PINHOLE {W} {H} {fx:.10f} {fy:.10f} {cx:.10f} {cy:.10f}\n")


def write_images_txt(path, frames, image_prefix, camera_id=1):
    n = len(frames)
    with open(path, "w") as f:
        f.write("# Image list with two lines of data per image:\n")
        f.write("#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
        f.write("#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
        f.write(f"# Number of images: {n}, mean observations per image: 0\n")
        for i, fr in enumerate(frames, start=1):
            R = np.array(fr["R"], dtype=np.float64)
            t = np.array(fr["t"], dtype=np.float64).reshape(3)
            q = rotmat2qvec(R)
            name = os.path.basename(fr["file_path"])
            f.write(f"{i} {q[0]:.10f} {q[1]:.10f} {q[2]:.10f} {q[3]:.10f} "
                    f"{t[0]:.10f} {t[1]:.10f} {t[2]:.10f} {camera_id} {name}\n")
            f.write("\n")  # empty POINTS2D line


def write_points3D_txt(path, xyz=None, rgb=None):
    with open(path, "w") as f:
        f.write("# 3D point list with one line of data per point:\n")
        f.write("#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
        if xyz is None:
            f.write("# Number of points: 0, mean track length: 0\n")
            return
        f.write(f"# Number of points: {len(xyz)}, mean track length: 0\n")
        for j in range(len(xyz)):
            x, y, z = xyz[j]
            r, g, b = rgb[j]
            f.write(f"{j+1} {x:.6f} {y:.6f} {z:.6f} {int(r)} {int(g)} {int(b)} 0.0\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transforms", required=True, help="transforms_opencv.json")
    ap.add_argument("--out", required=True, help="output sparse/0 dir")
    ap.add_argument("--points", default=None, help="optional points3D .ply init cloud")
    ap.add_argument("--image-prefix", default="chaser_images",
                    help="(informational) image folder the NAMEs live in")
    ap.add_argument("--check", action="store_true", help="verify qvec<->R round-trip")
    args = ap.parse_args()

    d = json.load(open(args.transforms))
    frames = d["frames"]
    fx, fy = d["fl_x"], d["fl_y"]
    cx, cy = d["cx"], d["cy"]
    W, H = int(d["w"]), int(d["h"])
    os.makedirs(args.out, exist_ok=True)

    if args.check:
        worst = 0.0
        for fr in frames:
            R = np.array(fr["R"], np.float64)
            worst = max(worst, np.abs(qvec2rotmat(rotmat2qvec(R)) - R).max())
        print(f"[check] worst qvec<->R round-trip error: {worst:.2e}")

    write_cameras_txt(os.path.join(args.out, "cameras.txt"), fx, fy, cx, cy, W, H)
    write_images_txt(os.path.join(args.out, "images.txt"), frames, args.image_prefix)

    if args.points and os.path.exists(args.points):
        xyz, rgb = read_points_ply(args.points)
        write_points3D_txt(os.path.join(args.out, "points3D.txt"), xyz, rgb)
        print(f"[points] wrote {len(xyz)} init points from {args.points}")
    else:
        write_points3D_txt(os.path.join(args.out, "points3D.txt"))
        print("[points] wrote empty points3D.txt (supply --points for an init cloud)")

    print(f"[done] {len(frames)} images -> {args.out}/{{cameras,images,points3D}}.txt")


if __name__ == "__main__":
    main()
