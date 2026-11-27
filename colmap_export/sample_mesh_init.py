"""
Poisson-disk sample a mesh surface into an initial point cloud (points3D.ply)
for splatting training from GT poses (no SfM sparse cloud).

FRAME CONTRACT (important): the camera poses (transforms_opencv.json) are in the
DTE scene frame (Blender units, RSO at the origin, satellite scaled per
CAD/Sat_Dimensions.json). The init points MUST live in that same frame. Therefore
feed this sampler the SCENE-FRAME RSO mesh that the turntable render exports
(Scene/turntable.py writes <scene>/rso_mesh_scene.ply after import+scale), NOT the
raw GLB at authoring scale. Sampling the raw GLB would place points at the wrong
scale/origin and break training. (A raw GLB is accepted for sampling smoke-tests
only, via --allow-raw.)

Usage:
    python sample_mesh_init.py --mesh <scene>/rso_mesh_scene.ply \
        --out <scene>/points3D.ply --n 60000
"""
import argparse
import os
import numpy as np


def load_mesh(path):
    """Load mesh (PLY/OBJ/GLB) as an open3d TriangleMesh via trimesh (handles GLB scene graphs)."""
    import trimesh
    tm = trimesh.load(path, force="mesh", process=False)
    import open3d as o3d
    m = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.asarray(tm.vertices, np.float64)),
        o3d.utility.Vector3iVector(np.asarray(tm.faces, np.int32)),
    )
    # carry vertex colors if present
    vc = None
    if getattr(tm.visual, "vertex_colors", None) is not None and len(tm.visual.vertex_colors):
        vc = np.asarray(tm.visual.vertex_colors)[:, :3].astype(np.float64) / 255.0
        m.vertex_colors = o3d.utility.Vector3dVector(vc)
    m.compute_vertex_normals()
    return m, (vc is not None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", required=True, help="scene-frame RSO mesh (PLY/OBJ/GLB)")
    ap.add_argument("--out", required=True, help="output points3D.ply")
    ap.add_argument("--n", type=int, default=60000, help="number of Poisson-disk points")
    ap.add_argument("--allow-raw", action="store_true",
                    help="permit sampling a raw GLB (smoke-test only; wrong frame for training)")
    args = ap.parse_args()

    is_raw = args.mesh.lower().endswith((".glb", ".gltf"))
    if is_raw and not args.allow_raw:
        raise SystemExit("Refusing to sample a raw GLB (wrong frame for GT poses). "
                         "Pass the scene-frame mesh, or --allow-raw for a smoke test.")

    mesh, has_color = load_mesh(args.mesh)
    pcd = mesh.sample_points_poisson_disk(number_of_points=args.n, use_triangle_normal=False)
    xyz = np.asarray(pcd.points)
    if has_color and len(pcd.colors):
        rgb = (np.asarray(pcd.colors) * 255).clip(0, 255).astype(np.uint8)
    else:
        rgb = np.full((len(xyz), 3), 128, np.uint8)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    # write binary PLY (xyz + rgb) directly so it works without open3d's color path
    V = len(xyz)
    with open(args.out, "wb") as f:
        f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {V}\n"
                 "property float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                 "end_header\n").encode())
        buf = np.empty(V, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                 ("red", "u1"), ("green", "u1"), ("blue", "u1")])
        buf["x"], buf["y"], buf["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        buf["red"], buf["green"], buf["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
        f.write(buf.tobytes())

    ext = xyz.max(0) - xyz.min(0)
    print(f"[done] {V} Poisson-disk points -> {args.out}  bbox extent={ext.round(4).tolist()} "
          f"colors={'yes' if has_color else 'gray'}")


if __name__ == "__main__":
    main()
