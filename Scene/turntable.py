"""Object-centric turntable render mode for ground-truth-pose splat fits.

Places the camera on a Fibonacci sphere (one or more radius shells) around the
RSO at the origin, each view looking at the RSO centroid. Renders RGB, exports
exact GT camera poses (no SfM), and writes the scene-frame RSO mesh so an initial
point cloud can be Poisson-sampled in the matching frame.

In-Blender half of the GT-pose pipeline; the converters
(colmap_export/transforms_to_colmap.py, sample_mesh_init.py) turn the outputs
into a COLMAP sparse/0 for the splatting trainers.

Invoked from run.py when inspection_orbit == "TURNTABLE". RSO import, lighting,
camera, and black background are set up by scene_setup.main (enable_earth=false)
beforehand.
"""
import json
import math
import os

import bpy
import numpy as np

from camera_utils import (look_at, matrix_world_to_opencv, matrix_world_to_nerf,
                          transform_convention, CAMERA_AXES_BLENDER, CAMERA_AXES_OPENCV)
from animation_core import write_camera_intrinsics
from utils import meters_to_BU


# ---------------------------------------------------------------------------
# Camera placement
# ---------------------------------------------------------------------------
def fibonacci_sphere(n):
    """n approximately-uniform unit directions on the sphere (golden-angle spiral)."""
    i = np.arange(n) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n)              # polar angle
    theta = math.pi * (1.0 + 5.0 ** 0.5) * i        # azimuth (golden angle)
    return np.stack([np.sin(phi) * np.cos(theta),
                     np.sin(phi) * np.sin(theta),
                     np.cos(phi)], axis=1)


def turntable_positions(distances_m, n_per_shell):
    """Camera positions (Blender units) on `len(distances_m)` spherical shells."""
    dirs = fibonacci_sphere(n_per_shell)
    out = []
    for d_m in distances_m:
        r_bu = meters_to_BU(float(d_m))
        for u in dirs:
            out.append((u * r_bu, float(d_m)))
    return out


# ---------------------------------------------------------------------------
# Scene-frame RSO mesh export (for Poisson init sampling in the matching frame)
# ---------------------------------------------------------------------------
def _rso_mesh_objects(rso_name):
    """Mesh objects belonging to the RSO (the named root and its descendants)."""
    root = bpy.data.objects.get(rso_name)
    out = []
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        a = obj
        while a is not None:
            if a == root or a.name == rso_name:
                out.append(obj)
                break
            a = a.parent
    return out


def export_scene_mesh_ply(rso_name, path):
    """Write the RSO surface mesh in WORLD (scene) coordinates as a binary PLY.

    World coords because the GT camera poses are in the scene frame; the init
    point cloud must live in that same frame (RSO at origin, scaled to BU)."""
    deps = bpy.context.evaluated_depsgraph_get()
    verts = []
    faces = []
    base = 0
    for obj in _rso_mesh_objects(rso_name):
        ev = obj.evaluated_get(deps)
        me = ev.to_mesh()
        mw = obj.matrix_world
        for v in me.vertices:
            co = mw @ v.co
            verts.append((co.x, co.y, co.z))
        for poly in me.polygons:
            vi = [base + i for i in poly.vertices]
            for k in range(1, len(vi) - 1):          # fan-triangulate n-gons
                faces.append((vi[0], vi[k], vi[k + 1]))
        base += len(me.vertices)
        ev.to_mesh_clear()

    V, T = len(verts), len(faces)
    varr = np.asarray(verts, dtype="<f4")
    farr = np.asarray(faces, dtype="<u4")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {V}\n"
                 "property float x\nproperty float y\nproperty float z\n"
                 f"element face {T}\nproperty list uchar uint vertex_indices\n"
                 "end_header\n").encode())
        f.write(varr.tobytes())
        rows = np.empty((T, 13), dtype=np.uint8)
        rows[:, 0] = 3
        rows[:, 1:] = farr.view(np.uint8).reshape(T, 12)
        f.write(rows.tobytes())
    print(f"[turntable] wrote scene-frame RSO mesh: {path}  (V={V}, T={T})")
    return V, T


# ---------------------------------------------------------------------------
# Intrinsics header (matches transforms_to_colmap.py expectations)
# ---------------------------------------------------------------------------
def _intrinsics_pack(cam_obj):
    from camera_utils import blender_camera_intrinsics
    i = blender_camera_intrinsics(cam_obj)
    return {"fl_x": i["fl_x"], "fl_y": i["fl_y"], "cx": i["cx"], "cy": i["cy"],
            "w": i["w"], "h": i["h"], "camera_angle_x": i["camera_angle_x"],
            "K": i["K"].tolist()}


# ---------------------------------------------------------------------------
# Main entry
# ---------------------------------------------------------------------------
def render_turntable(cfg):
    """Render an object-centric turntable and export GT poses + scene mesh.

    Config keys (read from the merged cfg, with a `turntable` sub-dict):
      chaser_name           camera object name (default 'Chaser Cam')
      RSO_name              resident space object name
      output_path           scene output dir (chaser_images/ + transforms written here)
      save_frames           actually render RGB (default True)
      turntable.distances_m list of shell radii in metres (default [8.0, 14.0])
      turntable.n_per_shell views per shell (default 125 -> 250 total over 2 shells)
    """
    tt = cfg.get("turntable", {}) if isinstance(cfg.get("turntable"), dict) else {}
    distances_m = tt.get("distances_m", [8.0, 14.0])
    n_per_shell = int(tt.get("n_per_shell", 125))
    save_frames = bool(cfg.get("save_frames", True))
    cam_name = cfg.get("chaser_name", "Chaser Cam")
    rso_name = cfg.get("RSO_name")
    out_dir = cfg.get("output_path") or os.getcwd()

    scene = bpy.context.scene
    cam = bpy.data.objects.get(cam_name)
    rso = bpy.data.objects.get(rso_name)
    if cam is None or rso is None:
        raise RuntimeError(f"[turntable] camera '{cam_name}' or RSO '{rso_name}' not found")
    scene.camera = cam
    scene.render.image_settings.file_format = "PNG"

    img_dir = os.path.join(out_dir, "chaser_images")
    os.makedirs(img_dir, exist_ok=True)
    target = rso.matrix_world.translation  # RSO centroid (origin by construction)

    positions = turntable_positions(distances_m, n_per_shell)
    print(f"[turntable] {len(positions)} views over shells {distances_m} m "
          f"({n_per_shell}/shell), save_frames={save_frames}")

    intr = _intrinsics_pack(cam)
    nerf = dict(intr); nerf["frames"] = []
    nerf["convention"] = transform_convention("world", "camera_to_world", CAMERA_AXES_BLENDER)
    opencv = dict(intr); opencv["frames"] = []
    opencv["convention"] = transform_convention("world", "world_to_camera", CAMERA_AXES_OPENCV)

    for i, (pos_bu, dist_m) in enumerate(positions):
        cam.location = (float(pos_bu[0]), float(pos_bu[1]), float(pos_bu[2]))
        look_at(cam, target)
        bpy.context.view_layer.update()            # refresh matrix_world

        rel = f"chaser_images/frame_{i:05}.png"
        if save_frames:
            scene.render.filepath = os.path.join(out_dir, rel)
            bpy.ops.render.render(write_still=True)

        R, t = matrix_world_to_opencv(cam.matrix_world)
        T_gl = matrix_world_to_nerf(cam.matrix_world)
        nerf["frames"].append({"file_path": rel, "transform_matrix": T_gl.tolist()})
        opencv["frames"].append({"file_path": rel, "R": R.tolist(), "t": t.tolist(),
                                 "shell_distance_m": dist_m})
        if (i + 1) % 50 == 0:
            print(f"[turntable]   {i + 1}/{len(positions)} views")

    json.dump(nerf, open(os.path.join(out_dir, "transforms_nerf.json"), "w"), indent=2)
    json.dump(opencv, open(os.path.join(out_dir, "transforms_opencv.json"), "w"), indent=2)
    write_camera_intrinsics(out_dir, cam_name)
    export_scene_mesh_ply(rso_name, os.path.join(out_dir, "rso_mesh_scene.ply"))
    print(f"[turntable] done -> {out_dir} (transforms_opencv.json, transforms_nerf.json, "
          f"camera_intrinsics.json, rso_mesh_scene.ply)")
