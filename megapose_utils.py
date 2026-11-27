import os
import json
from pathlib import Path
from typing import Optional, Tuple

import bpy
import mathutils
from bpy_extras.object_utils import world_to_camera_view

from camera_utils import blender_camera_intrinsics
from utils import SCENE_UNIT_IN_METERS  # 1 BU = 10,000 m
from import_objects import get_satellite_dimensions


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _compute_intrinsics_from_camera(
    cam: bpy.types.Object, scene: bpy.types.Scene
) -> Tuple[int, int, float, float, float, float]:
    """Return (W, H, fx, fy, cx, cy) in pixel units from camera_utils, the one
    intrinsics definition; it follows Blender's sensor_fit and lens shift."""
    intr = blender_camera_intrinsics(cam, scene)
    return (int(intr["w"]), int(intr["h"]), float(intr["fl_x"]), float(intr["fl_y"]),
            float(intr["cx"]), float(intr["cy"]))


def _project_point(
    cam: bpy.types.Object, pt_world: mathutils.Vector, scene: bpy.types.Scene
) -> Tuple[float, float]:
    """Project a world-space point to pixel coordinates using Blender helpers."""
    co_ndc = world_to_camera_view(scene, cam, pt_world)
    W = scene.render.resolution_x
    H = scene.render.resolution_y
    u = float(co_ndc.x * W)
    v = float((1.0 - co_ndc.y) * H)
    return u, v


def bpy_extrinsic_project(
    cam: bpy.types.Object, pt_world: mathutils.Vector, scene: bpy.types.Scene
) -> mathutils.Vector:
    """Compat shim wrapping world_to_camera_view."""
    co_ndc = world_to_camera_view(scene, cam, pt_world)
    return mathutils.Vector((co_ndc.x, co_ndc.y, 0.0))


def _bbox_from_rso(
    cam: bpy.types.Object,
    rso: bpy.types.Object,
    scene: bpy.types.Scene,
) -> Tuple[float, float, float, float]:
    """Compute tight 2D bbox that covers full RSO hierarchy (fallback to nominal dims)."""

    def _collect_mesh_corners(root_obj: bpy.types.Object) -> list:
        depsgraph = bpy.context.evaluated_depsgraph_get()

        def gather(obj: bpy.types.Object, acc: list):
            eval_obj = obj.evaluated_get(depsgraph) if depsgraph else obj
            if getattr(eval_obj, 'type', None) == 'MESH':
                acc.append(eval_obj)
            for child in getattr(obj, 'children', []):
                gather(child, acc)

        mesh_objs = []
        gather(root_obj, mesh_objs)

        corners = []
        for obj in mesh_objs:
            mesh = None
            try:
                mesh = obj.to_mesh(preserve_all_data_layers=False, depsgraph=depsgraph)
            except Exception:
                mesh = None
            if mesh is None:
                continue
            mat = getattr(obj, 'matrix_world', root_obj.matrix_world)
            if mesh.vertices:
                for v in mesh.vertices:
                    corners.append(mat @ v.co)
            elif mesh.bound_box:
                for corner in mesh.bound_box:
                    corners.append(mat @ mathutils.Vector(corner))
            obj.to_mesh_clear()
        return corners

    corners_world = _collect_mesh_corners(rso)
    fallback_used = False
    if not corners_world:
        bound_box = getattr(rso, 'bound_box', None)
        if bound_box:
            corners_world = [rso.matrix_world @ mathutils.Vector(c) for c in bound_box]

    if not corners_world:
        dims_m = get_satellite_dimensions(rso.name, extended=True)
        if dims_m:
            half = [float(d) / (2.0 * SCENE_UNIT_IN_METERS) for d in dims_m]
            local_corners = [
                (sx, sy, sz)
                for sx in (-half[0], half[0])
                for sy in (-half[1], half[1])
                for sz in (-half[2], half[2])
            ]
            corners_world = [rso.matrix_world @ mathutils.Vector(c) for c in local_corners]
            fallback_used = True

    if not corners_world:
        return 0.0, 0.0, 0.0, 0.0
    us, vs = [], []
    for c in corners_world:
        u, v = _project_point(cam, c, scene)
        us.append(u)
        vs.append(v)
    u_min = float(min(us))
    v_min = float(min(vs))
    u_max = float(max(us))
    v_max = float(max(vs))

    if fallback_used:
        cx = (u_min + u_max) * 0.5
        cy = (v_min + v_max) * 0.5
        scale = 0.4
        half_w = (u_max - u_min) * 0.5 * scale
        half_h = (v_max - v_min) * 0.5 * scale
        u_min = cx - half_w
        u_max = cx + half_w
        v_min = cy - half_h
        v_max = cy + half_h

    return u_min, v_min, u_max, v_max


def _write_camera_json(out_dir: str, W: int, H: int, fx: float, fy: float, cx: float, cy: float) -> None:
    camera_data = {
        "camera": {
            "resolution": [int(W), int(H)],
            "K": [
                [fx, 0.0, cx],
                [0.0, fy, cy],
                [0.0, 0.0, 1.0],
            ],
            "distortion": {"type": "none", "params": []},
        }
    }
    _ensure_dir(out_dir)
    with open(os.path.join(out_dir, "camera_data.json"), "w", encoding="utf-8") as f:
        json.dump(camera_data, f, indent=2)


def _write_object_json(out_dir: str, label: str, bbox: Tuple[float, float, float, float]) -> None:
    u_min, v_min, u_max, v_max = bbox
    obj_data = [
        {
            "label": label,
            "bbox_modal": [u_min, v_min, u_max, v_max],
        }
    ]
    inputs_dir = os.path.join(out_dir, "inputs")
    _ensure_dir(inputs_dir)
    with open(os.path.join(inputs_dir, "object_data.json"), "w", encoding="utf-8") as f:
        json.dump(obj_data, f, indent=2)


def _locate_glb(cad_root: Path, rso_name: str) -> Optional[Path]:
    """Search common CAD layouts for the RSO GLB."""
    direct = [
        cad_root / rso_name / f"{rso_name}.glb",
        cad_root / "raw" / f"{rso_name}.glb",
        cad_root / f"{rso_name}.glb",
    ]
    for candidate in direct:
        if candidate.is_file():
            return candidate

    # Allow arbitrary nesting but prefer exact name matches
    matches = sorted(cad_root.glob(f"**/{rso_name}.glb")) + sorted(cad_root.glob(f"**/sat_components_{rso_name}.glb"))
    if matches:
        return matches[0]

    generic = sorted(cad_root.glob("**/*.glb"))
    return generic[0] if generic else None


def _export_mesh_and_textures_once(
    template_dir: str,
    label: str,
    cad_dir: Optional[str],
    rso_name: str,
    glb_override: Optional[str] = None,
    textures_override: Optional[str] = None,
) -> None:
    """Export meshes/<label>/ contents once so frames can reuse the folder."""
    _ensure_dir(template_dir)
    meshes_dir = os.path.join(template_dir, "meshes", label)
    _ensure_dir(meshes_dir)

    glb_path: Optional[Path] = None
    if glb_override:
        candidate = Path(glb_override)
        if candidate.is_file():
            glb_path = candidate
        else:
            print(f"[MegaPose] WARNING: Provided megapose_glb '{glb_override}' not found.")

    if glb_path is None and cad_dir:
        cad_root = Path(cad_dir)
        glb_path = _locate_glb(cad_root, rso_name)
        if glb_path is None:
            print(f"[MegaPose] WARNING: could not find GLB for '{rso_name}' under {cad_root}")

    if glb_path is None:
        print("[MegaPose] WARNING: No GLB source available; skipping mesh export.")
        return

    # Copy GLB + textures into meshes_dir
    import shutil

    shutil.copy2(glb_path, meshes_dir)

    texture_sources = []
    if textures_override:
        tex_root = Path(textures_override)
        if tex_root.is_dir():
            texture_sources.append(tex_root)
        else:
            print(f"[MegaPose] WARNING: megapose_textures_dir '{textures_override}' not found; falling back to GLB folder textures.")

    if not texture_sources:
        tex_dir = glb_path.parent / "texture"
        if tex_dir.is_dir():
            texture_sources.append(tex_dir)

    for tex_dir in texture_sources:
        for tex in tex_dir.glob("*"):
            if tex.is_file():
                shutil.copy2(tex, meshes_dir)


def _render_depth_exr(out_dir: str, filename: str = "image_depth.exr") -> None:
    """Render the camera Z-depth pass to EXR (meters), via a minimal compositor graph."""
    scene = bpy.context.scene
    _ensure_dir(out_dir)

    # Enable Z pass on whichever view layer exists; prefer one literally named "View Layer"
    target_layer = None
    try:
        target_layer = next((vl for vl in scene.view_layers if vl.name == "View Layer"), None)
    except Exception:
        target_layer = None
    if target_layer is None:
        target_layer = getattr(scene.view_layers, "active", None)
    if target_layer is None:
        target_layer = scene.view_layers[0] if len(scene.view_layers) else None
    if target_layer is None:
        print("[MegaPose] WARNING: No view layers available to enable depth pass.")
        return
    target_layer.use_pass_z = True

    # Use compositing to write Z to an EXR
    scene.use_nodes = True
    tree = scene.node_tree
    tree.nodes.clear()

    rl = tree.nodes.new(type="CompositorNodeRLayers")
    out = tree.nodes.new(type="CompositorNodeOutputFile")
    out.format.file_format = "OPEN_EXR"
    out.base_path = out_dir
    out.file_slots[0].path = filename.replace(".exr", "")

    tree.links.new(rl.outputs["Depth"], out.inputs[0])

    bpy.ops.render.render(write_still=False)

    # Blender writes out_dir/<slotname>0001.exr; rename to filename
    import glob

    exrs = sorted(glob.glob(os.path.join(out_dir, "*.exr")))
    if exrs:
        final_path = os.path.join(out_dir, filename)
        os.replace(exrs[-1], final_path)
        print(f"[MegaPose] depth saved to {final_path}")
    else:
        print("[MegaPose] WARNING: depth EXR not found after render")


def _save_bbox_preview(image_path: str, bbox: Tuple[float, float, float, float], out_path: str) -> None:
    """Create a quick visualization with the predicted bbox overlaid on the RGB frame."""
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches
    except Exception as exc:
        print(f"[MegaPose] WARNING: matplotlib unavailable for previews ({exc}).")
        return

    if not os.path.isfile(image_path):
        print(f"[MegaPose] WARNING: RGB image '{image_path}' not found for preview.")
        return

    try:
        img = plt.imread(image_path)
    except Exception as exc:
        print(f"[MegaPose] WARNING: Failed to read '{image_path}' for preview: {exc}")
        return

    u_min, v_min, u_max, v_max = bbox
    fig, ax = plt.subplots()
    ax.imshow(img)
    height, width = img.shape[:2]
    x1 = float(u_min)
    y1 = float(v_min)
    x2 = float(u_max)
    y2 = float(v_max)
    # Clamp rectangle to valid image coordinates so we always visualize something
    x1 = max(0.0, min(width - 1, x1))
    y1 = max(0.0, min(height - 1, y1))
    x2 = max(0.0, min(width, x2))
    y2 = max(0.0, min(height, y2))
    if x2 <= x1:
        x2 = min(width, x1 + 1.0)
    if y2 <= y1:
        y2 = min(height, y1 + 1.0)
    rect = patches.Rectangle(
        (x1, y1),
        x2 - x1,
        y2 - y1,
        linewidth=2,
        edgecolor='lime',
        facecolor='none'
    )
    ax.add_patch(rect)
    ax.set_axis_off()
    plt.tight_layout(pad=0)
    _ensure_dir(os.path.dirname(out_path))
    try:
        fig.savefig(out_path, dpi=150, bbox_inches='tight', pad_inches=0)
        print(f"[MegaPose] preview saved to {out_path}")
    except Exception as exc:
        print(f"[MegaPose] WARNING: Failed to save preview '{out_path}': {exc}")
    finally:
        plt.close(fig)


def _frame_is_complete(frame_dir: Path, include_depth: bool, depth_format: str) -> bool:
    required = [
        frame_dir / "image_rgb.png",
        frame_dir / "camera_data.json",
        frame_dir / "inputs" / "object_data.json",
    ]
    if include_depth and depth_format.lower() == "openexr":
        required.append(frame_dir / "image_depth.exr")
    return all(path.exists() for path in required)


def _discover_completed_frames(dataset_root: Path, include_depth: bool, depth_format: str) -> set:
    completed = set()
    if not dataset_root.exists():
        return completed
    for child in dataset_root.iterdir():
        if not child.is_dir() or not child.name.startswith("frame_"):
            continue
        suffix = child.name.split('_')[-1]
        if not suffix.isdigit():
            continue
        frame_idx = int(suffix)
        if _frame_is_complete(child, include_depth, depth_format):
            completed.add(frame_idx)
    return completed


def export_megapose_dataset_from_blender(
    dataset_root: str,
    rso_name: str,
    camera_name: str,
    cad_dir: Optional[str],
    start_frame: int,
    total_frames: int,
    include_depth: bool = True,
    depth_format: str = "openexr",
    label: Optional[str] = None,
    bbox_mode: str = "project",
    glb_override: Optional[str] = None,
    textures_override: Optional[str] = None,
    preview_count: int = 0,
) -> None:
    """Export a MegaPose dataset for frames [start_frame, start_frame + total_frames).

    Each frame gets frame_NNNNN/ with RGB, optional depth, camera_data.json,
    inputs/object_data.json, and a copy of meshes/<label>/.
    """
    scene = bpy.context.scene
    cam = bpy.data.objects.get(camera_name)
    rso = bpy.data.objects.get(rso_name)
    if cam is None or rso is None:
        print(f"[MegaPose] ERROR: camera '{camera_name}' or RSO '{rso_name}' not found.")
        return

    label = label or rso_name
    bbox_mode = (bbox_mode or 'project').lower()
    if bbox_mode != 'project':
        print(f"[MegaPose] WARNING: bbox_mode '{bbox_mode}' not implemented; using 'project'.")
        bbox_mode = 'project'

    dataset_root_path = Path(dataset_root).resolve()
    _ensure_dir(str(dataset_root_path))
    dataset_root = str(dataset_root_path)
    preview_count = max(0, int(preview_count or 0))
    preview_dir = os.path.join(dataset_root, "previews") if preview_count > 0 else None
    previews_written = 0

    completed_frames = _discover_completed_frames(dataset_root_path, include_depth, depth_format)
    resume_frame = start_frame
    if completed_frames:
        resume_frame = max(resume_frame, max(completed_frames) + 1)
        print(f"[MegaPose] Found {len(completed_frames)} completed frames. Resuming from frame {resume_frame}.")

    # intrinsics are shared across frames
    W, H, fx, fy, cx, cy = _compute_intrinsics_from_camera(cam, scene)

    # export meshes once into a template, then copy into each frame dir
    template_dir = os.path.join(dataset_root, "_template")
    _export_mesh_and_textures_once(
        template_dir,
        label=label,
        cad_dir=cad_dir,
        rso_name=rso_name,
        glb_override=glb_override,
        textures_override=textures_override,
    )
    template_mesh_dir = os.path.join(template_dir, "meshes", label)

    import shutil

    for idx in range(total_frames):
        frame = start_frame + idx
        scene.frame_set(frame)

        frame_dir = os.path.join(dataset_root, f"frame_{frame:05d}")
        _ensure_dir(frame_dir)

        if frame in completed_frames and frame < resume_frame:
            print(f"[MegaPose] Skipping frame {frame}: already complete")
            continue

        # same K for all frames
        _write_camera_json(frame_dir, W, H, fx, fy, cx, cy)

        # meshes/<label> copied from the template
        if os.path.isdir(template_mesh_dir):
            dest_mesh_dir = os.path.join(frame_dir, "meshes", label)
            if not os.path.isdir(dest_mesh_dir):
                _ensure_dir(os.path.dirname(dest_mesh_dir))
                shutil.copytree(template_mesh_dir, dest_mesh_dir)

        # RGB
        scene.render.image_settings.file_format = "PNG"
        rgb_path = os.path.join(frame_dir, "image_rgb.png")
        scene.render.filepath = rgb_path
        bpy.ops.render.render(write_still=True)
        print(f"[MegaPose] RGB saved to {scene.render.filepath}")

        # Depth
        if include_depth and depth_format.lower() == "openexr":
            _render_depth_exr(frame_dir, filename="image_depth.exr")

        # BBox
        bbox = _bbox_from_rso(cam, rso, scene)
        _write_object_json(frame_dir, label=label, bbox=bbox)
        print(f"[MegaPose] bbox for frame {frame}: {bbox}")

        if preview_dir and previews_written < preview_count:
            preview_path = os.path.join(preview_dir, f"frame_{frame:05d}.png")
            _save_bbox_preview(rgb_path, bbox, preview_path)
            previews_written += 1

    print(f"[MegaPose] Exported {total_frames} frames to {dataset_root}")
