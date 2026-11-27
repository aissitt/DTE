"""Dual-camera support: chaser-mounted POV plus an RSO V-bar POV.

Enabled by render_config.dual_camera_setup. Imports a chaser CAD mesh, creates
an RSO-mounted camera aimed along +V-bar (LVLH), and each frame positions the
chaser mesh, re-aims the RSO camera, and renders an extra RGB/depth pass.

Output under the scenario root:
    chaser_cam/{images,masks,depth,annotations}
    rso_cam/{images,masks,depth,annotations}
    quaternions.json -- per-frame (x, y, z, w) for chaser camera and RSO.

Visibility flip: the chaser mesh is hidden from the chaser camera (which sits
inside the chaser body) and shown to the RSO camera. RSO is shown to both.
"""
import os
import json
from pathlib import Path

import bpy
from mathutils import Vector

from utils import meters_to_BU, BU_to_meters, km_to_BU, SCENE_UNIT_IN_METERS


# ---------------------------------------------------------------------------
# Chaser CAD import
# ---------------------------------------------------------------------------

CHASER_OBJ_NAME = "ChaserMesh"
RSO_CAM_NAME = "RSO Vbar Cam"


def _resolve_chaser_cad(cad_name: str, cad_dir: str) -> str:
    """Find a GLB/FBX for the given chaser model name."""
    candidates = []
    nm = str(cad_name)
    candidates.append(os.path.join(cad_dir, "segmented", f"sat_components_{nm}.glb"))
    # raw models live in the gitignored CAD/raw/; a flat cad_dir still works
    candidates.append(os.path.join(cad_dir, "raw", f"{nm}.glb"))
    candidates.append(os.path.join(cad_dir, f"{nm}.glb"))
    candidates.append(os.path.join(cad_dir, f"{nm}.fbx"))
    for p in candidates:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"chaser CAD not found for '{cad_name}' under {cad_dir}")


def setup_chaser_mesh(cfg: dict, project_root: str):
    """Import the chaser CAD as a ChaserMesh Empty; returns the root or None."""
    cad_name = cfg.get("chaser_cad")
    if not cad_name:
        print("[dual_camera] WARNING: dual_camera_setup is on but chaser_cad is unset")
        return None
    cad_dir = os.path.join(project_root, cfg.get("cad_dir", "CAD"))
    try:
        path = _resolve_chaser_cad(cad_name, cad_dir)
    except FileNotFoundError as e:
        print(f"[dual_camera] {e}")
        return None

    # Remove any old chaser mesh root + children
    for obj in list(bpy.data.objects):
        if obj.name == CHASER_OBJ_NAME or obj.name.startswith(CHASER_OBJ_NAME + "."):
            try:
                bpy.data.objects.remove(obj, do_unlink=True)
            except Exception:
                pass

    before = set(bpy.data.objects)
    ext = os.path.splitext(path)[1].lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=path)
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=path)
    else:
        print(f"[dual_camera] unsupported chaser CAD extension: {ext}")
        return None
    new_objs = [o for o in bpy.data.objects if o not in before]

    # Drop stray cubes that some GLBs ship with (same workaround as RSO import)
    stray = [o for o in new_objs
             if o.type == "MESH" and o.name.lower().startswith("cube") and cad_name.lower() != "goldcube"]
    for o in stray:
        try:
            bpy.data.objects.remove(o, do_unlink=True)
        except Exception:
            pass
        new_objs.remove(o)

    meshes = [o for o in new_objs if o.type == "MESH"]
    if not meshes:
        print(f"[dual_camera] no mesh imported for chaser '{cad_name}'")
        return None

    # Wrap under an Empty parent named ChaserMesh
    parent = bpy.data.objects.new(CHASER_OBJ_NAME, None)
    bpy.context.collection.objects.link(parent)
    for m in meshes:
        # reparent the GLB's Empty if present, else the mesh directly
        if m.parent is not None and m.parent in new_objs and m.parent.type == "EMPTY":
            if m.parent.parent is None:
                m.parent.parent = parent
        else:
            m.parent = parent
            m.matrix_parent_inverse = parent.matrix_world.inverted()

    # GLB vertices are in meters but Blender reads them as BU (1 BU = 10000 m),
    # so a 0.5 m cube would import as 5 km and swallow the camera -- rescale to
    # the target dimensions (same as import_objects.import_and_rescale_satellite)
    bpy.context.view_layer.update()
    bbox_min = Vector((float('inf'),) * 3)
    bbox_max = Vector((float('-inf'),) * 3)
    for m in meshes:
        for corner in m.bound_box:
            wc = m.matrix_world @ Vector(corner)
            bbox_min = Vector((min(bbox_min[i], wc[i]) for i in range(3)))
            bbox_max = Vector((max(bbox_max[i], wc[i]) for i in range(3)))
    size_BU = bbox_max - bbox_min
    size_m = [size_BU[i] * SCENE_UNIT_IN_METERS for i in range(3)]
    try:
        from import_objects import get_satellite_dimensions
        target_size_m = get_satellite_dimensions(cad_name, extended=True)
    except Exception:
        target_size_m = (0.5, 0.5, 0.5)
    scale_factor = [
        (target_size_m[i] / size_m[i]) if size_m[i] > 1e-12 else 1.0
        for i in range(3)
    ]
    parent.scale = scale_factor
    print(f"[dual_camera] imported chaser CAD '{cad_name}' as '{CHASER_OBJ_NAME}' "
          f"({len(meshes)} mesh objects)")
    print(f"[dual_camera]   raw size:    {size_m[0]:.3f} x {size_m[1]:.3f} x {size_m[2]:.3f} m")
    print(f"[dual_camera]   target size: {target_size_m}")
    print(f"[dual_camera]   scale_factor: {scale_factor}")
    return parent


# ---------------------------------------------------------------------------
# RSO V-bar camera
# ---------------------------------------------------------------------------

def _camera_intrinsics_from_cfg(cam_data, cfg):
    cam_cfg = (cfg.get("camera") or {})
    cam_data.lens = float(cam_cfg.get("lens_mm", 50.0))
    cam_data.sensor_width = float(cam_cfg.get("sensor_width_mm", 36.0))
    try:
        cam_data.sensor_height = float(cam_cfg.get("sensor_width_mm", 36.0))
    except Exception:
        pass
    cam_data.clip_start = meters_to_BU(float(cam_cfg.get("clip_start_m", 0.1)))
    cam_data.clip_end = km_to_BU(float(cam_cfg.get("clip_end_km", 100000)))


def setup_rso_cam(cfg: dict) -> "bpy.types.Object":
    """Create a fresh RSO V-bar camera with the chaser camera's intrinsics (cfg).

    Fresh rather than copied so it can't inherit hidden state from the chaser cam.
    """
    # replace any existing
    old = bpy.data.objects.get(RSO_CAM_NAME)
    if old:
        try:
            bpy.data.objects.remove(old, do_unlink=True)
        except Exception:
            pass
    cam_data = bpy.data.cameras.new(RSO_CAM_NAME)
    _camera_intrinsics_from_cfg(cam_data, cfg)
    cam_obj = bpy.data.objects.new(RSO_CAM_NAME, cam_data)
    # Link to the SAME collection that hosts the chaser cam so view-layer
    # visibility is identical. Fall back to the scene master collection.
    chaser_cam = bpy.data.objects.get(cfg.get("chaser_name", "Chaser Cam"))
    linked = False
    if chaser_cam is not None and chaser_cam.users_collection:
        try:
            chaser_cam.users_collection[0].objects.link(cam_obj)
            linked = True
        except Exception:
            pass
    if not linked:
        bpy.context.scene.collection.objects.link(cam_obj)
    cam_obj.hide_render = False
    cam_obj.hide_viewport = False
    print(f"[dual_camera] created fresh '{RSO_CAM_NAME}' "
          f"(lens={cam_data.lens}mm, sensor={cam_data.sensor_width}mm, "
          f"clip {BU_to_meters(cam_data.clip_start):.2f}m / "
          f"{BU_to_meters(cam_data.clip_end)/1000:.0f}km)")
    return cam_obj


def _rso_bbox_extent_along_axis(rso_obj, axis_world: Vector) -> float:
    """Return the max extent (m) of the RSO mesh along the given world-space axis.

    Walks all MESH descendants of rso_obj (which is typically an Empty parent
    with the actual geometry below it), since Empty.bound_box is always zero
    and would otherwise underestimate the clearance and put the rso_cam
    inside the RSO body.
    """
    try:
        meshes = [rso_obj] + list(rso_obj.children_recursive)
        meshes = [m for m in meshes if m.type == "MESH" and m.data is not None]
        if not meshes:
            return 5.0
        projs = []
        for m in meshes:
            for corner in m.bound_box:
                wc = m.matrix_world @ Vector(corner)
                projs.append(wc.dot(axis_world))
        return BU_to_meters(max(projs) - min(projs))
    except Exception:
        return 5.0  # safe fallback


def update_dual_cam_pose(
    frame: int,
    chaser_mesh,
    rso_cam,
    rso_obj,
    chaser_scene_bu: Vector,
    lvlh_to_eci_3x3,  # numpy 3x3
    rso_quat,         # mathutils.Quaternion (RSO orientation in world)
):
    """Position the chaser mesh and aim the RSO V-bar camera. Keyframe both.

    Returns a dict {chaser_q_xyzw, rso_q_xyzw} for the quaternion log.
    """
    # push the chaser mesh past the chaser camera (further from RSO origin) so
    # the camera sits outside the body, and aim the mesh back at the RSO
    if chaser_mesh is not None:
        # world extent from MESH descendants (chaser_mesh is an Empty with zero
        # bound_box); otherwise the offset falls to 1 m and the camera ends up
        # inside big bodies like Sentinel-6 (~5 m)
        try:
            kids = [chaser_mesh] + list(chaser_mesh.children_recursive)
            kids = [k for k in kids if k.type == "MESH" and k.data is not None]
            extent_bu = 0.0
            for k in kids:
                for c in k.bound_box:
                    wc = k.matrix_world @ Vector(c)
                    # local distance of corner from chaser_mesh origin
                    rel = wc - chaser_mesh.matrix_world.translation
                    extent_bu = max(extent_bu, rel.length)
        except Exception:
            extent_bu = 0.0
        offset_bu = max(extent_bu * 2.0, meters_to_BU(1.0))
        chaser_pos = Vector(chaser_scene_bu)
        if chaser_pos.length > 1e-9:
            offset_dir = chaser_pos.normalized()
            mesh_pos = chaser_pos + offset_dir * offset_bu
        else:
            mesh_pos = chaser_pos
        chaser_mesh.location = mesh_pos
        anti_nadir_world = Vector((-float(lvlh_to_eci_3x3[0, 2]),
                                   -float(lvlh_to_eci_3x3[1, 2]),
                                   -float(lvlh_to_eci_3x3[2, 2]))).normalized()
        from camera_utils import look_at_quaternion
        chaser_mesh.rotation_mode = "QUATERNION"
        chaser_mesh.rotation_quaternion = look_at_quaternion(
            from_point=mesh_pos,
            to_point=Vector((0.0, 0.0, 0.0)),  # RSO at origin
            up_axis=anti_nadir_world,
        )
        chaser_mesh.keyframe_insert(data_path="location", frame=frame)
        chaser_mesh.keyframe_insert(data_path="rotation_quaternion", frame=frame)

    # RSO V-bar camera: offset along +V-bar, optical axis +V-bar (camera -Z),
    # up = anti-nadir. Chaser may or may not be in frame; stars always are.
    # LVLH basis columns (orbit_utils.lvlh_to_eci_matrix):
    #   0 = X_LVLH = V-bar (velocity), 1 = Y_LVLH = H-bar (cross-track),
    #   2 = Z_LVLH = nadir; anti-nadir up = -column 2
    if rso_cam is not None and rso_obj is not None:
        v_bar_world = Vector((float(lvlh_to_eci_3x3[0, 0]),
                              float(lvlh_to_eci_3x3[1, 0]),
                              float(lvlh_to_eci_3x3[2, 0]))).normalized()
        anti_nadir_world = Vector((-float(lvlh_to_eci_3x3[0, 2]),
                                   -float(lvlh_to_eci_3x3[1, 2]),
                                   -float(lvlh_to_eci_3x3[2, 2]))).normalized()
        extent_m = _rso_bbox_extent_along_axis(rso_obj, v_bar_world)
        clearance_m = max(extent_m * 0.5 + 0.5, 1.0)
        cam_pos = Vector(rso_obj.location) + v_bar_world * meters_to_BU(clearance_m)
        rso_cam.location = cam_pos
        from camera_utils import look_at_quaternion
        target = cam_pos + v_bar_world * 10.0  # any point along +V-bar
        rso_cam.rotation_mode = "QUATERNION"
        rso_cam.rotation_quaternion = look_at_quaternion(
            from_point=cam_pos, to_point=target, up_axis=anti_nadir_world,
        )
        rso_cam.keyframe_insert(data_path="location", frame=frame)
        rso_cam.keyframe_insert(data_path="rotation_quaternion", frame=frame)

    # quaternion log entries, (x, y, z, w) order
    chaser_q = None
    if chaser_mesh is not None:
        q = chaser_mesh.rotation_quaternion
        chaser_q = [float(q.x), float(q.y), float(q.z), float(q.w)]
    rso_q_log = None
    if rso_quat is not None:
        rso_q_log = [float(rso_quat.x), float(rso_quat.y), float(rso_quat.z), float(rso_quat.w)]
    return {"chaser_q_xyzw": chaser_q, "rso_q_xyzw": rso_q_log}


# ---------------------------------------------------------------------------
# RSO V-bar render pass
# ---------------------------------------------------------------------------

def render_rso_cam_rgb(
    scene,
    rso_cam,
    chaser_mesh,
    rso_obj,
    frame: int,
    scenario_root: Path,
    depth_nodes=None,
):
    """RGB + depth render from the RSO V-bar camera.

    - Writes RGB to scenario_root/rso_cam/images/frame_NNNNN.png via Cycles
      direct file write (compositor bypassed via scene.use_nodes=False).
    - Writes depth EXR + PNG to scenario_root/rso_cam/depth/depth_NNNN.* by
      retargeting the existing depth FileOutput nodes' base_path. Skipped if
      no depth nodes were configured.
    """
    out_dir = scenario_root / "rso_cam" / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"frame_{frame:05}.png"
    rso_depth_dir = scenario_root / "rso_cam" / "depth"
    if depth_nodes:
        rso_depth_dir.mkdir(parents=True, exist_ok=True)
    if out_file.exists():
        return str(out_file)

    prev_camera = scene.camera
    prev_path = scene.render.filepath
    prev_fmt = scene.render.image_settings.file_format
    prev_mode = scene.render.image_settings.color_mode
    prev_use_nodes = scene.use_nodes
    prev_film_trans = scene.render.film_transparent
    _depth_state = []  # list of (node, prev_base, prev_mute)
    try:
        if chaser_mesh is not None:
            chaser_mesh.hide_render = False
            for child in chaser_mesh.children_recursive:
                child.hide_render = False
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGB"
        scene.render.film_transparent = False
        # no depth nodes -> bypass compositor; depth nodes -> keep it on and
        # retarget the depth file outputs to rso_cam/depth
        if depth_nodes:
            scene.use_nodes = True
            for _dn in depth_nodes:
                _depth_state.append((_dn, _dn.base_path, _dn.mute))
                _dn.base_path = str(rso_depth_dir)
                _dn.mute = False
        else:
            scene.use_nodes = False
        scene.camera = rso_cam
        scene.render.filepath = str(out_file)
        bpy.ops.render.render(write_still=True)
    finally:
        for _dn, _bp, _mu in _depth_state:
            _dn.base_path = _bp
            _dn.mute = _mu
        scene.camera = prev_camera
        scene.render.filepath = prev_path
        scene.render.image_settings.file_format = prev_fmt
        scene.render.image_settings.color_mode = prev_mode
        scene.use_nodes = prev_use_nodes
        scene.render.film_transparent = prev_film_trans
    return str(out_file)


def render_rso_cam_mask(
    scene,
    rso_cam,
    chaser_mesh,
    frame: int,
    scenario_root: Path,
    depth_nodes=None,
    label_mats: dict = None,
    label_names: set = None,
):
    """Render a per-component segmentation mask of the chaser from rso_cam.

    Mirrors the chaser_cam mask render: each named sub-mesh of the chaser
    gets its labels-JSON color, everything else in the scene is hidden, the
    film is transparent. Single-pass, 1-sample, BOX filter, no denoise so
    pixel colors are exact hex codes.

    label_mats: dict {mesh_name: bpy.types.Material with emission color}
    label_names: set {mesh_name, ...} that should be visible
    Falls back to a single-class binary white mask if these are not provided.
    """
    if chaser_mesh is None:
        return None
    out_dir = scenario_root / "rso_cam" / "masks"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"mask_{frame:05}.png"
    if frame <= 2:
        print(f"[dual_camera][MASK] frame {frame}: entering render_rso_cam_mask, "
              f"out_file_exists={out_file.exists()}, label_mats={len(label_mats) if label_mats else 0}, "
              f"label_names={sorted(label_names) if label_names else None}", flush=True)
    if out_file.exists():
        return str(out_file)
    if frame <= 2:
        chaser_set_meshes = [c for c in ([chaser_mesh] + list(chaser_mesh.children_recursive)) if c.type == "MESH"]
        for cm in chaser_set_meshes[:3]:
            mat_count = len(cm.data.materials) if (cm.data and cm.data.materials) else 0
            print(f"[dual_camera][MASK] frame {frame}: mesh '{cm.name}' has {mat_count} materials, "
                  f"hide_render={cm.hide_render}", flush=True)

    # Snapshot scene-wide state we will mutate
    prev_camera = scene.camera
    prev_path = scene.render.filepath
    prev_fmt = scene.render.image_settings.file_format
    prev_mode = scene.render.image_settings.color_mode
    prev_trans = scene.render.film_transparent
    prev_use_nodes = scene.use_nodes
    prev_samples = scene.cycles.samples
    prev_filter_type = scene.cycles.pixel_filter_type
    prev_filter_width = scene.cycles.filter_width
    prev_use_denoising = scene.cycles.use_denoising
    prev_view_xfm = scene.view_settings.view_transform
    prev_look = scene.view_settings.look

    chaser_set = set([chaser_mesh])
    chaser_set.update(chaser_mesh.children_recursive)
    hide_stash = []
    mat_stash = []
    _depth_state = []

    # Default to binary white if no labels provided
    if not label_mats or not label_names:
        fallback_mat = bpy.data.materials.get("__rso_cam_chaser_mask")
        if fallback_mat is None:
            fallback_mat = bpy.data.materials.new("__rso_cam_chaser_mask")
            fallback_mat.use_nodes = True
            nt = fallback_mat.node_tree
            for n in list(nt.nodes):
                nt.nodes.remove(n)
            e = nt.nodes.new("ShaderNodeEmission")
            e.inputs[0].default_value = (1.0, 1.0, 1.0, 1.0)
            e.inputs[1].default_value = 1.0
            o = nt.nodes.new("ShaderNodeOutputMaterial")
            nt.links.new(e.outputs[0], o.inputs[0])
        label_mats = None  # signal fallback
        label_names = None

    # log name matching on the first couple of frames
    if frame == 0 or frame == 1:
        names = [o.name for o in chaser_set if o.type == "MESH"]
        print(f"[dual_camera] mask render frame {frame}: chaser_set meshes ({len(names)}): {names}")
        if label_names:
            print(f"[dual_camera] mask render frame {frame}: label_names: {sorted(label_names)}")

    # Hide everything (including the RSO and Earth and atmo and stars)
    for o in bpy.data.objects:
        try:
            hide_stash.append((o, o.hide_render))
        except Exception:
            pass
        if o not in chaser_set:
            try:
                o.hide_render = True
            except Exception:
                pass

    # strip Blender's ".001"/".002" suffix (added for the 2nd copy of a GLB) so
    # names match the labels JSON's canonical bare names (e.g. "Body")
    def _basename(n):
        if "." in n:
            head, tail = n.rsplit(".", 1)
            if tail.isdigit():
                return head
        return n

    # Swap chaser materials per-component if labels provided, else binary
    for o in chaser_set:
        if o.type != "MESH" or not o.data or not o.data.materials:
            continue
        mat_stash.append((o, [m for m in o.data.materials]))
        if label_mats is not None:
            obj_base = _basename(o.name)
            lm = label_mats.get(obj_base) or label_mats.get(o.name)
            if lm is not None and (obj_base in label_names or o.name in label_names):
                for i in range(len(o.data.materials)):
                    o.data.materials[i] = lm
                try:
                    o.hide_render = False
                except Exception:
                    pass
            else:
                # chaser sub-mesh has no label entry: hide from this mask pass
                try:
                    o.hide_render = True
                except Exception:
                    pass
        else:
            for i in range(len(o.data.materials)):
                o.data.materials[i] = fallback_mat
            try:
                o.hide_render = False
            except Exception:
                pass

    if depth_nodes:
        for _dn in depth_nodes:
            _depth_state.append((_dn, _dn.mute))
            _dn.mute = True
    try:
        scene.render.film_transparent = True
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGBA"
        scene.use_nodes = False
        scene.cycles.samples = 1
        scene.cycles.pixel_filter_type = 'BOX'
        scene.cycles.filter_width = 0.01
        scene.cycles.use_denoising = False
        try:
            scene.view_settings.view_transform = 'Raw'
        except Exception:
            scene.view_settings.view_transform = 'Standard'
        scene.view_settings.look = 'None'
        scene.camera = rso_cam
        scene.render.filepath = str(out_file)
        bpy.ops.render.render(write_still=True)
    finally:
        for o, mats in mat_stash:
            for i, m in enumerate(mats):
                if i < len(o.data.materials):
                    o.data.materials[i] = m
        for o, h in hide_stash:
            try:
                o.hide_render = h
            except Exception:
                pass
        for _dn, _mu in _depth_state:
            _dn.mute = _mu
        scene.camera = prev_camera
        scene.render.filepath = prev_path
        scene.render.image_settings.file_format = prev_fmt
        scene.render.image_settings.color_mode = prev_mode
        scene.render.film_transparent = prev_trans
        scene.use_nodes = prev_use_nodes
        scene.cycles.samples = prev_samples
        scene.cycles.pixel_filter_type = prev_filter_type
        scene.cycles.filter_width = prev_filter_width
        scene.cycles.use_denoising = prev_use_denoising
        scene.view_settings.view_transform = prev_view_xfm
        scene.view_settings.look = prev_look
    return str(out_file)


# ---------------------------------------------------------------------------
# Chaser-mesh mask state (mirror of the Earth-shader _apply_mask_state but
# segmenting the chaser instead of the RSO)
# ---------------------------------------------------------------------------

def apply_chaser_mask_state(chaser_mesh, label_mats: dict, label_names: set, all_objects):
    """Hide everything except the chaser mesh (and its children), and replace
    chaser component materials with the per-name mask label materials.

    Returns (mat_stash, hide_stash) for restore."""
    mat_stash = {}
    hide_stash = {}
    if chaser_mesh is None:
        return mat_stash, hide_stash
    chaser_set = set([chaser_mesh])
    chaser_set.update(chaser_mesh.children_recursive)
    for o in all_objects:
        try:
            hide_stash[o.name] = (o.hide_render, o.hide_viewport)
        except Exception:
            pass
        if o not in chaser_set:
            try:
                o.hide_render = True
            except Exception:
                pass
    for o in chaser_set:
        if o.type != "MESH":
            continue
        if o.name in label_names and o.name in label_mats:
            mat_stash[o.name] = [m for m in o.data.materials]
            lm = label_mats[o.name]
            for i in range(len(o.data.materials)):
                o.data.materials[i] = lm
            try:
                o.hide_render = False
            except Exception:
                pass
        else:
            # chaser child without a label entry: hide from mask render
            try:
                o.hide_render = True
            except Exception:
                pass
    return mat_stash, hide_stash


def hide_chaser_for_chaser_cam(chaser_mesh):
    """Hide the chaser mesh from the chaser-camera render so the camera (which
    sits at the chaser origin) doesn't see the inside of its own model."""
    if chaser_mesh is None:
        return
    chaser_mesh.hide_render = True
    for child in chaser_mesh.children_recursive:
        child.hide_render = True


def show_chaser_for_rso_cam(chaser_mesh):
    """Unhide the chaser mesh (and children) for the RSO-camera render."""
    if chaser_mesh is None:
        return
    chaser_mesh.hide_render = False
    for child in chaser_mesh.children_recursive:
        child.hide_render = False


# ---------------------------------------------------------------------------
# Quaternions JSON log
# ---------------------------------------------------------------------------

class QuaternionLog:
    """Accumulates per-frame quaternions for chaser + RSO, writes JSON at end."""
    def __init__(self):
        self.entries = []

    def append(self, frame: int, chaser_q_xyzw, rso_q_xyzw):
        self.entries.append({
            "frame": int(frame),
            "chaser_q_xyzw": list(chaser_q_xyzw) if chaser_q_xyzw else None,
            "rso_q_xyzw": list(rso_q_xyzw) if rso_q_xyzw else None,
        })

    def write(self, scenario_root: Path):
        path = scenario_root / "quaternions.json"
        path.write_text(json.dumps({
            "convention": "(x, y, z, w) -- ROS/scipy ordering",
            "frames": self.entries,
        }, indent=2))
        print(f"[dual_camera] wrote {path} ({len(self.entries)} frames)")
        return str(path)
