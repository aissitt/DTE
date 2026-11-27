"""Object import and satellite setup for DTE: importing and scaling satellite CAD,
positioning Earth/Moon/Sun, and building the star dome."""

import bpy
import os
import numpy as np
from mathutils import Vector
from pathlib import Path
import json

from config_loader import find_repo_root, run_config

import math

# Skyfield imports
from skyfield.api import load

# Import utility functions
from utils import (
    meters_to_BU, BU_to_meters, km_to_BU,
    SCENE_UNIT_IN_METERS, EARTH_RADIUS_KM, MEAN_SUN_DISTANCE_KM, BASE_SOLAR_ENERGY,
    to_scene_units_km, get_rso_eci_km, load_ephemeris,
)
from orbit_utils import calculate_angular_velocity

# Import shader functions
from shaders import setup_moon_shader, setup_moon_principled_shader

# =================
# CONSTANTS
# =================

_REPO_ROOT = find_repo_root()
def scale_mode():
    """Satellite scaling mode from the run config, read when a satellite is imported."""
    return str(run_config().get("satellite_scale_mode") or "per_axis").lower()

def _labeling_cfg() -> dict:
    lbl = run_config().get("labeling", {})
    return lbl.get("dte", lbl) if isinstance(lbl, dict) else {}

def _resolve_repo_path(path_value: str | None) -> str | None:
    if not path_value:
        return None
    p = Path(path_value)
    if p.is_absolute():
        return str(p)
    return str((_REPO_ROOT / p).resolve())
def cad_dir():
    """CAD root for this run, resolved when a model is imported.

    Reads cad_dir from the run config, so a task config that points somewhere else
    takes effect; relative paths resolve against the repo root. Falls back to the CAD
    folder beside the .blend.
    """
    value = run_config().get('cad_dir')
    if value:
        p = Path(value)
        return str(p if p.is_absolute() else (_REPO_ROOT / p).resolve())
    try:
        return bpy.path.abspath("//../CAD")
    except Exception:
        return str((_REPO_ROOT / 'CAD').resolve())


def raw_cad_dirs():
    """Folders holding unsegmented CAD models, in search order.

    Raw models live in <cad_dir>/raw/, which is gitignored: a fresh clone does not have it.
    The CAD root is still searched because a task config's cad_dir may point at a flat
    folder of models.
    """
    root = cad_dir()
    return [os.path.join(root, "raw"), root]


# lookup of available CAD files keyed by canonicalized stem
def _build_cad_index(cad_roots: list[str]) -> dict:
    idx = {}
    try:
        for cad_root in cad_roots:
            p = Path(cad_root)
            if not p.exists():
                continue
            for ext in (".glb", ".fbx"):
                for fp in p.glob(f"*{ext}"):
                    stem = fp.stem
                    stems = idx.setdefault(_canon_sat_name(stem), [])
                    if stem not in stems:
                        stems.append(stem)
    except Exception:
        return idx
    return idx


_CAD_INDEX = {}


def cad_index():
    """CAD stems available under the current CAD root, keyed by canonical satellite name."""
    root = cad_dir()
    if root not in _CAD_INDEX:
        _CAD_INDEX[root] = _build_cad_index(raw_cad_dirs())
        print(f"[import_objects] CAD index for {root}: {len(_CAD_INDEX[root])} names")
    return _CAD_INDEX[root]


# ============================
# IMAGE RELINK (CAD MATERIALS)
# ============================

_IMAGE_INDEX = None
_IMAGE_INDEX_ROOT = None

def _strip_blender_numeric_suffix(name: str) -> str:
    # strip Blender's .001/.002 dup suffix, keep any real extension
    if not name:
        return name
    parts = name.rsplit(".", 1)
    if len(parts) == 2 and parts[1].isdigit() and len(parts[1]) <= 3:
        return parts[0]
    return name

def _canon_image_key(name: str) -> str:
    if not name:
        return ""
    base = _strip_blender_numeric_suffix(name)
    # drop image extension too
    for _ in range(2):
        stem, ext = os.path.splitext(base)
        if ext.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".exr", ".bmp"}:
            base = stem
        else:
            base = stem if ext == "" else base
            break
    base = base.lower()
    if base.startswith("cassini_"):
        base = base[len("cassini_"):]
    # drop non-alphanumeric to normalize underscores/dashes
    base = "".join(ch for ch in base if ch.isalnum())
    return base

def _build_image_index(root_dirs: list[str]) -> dict:
    idx = {}
    exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".exr", ".bmp"}
    for root in root_dirs:
        if not root or not os.path.isdir(root):
            continue
        for dirpath, _, filenames in os.walk(root):
            for fn in filenames:
                ext = os.path.splitext(fn)[1].lower()
                if ext not in exts:
                    continue
                full = os.path.join(dirpath, fn)
                key = fn.lower()
                idx.setdefault(key, full)
                stem = os.path.splitext(fn)[0].lower()
                idx.setdefault(stem, full)
                canon = _canon_image_key(fn)
                if canon:
                    idx.setdefault(canon, full)
    return idx

def _get_image_index() -> dict:
    """Image lookup for the current CAD root, rebuilt when the run config points elsewhere."""
    global _IMAGE_INDEX, _IMAGE_INDEX_ROOT
    root = cad_dir()
    if _IMAGE_INDEX is None or _IMAGE_INDEX_ROOT != root:
        textures_dir = str((_REPO_ROOT / "Textures").resolve())
        _IMAGE_INDEX = _build_image_index([root, textures_dir])
        _IMAGE_INDEX_ROOT = root
        print(f"[import_objects] Image index built with {len(_IMAGE_INDEX)} keys under {root} + Textures")
    return _IMAGE_INDEX

def _relink_missing_images_for_objects(objs):
    idx = _get_image_index()
    fixed = 0
    checked = 0
    for obj in objs:
        if obj.type != "MESH":
            continue
        for mat in (obj.data.materials or []):
            if not mat or not mat.use_nodes or not mat.node_tree:
                continue
            for node in mat.node_tree.nodes:
                if node.type != "TEX_IMAGE":
                    continue
                img = node.image
                if img is None:
                    continue
                # leave packed images alone
                if getattr(img, "packed_file", None) is not None:
                    continue
                checked += 1
                # already-valid filepath, skip
                try:
                    current_path = bpy.path.abspath(img.filepath) if img.filepath else ""
                except Exception:
                    current_path = img.filepath or ""
                if current_path and os.path.exists(current_path):
                    continue
                # match by image name or filepath basename
                name = os.path.basename(img.filepath) if img.filepath else img.name
                name = _strip_blender_numeric_suffix(name)
                key = name.lower() if name else ""
                cand = idx.get(key)
                if cand is None and name:
                    stem = os.path.splitext(name)[0].lower()
                    cand = idx.get(stem)
                if cand is None and name:
                    cand = idx.get(_canon_image_key(name))
                if cand and os.path.exists(cand):
                    try:
                        img.filepath = cand
                        img.reload()
                        fixed += 1
                    except Exception:
                        pass
    if checked > 0:
        print(f"[import_objects] Relinked {fixed}/{checked} missing image paths")

# ============================
# SATELLITE SIZE DATABASE (X, Y, Z) in METERS
# ============================

DEFAULT_SAT_SIZE_M = (3.0, 3.0, 3.0)

def _canon_sat_name(name: str) -> str:
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


def _sat_entry(name):
    """The raw CAD/Sat_Dimensions.json entry for a satellite name or alias, or None."""
    key = _canon_sat_name(name)
    try:
        with open(_REPO_ROOT / "CAD" / "Sat_Dimensions.json", "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return None
    for e in data if isinstance(data, list) else []:
        if isinstance(e, dict) and key in {_canon_sat_name(e.get("Satellite", ""))} | {
                _canon_sat_name(a) for a in e.get("Aliases", []) or []}:
            return e
    return None


def _load_sat_dimensions_json() -> tuple[dict, dict, dict, dict, dict]:
    """Load per-satellite dimensions/overrides from CAD/Sat_Dimensions.json.

    Returns (stowed, extended, cad_names, body_rotations, skip_scale, scale_modes);
    dimension values are in meters keyed by canonicalized satellite name.
    """
    stowed = {}
    extended = {}
    cad_names = {}
    body_rotations = {}
    skip_scale = {}
    scale_modes = {}
    try:
        json_path = (_REPO_ROOT / "CAD" / "Sat_Dimensions.json").resolve()
        if not json_path.exists():
            print(f"[import_objects] WARNING: Sat_Dimensions.json not found at {json_path}")
            return stowed, extended, cad_names, body_rotations, skip_scale, scale_modes
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            print("[import_objects] WARNING: Sat_Dimensions.json must be a list of entries.")
            return stowed, extended, cad_names, body_rotations, skip_scale, scale_modes
        for entry in data:
            if not isinstance(entry, dict):
                continue
            name = entry.get("Satellite")
            if not name:
                continue
            key = _canon_sat_name(name)
            # optional CAD filename override (without extension)
            cad_override = entry.get("CadModel") or entry.get("CADModel") or entry.get("cad_model")
            if cad_override:
                cad_names[key] = str(cad_override)
            # optional body rotation (deg, applied after scaling) to fix GLBs whose
            # native axes don't match the LVLH convention
            br = entry.get("BodyRotationDeg")
            if isinstance(br, (list, tuple)) and len(br) == 3:
                try:
                    body_rotations[key] = (float(br[0]), float(br[1]), float(br[2]))
                except Exception:
                    pass
            if entry.get("SkipScaling") is True:
                skip_scale[key] = True
            # scale mode override ("uniform" | "per_axis"); use "uniform" when the GLB's
            # axis ratios don't match the target AxisMap ratios (per-axis would distort)
            sm = entry.get("ScaleMode")
            if isinstance(sm, str) and sm.strip().lower() in ("uniform", "per_axis"):
                scale_modes[key] = sm.strip().lower()
            # extended (default) dims, cm -> m; prefer AxisMap/X/Y/Z if provided
            try:
                axis_map = entry.get("AxisMap", {})
                if isinstance(axis_map, dict) and axis_map:
                    def _val_from_axis(axis_name):
                        src = axis_map.get(axis_name)
                        if not src:
                            return 0.0
                        return float(entry.get(src, 0)) / 100.0
                    x = _val_from_axis("X")
                    y = _val_from_axis("Y")
                    z = _val_from_axis("Z")
                    if x > 0 and y > 0 and z > 0:
                        extended[key] = (x, y, z)
                if key not in extended:
                    x = float(entry.get("X_cm", 0)) / 100.0
                    y = float(entry.get("Y_cm", 0)) / 100.0
                    z = float(entry.get("Z_cm", 0)) / 100.0
                    if x > 0 and y > 0 and z > 0:
                        extended[key] = (x, y, z)
                if key not in extended:
                    # Depth_cm / Length_cm / Height_cm naming
                    depth_cm = entry.get("Depth_cm", None)
                    length_cm = entry.get("Length_cm", None)
                    height_cm = entry.get("Height_cm", None)
                    if depth_cm is not None and length_cm is not None and height_cm is not None:
                        d = float(depth_cm) / 100.0
                        l = float(length_cm) / 100.0
                        h = float(height_cm) / 100.0
                        if d > 0 and l > 0 and h > 0:
                            # axis mapping: X=Depth, Y=Length, Z=Height
                            extended[key] = (d, l, h)
                if key not in extended:
                    # legacy Width/Height/Depth naming
                    w = float(entry.get("Width_cm", 0)) / 100.0
                    h = float(entry.get("Height_cm", 0)) / 100.0
                    d = float(entry.get("Depth_cm", 0)) / 100.0
                    if w > 0 and h > 0 and d > 0:
                        # legacy mapping: X=Height, Y=Width, Z=Depth
                        extended[key] = (h, w, d)
            except Exception:
                pass
            # optional stowed dims, cm -> m; prefer AxisMapStowed / Stowed_X/Y/Z if provided
            try:
                axis_map_stowed = entry.get("AxisMapStowed", {})
                if isinstance(axis_map_stowed, dict) and axis_map_stowed:
                    def _val_from_axis_stowed(axis_name):
                        src = axis_map_stowed.get(axis_name)
                        if not src:
                            return 0.0
                        return float(entry.get(src, 0)) / 100.0
                    sx = _val_from_axis_stowed("X")
                    sy = _val_from_axis_stowed("Y")
                    sz = _val_from_axis_stowed("Z")
                    if sx > 0 and sy > 0 and sz > 0:
                        stowed[key] = (sx, sy, sz)
                if key not in stowed:
                    sx = float(entry.get("Stowed_X_cm", 0)) / 100.0
                    sy = float(entry.get("Stowed_Y_cm", 0)) / 100.0
                    sz = float(entry.get("Stowed_Z_cm", 0)) / 100.0
                    if sx > 0 and sy > 0 and sz > 0:
                        stowed[key] = (sx, sy, sz)
                if key not in stowed:
                    sw = float(entry.get("Stowed_Width_cm", 0)) / 100.0
                    sh = float(entry.get("Stowed_Height_cm", 0)) / 100.0
                    sd = float(entry.get("Stowed_Depth_cm", 0)) / 100.0
                    if sw > 0 and sh > 0 and sd > 0:
                        # legacy mapping: X=Height, Y=Width, Z=Depth
                        stowed[key] = (sh, sw, sd)
            except Exception:
                pass
            for alias in entry.get("Aliases", []) or []:
                akey = _canon_sat_name(alias)
                for table in (stowed, extended, cad_names, body_rotations, skip_scale, scale_modes):
                    if key in table:
                        table[akey] = table[key]
        # stowed falls back to extended when missing
        for k, v in extended.items():
            stowed.setdefault(k, v)
        if not extended:
            print("[import_objects] WARNING: Sat_Dimensions.json loaded but no valid dimensions found.")
        else:
            print(f"[import_objects] Loaded satellite dimensions: {sorted(extended.keys())}")
    except Exception as e:
        print(f"[import_objects] WARNING: Failed to load Sat_Dimensions.json: {e}")
    return stowed, extended, cad_names, body_rotations, skip_scale, scale_modes

# load once at import time
SATELLITE_SIZES_M, SATELLITE_SIZES_EXTENDED_M, SATELLITE_CAD_NAME, SATELLITE_BODY_ROT, SATELLITE_SKIP_SCALE, SATELLITE_SCALE_MODE = _load_sat_dimensions_json()

# ============================
# SATELLITE DIMENSION EXPORT
# ============================

def get_satellite_dimensions(RSO_name, extended=True):
    """Satellite (x, y, z) dimensions in meters.

    extended=True uses deployed-panel dims, False uses stowed.
    """
    key = _canon_sat_name(RSO_name)
    if extended:
        return SATELLITE_SIZES_EXTENDED_M.get(key, SATELLITE_SIZES_M.get(key, DEFAULT_SAT_SIZE_M))
    else:
        return SATELLITE_SIZES_M.get(key, DEFAULT_SAT_SIZE_M)

def get_satellite_cross_sectional_area(RSO_name, extended=True):
    """Largest face area (m^2) of the satellite's bounding box."""
    dims = get_satellite_dimensions(RSO_name, extended)

    areas = [
        dims[0] * dims[1],  # length x width
        dims[0] * dims[2],  # length x height
        dims[1] * dims[2]   # width x height
    ]

    return max(areas)

def get_satellite_info(RSO_name):
    """Summary dict of a satellite's dimensions, cross-section, and equivalent radius."""
    standard_dims = get_satellite_dimensions(RSO_name, extended=False)
    extended_dims = get_satellite_dimensions(RSO_name, extended=True)
    max_area = get_satellite_cross_sectional_area(RSO_name, extended=True)
    
    return {
        'name': RSO_name,
        'dimensions_standard_m': standard_dims,
        'dimensions_extended_m': extended_dims,
        'max_cross_sectional_area_m2': max_area,
        'has_deployable_panels': standard_dims != extended_dims,
        'max_dimension_m': max(extended_dims),
        'equivalent_radius_m': np.sqrt(max_area / np.pi)
    }

# =====================
# OBJECT MANAGEMENT
# =====================

def remove_existing_object(obj_name):
    """Remove an object by name if it exists."""
    if obj_name in bpy.data.objects:
        bpy.data.objects.remove(bpy.data.objects[obj_name], do_unlink=True)
        print(f"Removed existing object: {obj_name}")

def force_debug_material(obj):
    """Apply a bright emissive debug material to an object for visibility testing."""
    mat = bpy.data.materials.new("DebugMat")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        mat.node_tree.nodes.remove(bsdf)
    emit = mat.node_tree.nodes.new("ShaderNodeEmission")
    output = mat.node_tree.nodes.get("Material Output")
    mat.node_tree.links.new(emit.outputs[0], output.inputs[0])
    emit.inputs[0].default_value = (1, 0.5, 0.0, 1)  # bright orange
    obj.data.materials.clear()
    obj.data.materials.append(mat)


# =====================
# SATELLITE MATERIALS
# =====================

def _iter_meshes_under(root_obj):
    if root_obj is None:
        return []
    meshes = []
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        cur = obj
        while cur is not None:
            if cur == root_obj:
                meshes.append(obj)
                break
            cur = getattr(cur, "parent", None)
    return meshes


def set_texture_fallback_color(root_obj, color=(0.0, 1.0, 0.0, 1.0)):
    """Set the Base Color default on texture-linked Principled BSDFs to a fallback color.

    The default only shows through when the linked texture fails (missing image,
    broken UV), so a bright color makes texture failures obvious. color is RGBA,
    default neon green.
    """
    meshes = _iter_meshes_under(root_obj)
    if not meshes:
        return
    patched = 0
    for obj in meshes:
        for mat in (obj.data.materials or []):
            if not mat or not mat.use_nodes or not mat.node_tree:
                continue
            for node in mat.node_tree.nodes:
                if node.type != "BSDF_PRINCIPLED":
                    continue
                bc = node.inputs.get("Base Color")
                if bc and bc.is_linked:
                    bc.default_value = color
                    patched += 1
    if patched:
        print(f"[TexFallback] Set {patched} texture-linked materials to fallback "
              f"#{int(color[0]*255):02X}{int(color[1]*255):02X}{int(color[2]*255):02X} "
              f"under '{root_obj.name}'.")


def _image_mean_luminance(img):
    px = np.empty(len(img.pixels), dtype=np.float32)
    img.pixels.foreach_get(px)
    rgb = px.reshape(-1, 4)[:, :3]
    if img.colorspace_settings.name == 'sRGB':
        rgb = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return float((rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)).mean())


def apply_spacecraft_materials(root_obj, rso_name, config_path=None):
    """Set the satellite's Principled BSDFs from measured material classes.

    configs/spacecraft_materials.json assigns each material of a segmented CAD model a
    class (base colour, metallic, roughness, and IOR or F82 edge tint, from
    docs/SPACECRAFT_MATERIALS.md). Suffix ':detail' keeps the material's image texture
    as luminance detail around the class colour (texture / its mean luminance), ':drop'
    removes a baked ambient-occlusion texture, and 'keep' leaves the material as
    modelled. Normal maps are kept. Materials with no assignment are reported.
    """
    path = Path(config_path) if config_path else Path(find_repo_root()) / "configs" / "spacecraft_materials.json"
    cfg = json.loads(path.read_text())
    assign = cfg["assignments"].get(rso_name)
    if assign is None:
        print(f"[SatMat] No measured-material assignment for '{rso_name}'; materials left as modelled.")
        return
    classes = cfg["classes"]
    done, missing = set(), set()
    for obj in _iter_meshes_under(root_obj):
        for mat in (obj.data.materials or []):
            if not mat or mat.name in done or not mat.use_nodes:
                continue
            done.add(mat.name)
            spec = assign.get(mat.name)
            if spec is None:
                missing.add(mat.name)
                continue
            if spec == "keep":
                continue
            cls_name, _, mode = spec.partition(":")
            cls = classes[cls_name]
            nt = mat.node_tree
            bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf is None:
                missing.add(mat.name)
                continue
            base = bsdf.inputs["Base Color"]
            tex = base.links[0].from_node if base.is_linked else None
            for link in list(base.links):
                nt.links.remove(link)
            color = tuple(cls["base_color"]) + (1.0,)
            if mode == "detail" and tex is not None and tex.type == "TEX_IMAGE" and tex.image:
                mean = max(_image_mean_luminance(tex.image), 1e-4)
                bw = nt.nodes.new("ShaderNodeRGBToBW")
                links_in = tex.outputs["Color"]
                nt.links.new(links_in, bw.inputs["Color"])
                scale = nt.nodes.new("ShaderNodeMath")
                scale.operation = "DIVIDE"
                nt.links.new(bw.outputs["Val"], scale.inputs[0])
                scale.inputs[1].default_value = mean
                mix = nt.nodes.new("ShaderNodeMixRGB")
                mix.blend_type = "MULTIPLY"
                mix.use_clamp = True
                mix.inputs["Fac"].default_value = 1.0
                mix.inputs["Color1"].default_value = color
                nt.links.new(scale.outputs["Value"], mix.inputs["Color2"])
                nt.links.new(mix.outputs["Color"], base)
            else:
                base.default_value = color
            for key in ("Metallic", "Roughness"):
                inp = bsdf.inputs[key]
                for link in list(inp.links):
                    nt.links.remove(link)
            bsdf.inputs["Metallic"].default_value = cls["metallic"]
            bsdf.inputs["Roughness"].default_value = cls["roughness"]
            if "ior" in cls and "IOR" in bsdf.inputs:
                bsdf.inputs["IOR"].default_value = cls["ior"]
            if "specular_tint" in cls and "Specular Tint" in bsdf.inputs:
                bsdf.inputs["Specular Tint"].default_value = tuple(cls["specular_tint"]) + (1.0,)
            if "Specular IOR Level" in bsdf.inputs:
                bsdf.inputs["Specular IOR Level"].default_value = 0.5
    print(f"[SatMat] Measured materials applied to {len(done) - len(missing)} materials of '{rso_name}'"
          + (f"; unassigned: {sorted(missing)}" if missing else ""))


def soften_satellite_materials(root_obj, roughness=0.95, metallic=0.0, specular=0.0, remove_normal=True):
    """Reduce reflectivity on satellite Principled BSDFs to look closer to solid mode.

    Leaves base-color links intact; optionally drops normal maps and metallic/specular.
    """
    meshes = _iter_meshes_under(root_obj)
    if not meshes:
        print("[SatMat] No satellite meshes found to soften.")
        return

    changed = 0
    for obj in meshes:
        for mat in (obj.data.materials or []):
            if not mat or not mat.use_nodes or not mat.node_tree:
                continue
            for node in mat.node_tree.nodes:
                if node.type != "BSDF_PRINCIPLED":
                    continue
                if "Roughness" in node.inputs:
                    node.inputs["Roughness"].default_value = roughness
                if "Metallic" in node.inputs:
                    node.inputs["Metallic"].default_value = metallic
                    try:
                        if node.inputs["Metallic"].is_linked:
                            for link in list(node.inputs["Metallic"].links):
                                mat.node_tree.links.remove(link)
                    except Exception:
                        pass
                if "Specular" in node.inputs:
                    node.inputs["Specular"].default_value = specular
                    try:
                        if node.inputs["Specular"].is_linked:
                            for link in list(node.inputs["Specular"].links):
                                mat.node_tree.links.remove(link)
                    except Exception:
                        pass
                if "Specular IOR Level" in node.inputs:
                    node.inputs["Specular IOR Level"].default_value = specular
                if remove_normal and "Normal" in node.inputs:
                    try:
                        if node.inputs["Normal"].is_linked:
                            for link in list(node.inputs["Normal"].links):
                                mat.node_tree.links.remove(link)
                    except Exception:
                        pass
                changed += 1
    print(f"[SatMat] Softened {changed} Principled materials under '{root_obj.name}'.")


# =====================
# SATELLITE IMPORT
# =====================

def import_and_rescale_satellite(RSO_name, location=(0, 0, 0), debug=False, label_cfg=None):
    """Import a satellite CAD model and rescale it to its database dimensions.

    Returns the parent empty holding the imported meshes (or None if not found).
    debug applies a bright debug material. label_cfg is the active run's labeling.dte
    config; falls back to the repo default if not passed.
    """
    # Locate the file. Segmented models are the default with labeling on or off: they carry the approved materials, and raw
    # models are not in the repo. labeling.dte.use_segmented_glb = false asks for the raw model.
    label_cfg = label_cfg if label_cfg is not None else _labeling_cfg()
    use_segmented = bool(label_cfg.get("use_segmented_glb", True))
    seg_dir = (_resolve_repo_path(label_cfg.get("segmented_cad_dir")) or os.path.join(cad_dir(), "segmented")) if use_segmented else None
    seg_glb = _resolve_repo_path(label_cfg.get("segmented_glb")) if use_segmented else None

    def _candidate_names(name: str) -> list[str]:
        nm = str(name)
        stripped = nm.replace("-", "").replace("_", "")
        names = [nm]
        if stripped != nm:
            names.append(stripped)
        # optional CAD override from JSON
        key = _canon_sat_name(name)
        cad_override = SATELLITE_CAD_NAME.get(key)
        if cad_override:
            names.insert(0, cad_override)
        # include any CAD stems whose canonical form matches the satellite name
        for stem in cad_index().get(key, []):
            if stem not in names:
                names.append(stem)
        return names

    sat_path = None
    if use_segmented:
        candidates = []
        if seg_glb:
            candidates.append(seg_glb)
        if seg_dir:
            for ext in [".glb", ".fbx"]:
                for nm in _candidate_names(RSO_name):
                    candidates.append(os.path.join(seg_dir, f"sat_components_{nm}{ext}"))
        for cand in candidates:
            if cand and os.path.exists(cand):
                sat_path = cand
                break
        if sat_path:
            # warn if segmented CAD name doesn't match RSO_name
            try:
                base = Path(sat_path).stem.lower().removeprefix("sat_components_")
                if base != str(RSO_name).lower():
                    print(f"[import_objects] WARNING: segmented CAD '{base}' does not match RSO_name '{RSO_name}'.")
            except Exception:
                pass
            print(f"[import_objects] Using segmented CAD: {sat_path}")
        else:
            print(f"[import_objects] WARNING: segmented CAD not found for '{RSO_name}', falling back to raw CAD in {raw_cad_dirs()}.")
    else:
        print(f"[import_objects] use_segmented_glb is false; using raw CAD for '{RSO_name}'.")

    if sat_path is None:
        for search_dir in raw_cad_dirs():
            for ext in [".glb", ".fbx"]:
                for nm in _candidate_names(RSO_name):
                    cand = os.path.join(search_dir, f"{nm}{ext}")
                    if os.path.exists(cand):
                        sat_path = cand
                        break
                if sat_path:
                    break
            if sat_path:
                break
        if sat_path is None:
            print(f"[Error] No .glb or .fbx found for '{RSO_name}' in {raw_cad_dirs()}")
            return

    ext = os.path.splitext(sat_path)[1].lower()

    # import GLB or FBX
    before = set(bpy.data.objects)
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=sat_path)
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=sat_path)
    after = set(bpy.data.objects)
    imported_objs = list(after - before)

    # drop stray default-cube meshes that some GLBs ship with
    stray_cubes = [o for o in imported_objs if o.type == 'MESH' and o.name.lower().startswith('cube')]
    for o in stray_cubes:
        print(f"[import_objects] Removing stray mesh '{o.name}' from '{RSO_name}' import (likely default Blender cube in source GLB).")
        try:
            bpy.data.objects.remove(o, do_unlink=True)
        except Exception:
            pass
    imported_objs = [o for o in imported_objs if o not in stray_cubes]

    mesh_objs = [obj for obj in imported_objs if obj.type == 'MESH']
    if not mesh_objs:
        print(f"[Error] No mesh objects found for '{RSO_name}'")
        return

    # relink missing image paths for CAD materials
    _relink_missing_images_for_objects(imported_objs)

    # Bake body rotation + centering into the MESH DATA so the parent (which the chaser
    # camera tracks) sits at the satellite's geometric center. Must be at the mesh-data
    # level: obj.rotation_euler gets wiped each frame by the LVLH attitude code that
    # overwrites parent.rotation_quaternion.
    #
    # Centering uses a SINGLE global bbox over all component meshes (world coords). A
    # per-object bbox + obj.location=(0,0,0) would collapse each component to its own
    # local center, stacking all components on Body at the origin and occluding the
    # segmented-mask components (Antenna_top, Thruster, etc.).
    body_rot = SATELLITE_BODY_ROT.get(_canon_sat_name(RSO_name))
    _entry = _sat_entry(RSO_name)
    if _entry and isinstance(_entry.get("AttitudeModesDeg"), dict):
        import attitude_modes
        _cfg = run_config()
        body_rot, _mode, _beta = attitude_modes.body_rotation_deg(_entry, _cfg, _REPO_ROOT)
        _cfg["rso_array_mode_used"] = _mode
        _cfg["solar_beta_deg"] = None if _beta is None else round(_beta, 3)
        print(f"[import_objects] {RSO_name}: {_mode} attitude (solar beta "
              f"{'unknown' if _beta is None else f'{_beta:.1f} deg'}), body rotation {body_rot}")
    import mathutils as _mu
    from math import radians as _rad
    if body_rot is not None:
        M_rot = _mu.Euler((_rad(body_rot[0]), _rad(body_rot[1]), _rad(body_rot[2])), 'XYZ').to_matrix().to_4x4()
    else:
        M_rot = _mu.Matrix.Identity(4)
    # one global bbox over world-space vertices of every imported mesh
    all_world_pts = []
    for obj in mesh_objs:
        mw = obj.matrix_world
        for v in obj.data.vertices:
            all_world_pts.append(mw @ v.co)
    if all_world_pts:
        gmin = Vector([min(p[i] for p in all_world_pts) for i in range(3)])
        gmax = Vector([max(p[i] for p in all_world_pts) for i in range(3)])
        gctr = (gmin + gmax) * 0.5
        M_world = M_rot @ _mu.Matrix.Translation(-gctr)
        # apply the same world-space transform to every mesh, expressed in that mesh's
        # local frame, so components keep their relative offsets and rotate as one rigid
        # body. Don't touch obj.location; that destroys the GLB's per-component layout.
        transformed_meshes = set()
        for obj in mesh_objs:
            md = obj.data
            if id(md) in transformed_meshes:
                continue  # don't double-transform shared mesh data
            mw = obj.matrix_world
            M_local = mw.inverted() @ M_world @ mw
            md.transform(M_local)
            transformed_meshes.add(id(md))
        bpy.context.view_layer.update()
        if body_rot is not None:
            print(f"[import_objects] Baked centering + rotation {body_rot} deg into mesh data for '{RSO_name}'.")
        else:
            print(f"[import_objects] Baked centering into mesh data for '{RSO_name}'.")

    # create parent empty
    parent = bpy.data.objects.new(f"{RSO_name}", None)
    bpy.context.collection.objects.link(parent)
    for obj in imported_objs:
        obj.parent = parent

    bpy.context.view_layer.update()

    # world bounding box
    bbox_min = Vector([float('inf')] * 3)
    bbox_max = Vector([float('-inf')] * 3)
    for obj in mesh_objs:
        for corner in obj.bound_box:
            world_corner = obj.matrix_world @ Vector(corner)
            bbox_min = Vector(map(min, bbox_min, world_corner))
            bbox_max = Vector(map(max, bbox_max, world_corner))
    size_BU = bbox_max - bbox_min
    size_m = [x * SCENE_UNIT_IN_METERS for x in size_BU]
    max_dim = max(size_m)

    # scale via parent only (uniform or per-axis); per-satellite ScaleMode in
    # Sat_Dimensions.json overrides the global config setting
    target_size = get_satellite_dimensions(RSO_name, extended=True)
    canon = _canon_sat_name(RSO_name)
    skip_scale = SATELLITE_SKIP_SCALE.get(canon, False)
    effective_mode = SATELLITE_SCALE_MODE.get(canon, scale_mode())
    if skip_scale:
        scale_factor = [1.0, 1.0, 1.0]
        parent.scale = scale_factor
        print("  [SkipScaling=true] Per-axis scaling bypassed; using GLB-native size.")
    elif effective_mode == "uniform":
        target_height = max(target_size)  # scale by largest dimension
        scale_factor = target_height / max_dim
        parent.scale = [scale_factor] * 3
    else:
        scale_factor = [
            (target_size[i] / size_m[i]) if size_m[i] > 0 else 1.0
            for i in range(3)
        ]
        parent.scale = scale_factor
    # opt-in "target_scale" (run config, default 1): shrink / grow the satellite uniformly after its database size
    # is applied -- e.g. a resolution trade study renders the same flight with the target k x smaller, which by
    # similar triangles equals flying 1/k x farther away (fewer pixels across the target, identical lighting)
    k_scale = float(run_config().get("target_scale", 1.0) or 1.0)
    if k_scale != 1.0:
        scale_factor = ([s * k_scale for s in scale_factor] if isinstance(scale_factor, (list, tuple))
                        else scale_factor * k_scale)
        parent.scale = scale_factor if isinstance(scale_factor, list) else [scale_factor] * 3
        print(f"  [target_scale] satellite scaled by {k_scale} (resolution study)")
    parent.location = Vector(location)

    if effective_mode == "uniform" and not skip_scale:
        scaled_size = [d * scale_factor for d in size_m]
    elif skip_scale:
        scaled_size = size_m
    else:
        scaled_size = [size_m[i] * scale_factor[i] for i in range(3)]
    print(f"\n[{RSO_name}] Imported and Rescaled:")
    print(f"  Target size (extended): {target_size}")
    print(f"  Original size: X={size_m[0]:.2f} m | Y={size_m[1]:.2f} m | Z={size_m[2]:.2f} m")
    print(f"  Scaled size  : X={scaled_size[0]:.2f} m | Y={scaled_size[1]:.2f} m | Z={scaled_size[2]:.2f} m")
    print(f"  Location     : {parent.location}")
    if skip_scale:
        print("  Scale factor : 1.0 (mode=skip)")
    elif effective_mode == "uniform":
        print(f"  Scale factor : {scale_factor:.6f} (mode=uniform, per-sat override={canon in SATELLITE_SCALE_MODE})")
    else:
        print(f"  Scale factor : X={scale_factor[0]:.6f} Y={scale_factor[1]:.6f} Z={scale_factor[2]:.6f} (mode=per_axis)")
    print("  NOTE: Solar panels and deployable components are included in target dimensions")

    # (body rotation + centering already baked into mesh data above)

    if debug:
        for obj in mesh_objs:
            force_debug_material(obj)
    
    return parent

# =========================
# DISTANCE VALIDATION
# =========================

def create_distance_reference_objects():
    """Place color-coded reference cubes at known distances to validate camera distance measurement."""
    # clear existing reference objects
    for obj in list(bpy.data.objects):
        if obj.name.startswith("DistRef_"):
            bpy.data.objects.remove(obj, do_unlink=True)

    # place references relative to camera, not origin
    camera = bpy.data.objects.get("Chaser Cam")
    if not camera:
        print("WARNING: Camera not found, placing references relative to origin")
        cam_pos = Vector((0, 0, 0))
    else:
        cam_pos = camera.location
        print(f"Placing distance references relative to camera at: {cam_pos}")
    
    # reference cubes at known distances from the camera, in meters
    distances_m = [10, 20, 50, 100, 200]

    print("\n=== DISTANCE REFERENCE OBJECTS ===")
    for i, dist_m in enumerate(distances_m):
        bpy.ops.mesh.primitive_cube_add(size=2.0)  # 2m cube
        cube = bpy.context.object
        cube.name = f"DistRef_{dist_m}m"

        # offset along +X from the camera (camera is typically at (cam_x, 0, 0))
        ref_x = cam_pos.x + meters_to_BU(dist_m)
        cube.location = (ref_x, cam_pos.y, cam_pos.z)

        # distance-based color-coding
        material = bpy.data.materials.new(name=f"RefMat_{dist_m}m")
        material.use_nodes = True
        material.node_tree.nodes.clear()

        emission = material.node_tree.nodes.new("ShaderNodeEmission")
        output = material.node_tree.nodes.new("ShaderNodeOutputMaterial")
        material.node_tree.links.new(emission.outputs[0], output.inputs[0])

        # red=close, blue=far
        red_intensity = max(0, 1 - (dist_m / 200))
        blue_intensity = min(1, dist_m / 200)
        emission.inputs[0].default_value = (red_intensity, 0.5, blue_intensity, 1.0)
        emission.inputs[1].default_value = 2.0  # brightness
        
        cube.data.materials.append(material)
        
        print(f"Created {cube.name} at {dist_m}m from camera ({ref_x:.6f} BU absolute)")
    
    print("Reference objects created. Use these to validate camera distance measurements.")
    print("Red objects = close, Blue objects = far")
    print("=====================================\n")

def test_camera_distance_accuracy():
    """Compare measured vs expected distances to the reference cubes and print the error."""
    camera = bpy.data.objects.get("Chaser Cam")
    if not camera:
        print("ERROR: Camera 'Chaser Cam' not found")
        return

    print("\n=== CAMERA DISTANCE ACCURACY TEST ===")
    print("Camera Position:", camera.location)

    for obj in bpy.data.objects:
        if obj.name.startswith("DistRef_"):
            expected_dist_m = float(obj.name.split("_")[1].replace("m", ""))

            # measure in BU, convert to meters
            distance_vector = np.array(obj.location) - np.array(camera.location)
            measured_dist_BU = np.linalg.norm(distance_vector)
            measured_dist_m = BU_to_meters(measured_dist_BU)
            
            error_m = abs(measured_dist_m - expected_dist_m)
            error_percent = (error_m / expected_dist_m) * 100
            
            print(f"{obj.name:12} Expected: {expected_dist_m:6.1f}m | Measured: {measured_dist_m:6.1f}m | Error: {error_m:5.2f}m ({error_percent:4.1f}%)")
    
    print("=====================================\n")

# ======================
# EARTH AND CELESTIAL OBJECT SETUP
# ======================

EARTH_EQUATORIAL_KM = 6378.137
EARTH_POLAR_KM = 6356.752
CLOUD_ALTITUDE_KM = 10.0
ATMOSPHERE_TOP_KM = 100.0


def _make_ellipsoid(name, equatorial_bu, polar_bu, segments=512, rings=256):
    """Smooth UV-sphere mesh scaled to an ellipsoid (z is the pole), one empty material."""
    from mathutils import Matrix
    remove_existing_object(name)
    if name in bpy.data.meshes:
        bpy.data.meshes.remove(bpy.data.meshes[name])
    bpy.ops.mesh.primitive_uv_sphere_add(segments=segments, ring_count=rings,
                                         radius=equatorial_bu, location=(0.0, 0.0, 0.0))
    obj = bpy.context.active_object
    obj.name = name
    obj.data.name = name
    obj.data.transform(Matrix.Diagonal((1.0, 1.0, polar_bu / equatorial_bu, 1.0)))
    obj.data.polygons.foreach_set("use_smooth", [True] * len(obj.data.polygons))
    obj.data.update()
    mat = bpy.data.materials.new(f"{name}Material")
    mat.use_nodes = True
    obj.data.materials.append(mat)
    return obj


def import_earth_relative_to_rso(orbit_radius_km, start_time, orbit_inclination=0.0):
    """Build the Earth, cloud and atmosphere shells and place them relative to the RSO.

    The Earth is the WGS84 ellipsoid; the cloud shell sits CLOUD_ALTITUDE_KM and the
    atmosphere shell ATMOSPHERE_TOP_KM above it. Object +X is the prime meridian and
    +Z the north pole; textures are mapped from object-space latitude and longitude
    by the shaders, so the meshes carry no UV convention. clouds and Atmo are
    children of Earth with an identity parent inverse, so rotating Earth turns all
    three. start_time is a "YYYY-MM-DD HH:MM:SS" string; orbit_inclination in radians.
    """
    a = km_to_BU(EARTH_EQUATORIAL_KM)
    b = km_to_BU(EARTH_POLAR_KM)
    earth_obj = _make_ellipsoid("Earth", a, b)
    shells = {
        "clouds": _make_ellipsoid("clouds", a + km_to_BU(CLOUD_ALTITUDE_KM), b + km_to_BU(CLOUD_ALTITUDE_KM)),
        "Atmo": _make_ellipsoid("Atmo", a + km_to_BU(ATMOSPHERE_TOP_KM), b + km_to_BU(ATMOSPHERE_TOP_KM),
                                segments=256, rings=128),
    }

    omega = calculate_angular_velocity(orbit_radius_km)
    rso_eci_km = get_rso_eci_km(orbit_radius_km, 0.0, omega, orbit_inclination)

    # Earth is at the ECI origin; with the RSO at the scene origin, Earth sits at -RSO
    earth_scene = to_scene_units_km(-rso_eci_km)
    dist_km = np.linalg.norm(rso_eci_km)
    print(f"[Debug] Earth–RSO distance: {dist_km:.2f} km (should be ≈{orbit_radius_km} km)")

    earth_obj.location = Vector(earth_scene)
    # the Earth's true orientation at the epoch (animate_earth turns it from there; modes
    # that don't animate it, like the turntable, keep this)
    if start_time:
        from utils import earth_rotation_quaternion
        earth_obj.rotation_mode = 'QUATERNION'
        earth_obj.rotation_quaternion = earth_rotation_quaternion(start_time)
    for obj in shells.values():
        obj.parent = earth_obj
        obj.matrix_parent_inverse.identity()
        obj.location = (0.0, 0.0, 0.0)
    print(f"[Earth] WGS84 ellipsoid a={a:.4f} BU b={b:.4f} BU, clouds +{CLOUD_ALTITUDE_KM} km, "
          f"atmosphere top +{ATMOSPHERE_TOP_KM} km")
    print(f"[Earth] Placed at {earth_scene} (relative to RSO at origin)")

def setup_moon_relative_to_rso(orbit_radius_km, start_time, orbit_inclination=0.0, use_brdf=True):
    """Create the Moon from ephemeris, positioned relative to the RSO at the origin.

    use_brdf picks the Hapke BRDF shader vs the Principled fallback.
    """
    remove_existing_object("Moon")

    ts = load.timescale()
    date_ymd = list(map(int, start_time.split(" ")[0].split("-")))
    date_hms = list(map(float, start_time.split(" ")[1].split(":")))
    t = ts.utc(*date_ymd, *date_hms)
    
    earth, sun, moon = load_ephemeris()

    omega = calculate_angular_velocity(orbit_radius_km)
    rso_eci_km = get_rso_eci_km(orbit_radius_km, 0.0, omega, orbit_inclination)

    # Moon position from ephemeris, relative to the RSO
    moon_eci_km = (moon.at(t) - earth.at(t)).position.km
    moon_scene = to_scene_units_km(moon_eci_km - rso_eci_km)

    MOON_RADIUS_KM = 1737.4
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=512, ring_count=256,   # finer than 128x64: the shader's terminator test is per face
        radius=km_to_BU(MOON_RADIUS_KM),
        location=moon_scene
    )

    moon_obj = bpy.context.active_object
    moon_obj.name = "Moon"
    moon_obj.data.polygons.foreach_set("use_smooth", [True] * len(moon_obj.data.polygons))
    moon_obj.data.update()

    # tidally locked: the prime meridian (object +X) faces the Earth, +Z toward ECI north
    # IAU rotation model at the epoch: the near side faces Earth (animate_moon follows it)
    from moon_orientation import body_to_scene_quaternion
    moon_obj.rotation_mode = 'QUATERNION'
    moon_obj.rotation_quaternion = body_to_scene_quaternion(t)

    # material must exist before the shader setup runs
    if not moon_obj.data.materials:
        moon_material = bpy.data.materials.new(name="MoonMaterial")
        moon_material.use_nodes = True
        moon_obj.data.materials.append(moon_material)
    
    # sun direction for initial shader setup
    sun_eci_km = (sun.at(t) - earth.at(t)).position.km
    moon_to_sun = (sun_eci_km - moon_eci_km) / np.linalg.norm(sun_eci_km - moon_eci_km)
    
    print(f"[Moon] Moon created at distance {np.linalg.norm(moon_eci_km):.0f} km from Earth")
    print(f"[Moon] Moon scene position: {moon_scene} (relative to RSO at origin)")
    print(f"[Moon] Moon radius: {km_to_BU(MOON_RADIUS_KM):.2f} BU ({MOON_RADIUS_KM} km)")
    
    if use_brdf:
        setup_moon_shader()
    else:
        setup_moon_principled_shader()

    # push initial sun direction into the shader
    if moon_obj.data.materials:
        mat = moon_obj.data.materials[0]
        if mat.use_nodes:
            nodes = mat.node_tree.nodes
            vector_node = nodes.get("SunDirectionVector")
            if vector_node:
                vector_node.inputs[0].default_value = moon_to_sun[0]
                vector_node.inputs[1].default_value = moon_to_sun[1]
                vector_node.inputs[2].default_value = moon_to_sun[2]
    
    return moon_obj

# ======================
# SUN LIGHT SETUP
# ======================

def setup_sun_light():
    """Create the directional Sun lamp and return it."""
    remove_existing_object("SunLight")

    bpy.ops.object.light_add(type='SUN', location=(0, 0, 0))
    sun_light = bpy.context.active_object
    sun_light.name = "SunLight"

    sun_light.data.energy = BASE_SOLAR_ENERGY
    sun_light.data.color = (1.0, 1.0, 0.95)  # slightly warm white
    sun_light.data.angle = math.radians(0.53)  # Sun's angular diameter from Earth

    # park the lamp far out in +X
    sun_distance = km_to_BU(MEAN_SUN_DISTANCE_KM)
    sun_light.location = (sun_distance, 0, 0)

    sun_light.rotation_mode = 'XYZ'
    sun_light.rotation_euler = (0, math.radians(90), 0)  # point toward -X
    
    print(f"[Import] Sun light created at distance {sun_distance:.1f} BU")
    print(f"[Import] Sun light energy: {sun_light.data.energy:.3f}")
    
    return sun_light

# ======================
# STAR OBJECT CREATION
# ======================

def create_star_dome_mesh(name, positions):
    """Create a vertices-only mesh object with one vertex per star position."""
    mesh = bpy.data.meshes.new(name)

    vertices = list(positions)
    edges = []
    faces = []

    mesh.from_pydata(vertices, edges, faces)
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    
    print(f"[Stars] Created star mesh '{name}' with {len(vertices)} vertices")
    return obj

def create_star_dome_geometry_nodes(name="StarDomeGN"):
    """Build a Geometry Nodes group that instances a tiny emissive sphere on each star vertex."""
    import bpy

    # (re)create node group
    gn = bpy.data.node_groups.get(name)
    if gn is None:
        gn = bpy.data.node_groups.new(name, 'GeometryNodeTree')
    else:
        # clear nodes/links to enforce a known layout
        for n in list(gn.nodes):
            gn.nodes.remove(n)
        for l in list(gn.links):
            gn.links.remove(l)

    nodes, links = gn.nodes, gn.links

    # -------- interface helpers --------
    def _iter_iface_items(iface):
        """Yield NodeTreeInterface items."""
        if iface is None:
            return []
        it = getattr(iface, "items_tree", None)
        if it is not None:
            return list(it)
        # some builds expose .items as a collection, others as a callable
        it = getattr(iface, "items", None)
        try:
            return list(it()) if callable(it) else list(it)
        except Exception:
            return []

    def _has_iface_socket(tree, name, in_out):
        iface = getattr(tree, "interface", None)
        for it in _iter_iface_items(iface):
            # sockets are NodeTreeInterfaceSocket; panels also show up, so guard by name
            if getattr(it, "bl_rna", None) and "Socket" in it.bl_rna.name:
                if getattr(it, "name", None) == name and getattr(it, "in_out", None) == in_out:
                    return True
        return False

    def _ensure_iface_socket(tree, name, in_out, socket_type):
        iface = getattr(tree, "interface", None)
        if iface is None:
            return
        if not _has_iface_socket(tree, name, in_out):
            try:
                iface.new_socket(name=name, in_out=in_out, socket_type=socket_type)
            except TypeError:
                pass

    # group interface: Geometry (in/out) + StarMaterial (in)
    _ensure_iface_socket(gn, "Geometry",     "INPUT",  "NodeSocketGeometry")
    _ensure_iface_socket(gn, "StarMaterial", "INPUT",  "NodeSocketMaterial")
    _ensure_iface_socket(gn, "Geometry",     "OUTPUT", "NodeSocketGeometry")

    # -------- nodes --------
    group_in  = nodes.new("NodeGroupInput");  group_in.location  = (-800,   0)
    group_out = nodes.new("NodeGroupOutput"); group_out.location = ( 700,   0)

    mesh_to_points = nodes.new("GeometryNodeMeshToPoints"); mesh_to_points.location = (-500, 0)
    # emit points from VERTICES (the star mesh has no faces/edges)
    try:
        mesh_to_points.mode = 'VERTICES'
    except Exception:
        pass
    try:
        mesh_to_points.inputs["Radius"].default_value = 0.0
    except Exception:
        pass
    try:
        mesh_to_points.inputs["Selection"].default_value = True
    except Exception:
        pass

    # tiny ico-sphere as the star instance so it reads from any angle (a flat
    # billboard goes edge-on in render)
    mesh_ico = nodes.new("GeometryNodeMeshIcoSphere"); mesh_ico.location = (-320, -220)
    # radius in BU; at dome scale 0.02 BU (~200 m) gives crisp pinpricks, bump to
    # 0.05-0.10 for chunkier stars
    mesh_ico.inputs['Radius'].default_value = 0.02
    mesh_ico.inputs['Subdivisions'].default_value = 1

    instance_on_points = nodes.new("GeometryNodeInstanceOnPoints"); instance_on_points.location = (-100, 0)
    try: instance_on_points.inputs["Pick Instance"].default_value = False
    except Exception: pass

    realize = nodes.new("GeometryNodeRealizeInstances"); realize.location = (180, 0)
    set_mat = nodes.new("GeometryNodeSetMaterial");       set_mat.location = (420, 0)

    # -------- socket accessors (names differ slightly across builds) --------
    def _out(node, name, fallback_idx=0):
        sock = node.outputs.get(name)
        return sock if sock is not None else (node.outputs[fallback_idx] if node.outputs else None)

    def _inp(node, name, fallback_idx=0):
        sock = node.inputs.get(name)
        return sock if sock is not None else (node.inputs[fallback_idx] if node.inputs else None)

    # -------- links --------
    links.new(_out(group_in, "Geometry"),                    _inp(mesh_to_points, "Mesh"))
    links.new(_out(mesh_to_points, "Points") or _out(mesh_to_points, "", 0),
              _inp(instance_on_points, "Points"))
    links.new(_out(mesh_ico, "Mesh"),                     _inp(instance_on_points, "Instance"))
    links.new(_out(instance_on_points, "Instances") or _out(instance_on_points, "", 0),
              _inp(realize, "Geometry"))
    links.new(_out(realize, "Geometry"),                     _inp(set_mat, "Geometry"))
    links.new(_out(group_in, "StarMaterial"),                _inp(set_mat, "Material"))
    links.new(_out(set_mat, "Geometry"),                     _inp(group_out, "Geometry"))

    return gn

def setup_star_dome_in_scene(
    mag_limit=6.0,
    radius_km=1_000_000,
    force_particles=True,
    proto_radius=0.02,
    emission_strength=115.0,
    modulate_by_distance=False,
    distance_exponent=2.0,
    bins=6,
    include_magnitude=False,
    max_emission_multiplier=10.0,
    brightness_mode="magnitude",
    catalog_out_path=None,
    mag_ref=0.0,
    emission_at_ref=12.0,
    mag_quant=0.1,
    psf_target_px=1.5,
    camera=None,
    gaia_csv=None,
):
    """Create a star dome from the Hipparcos catalog via vertex instancing.

    brightness_mode "magnitude" (default) delegates to build_star_dome_photometric
    (continuous flux ladder + optional truth catalog), so enabling stars at all gives
    good photometric stars. "uniform" renders one flat emission for every star.

    modulate_by_distance buckets stars into `bins` brightness bins by catalog distance
    (parallax), each rendered with its own averaged emission, since one prototype mesh
    can't vary per-instance brightness.

    Key params:
        mag_limit: apparent-magnitude cutoff (lower = brighter).
        radius_km: visual dome radius; all stars projected onto it.
        proto_radius: per-star prototype sphere radius in BU (pinprick size).
        emission_strength: base emission for a median star.
        distance_exponent: applied to (distance / median); 2.0 = inverse-square.
        include_magnitude: also fold apparent magnitude into the intrinsic estimate.
        max_emission_multiplier: clamp relative to emission_strength.

    Returns a dome Object (uniform), a list of dome Objects (one per bin), or None.
    """
    import math

    import bpy as _bpy

    if str(brightness_mode).lower().strip() == "magnitude":
        return build_star_dome_photometric(
            mag_limit=mag_limit,
            radius_km=radius_km,
            psf_target_px=psf_target_px,
            camera=camera,
            mag_ref=mag_ref,
            emission_at_ref=emission_at_ref,
            mag_quant=mag_quant,
            catalog_out_path=catalog_out_path,
            gaia_csv=gaia_csv,
        )

    # clean out any prior star dome objects and proto variants
    for obj in list(_bpy.data.objects):
        if obj.name.startswith("StarDome") or obj.name.startswith("StarProto_bin"):
            try:
                _bpy.data.objects.remove(obj, do_unlink=True)
            except Exception:
                pass
    remove_existing_object("StarDome")

    from utils import load_hipparcos_stars, star_to_xyz
    star_data = load_hipparcos_stars(mag_limit)
    if star_data is None or len(star_data) == 0:
        print("[Stars] No star data available; aborting star dome creation.")
        return None
    # single-object uniform path
    if not modulate_by_distance:
        # RA/Dec -> scene positions
        positions = []
        for _, row in star_data.iterrows():
            try:
                ra_h = row['ra_hours']
                dec_d = row['dec_degrees']
            except KeyError:
                # column names sometimes differ (ra_degrees / dec_degrees)
                ra_deg = row.get('ra_degrees') or row.get('RA_degrees')
                if ra_deg is None:
                    continue
                ra_h = ra_deg / 15.0
                dec_d = row.get('dec_degrees') or row.get('DE_degrees') or row.get('dec')
            x, y, z = star_to_xyz(ra_h, dec_d, km_to_BU(radius_km))
            positions.append((x, y, z))

        star_dome = create_star_dome_mesh("StarDome", positions)

        # emissive material
        mat = _bpy.data.materials.get("StarEmissive")
        if not mat:
            mat = _bpy.data.materials.new("StarEmissive")
            mat.use_nodes = True
            n = mat.node_tree.nodes; l = mat.node_tree.links
            n.clear()
            en = n.new("ShaderNodeEmission"); en.name = "Emission"
            en.inputs[0].default_value = (1, 1, 0.95, 1)
            try: en.inputs[1].default_value = emission_strength
            except Exception: pass
            out = n.new("ShaderNodeOutputMaterial"); l.new(en.outputs[0], out.inputs[0])
        else:
            if mat.use_nodes:
                en = mat.node_tree.nodes.get("Emission") or next((nd for nd in mat.node_tree.nodes if nd.type=="EMISSION"), None)
                if en:
                    try: en.inputs[1].default_value = emission_strength
                    except Exception: pass
        # assign material to the dome mesh
        try:
            if star_dome.data.materials:
                star_dome.data.materials[0] = mat
            else:
                star_dome.data.materials.append(mat)
        except Exception:
            pass

        # prototype sphere
        proto = _bpy.data.objects.get("StarProto")
        if proto is None:
            _bpy.ops.mesh.primitive_uv_sphere_add(radius=proto_radius, location=(0,0,0))
            proto = _bpy.context.active_object
            proto.name = "StarProto"
        try:
            if proto.data.materials:
                proto.data.materials[0] = mat
            else:
                proto.data.materials.append(mat)
        except Exception:
            pass
        try:
            proto.hide_render = True; proto.hide_viewport = True
        except Exception:
            pass

        # vertex instancing: parent proto to dome, instance_type='VERTS' puts one
        # copy at every dome vertex
        try:
            proto.parent = star_dome
            proto.matrix_parent_inverse = star_dome.matrix_world.inverted()
            star_dome.instance_type = 'VERTS'
            try:
                star_dome.show_instancer_for_render = False
            except Exception:
                pass
            try:
                star_dome.show_instancer_for_viewport = False
            except Exception:
                pass
            try:
                proto.hide_render = False
                proto.hide_viewport = False
            except Exception:
                pass
            print(f"[Stars] Vertex-instanced star dome created with {len(positions)} instances")
        except Exception as e:
            print(f"[Stars][Error] Failed to set up vertex instancing: {e}")

        # visibility flags
        star_dome.hide_select = True
        star_dome.show_in_front = True
        star_dome.hide_render = False
        try:
            for col in star_dome.users_collection:
                col.hide_render = False
        except Exception:
            pass

        print(f"[Stars] Star dome radius: {radius_km:.0f} km ({km_to_BU(radius_km):.1f} BU)")
        return star_dome

    # distance-modulated multi-bin path
    # locate parallax and magnitude columns
    parallax_col = None
    for candidate in ['parallax_mas', 'parallax', 'Plx_mas']:
        if candidate in star_data.columns:
            parallax_col = candidate
            break
    if parallax_col is None:
        print("[Stars][Warn] Parallax column not found – cannot modulate by distance; falling back.")
        return setup_star_dome_in_scene(mag_limit, radius_km, force_particles, proto_radius, emission_strength, False)

    parallaxes = star_data[parallax_col].to_list()
    magnitudes = star_data['magnitude'].to_list() if 'magnitude' in star_data.columns else [mag_limit]*len(parallaxes)

    # distance in parsec: d_pc = 1000 / parallax_mas
    distances_pc = []
    for p in parallaxes:
        try:
            if p and p > 0:
                distances_pc.append(1000.0 / p)
            else:
                distances_pc.append(float('nan'))
        except Exception:
            distances_pc.append(float('nan'))
    # replace NaNs with the median of valid distances
    valid = [d for d in distances_pc if math.isfinite(d)]
    if not valid:
        print("[Stars][Warn] No valid parallax values; fallback to uniform brightness.")
        return setup_star_dome_in_scene(mag_limit, radius_km, force_particles, proto_radius, emission_strength, False)
    med_d = sorted(valid)[len(valid)//2]
    distances_pc = [d if math.isfinite(d) else med_d for d in distances_pc]

    # per-star intrinsic emission scale = (d/med_d)^distance_exponent
    emission_values = []
    for d, m in zip(distances_pc, magnitudes):
        scale = (d / med_d) ** distance_exponent
        if include_magnitude:
            # apparent-magnitude folding is applied in a second pass below
            pass
        emission_values.append(scale)
    if include_magnitude:
        # fold in apparent magnitude (relative flux ~ 10^(-0.4*m)), normalized to
        # the median so a typical star stays near the base emission
        import statistics
        med_mag = statistics.median(magnitudes)
        mag_norms = [10 ** (-0.4 * (m - med_mag)) for m in magnitudes]
        emission_values = [e * mn for e, mn in zip(emission_values, mag_norms)]

    # normalize so the median == 1.0
    sorted_vals = sorted(emission_values)
    med_ev = sorted_vals[len(sorted_vals)//2]
    if med_ev <= 0:
        med_ev = 1.0
    emission_values = [e / med_ev for e in emission_values]

    # clamp
    max_allowed = emission_strength * max_emission_multiplier / emission_strength if emission_strength != 0 else max_emission_multiplier
    emission_values = [min(e, max_allowed) for e in emission_values]

    n = len(emission_values)
    bins = max(1, int(bins))
    if bins > n:
        bins = n

    # sort by emission and split into roughly equal-size bins
    sorted_idx = list(range(n))
    sorted_idx.sort(key=lambda i: emission_values[i])
    bin_size = math.ceil(n / bins)
    bin_indices = [sorted_idx[i*bin_size:(i+1)*bin_size] for i in range(bins)]
    bin_indices = [b for b in bin_indices if b]
    actual_bins = len(bin_indices)

    results = []
    for bi, idxs in enumerate(bin_indices):
        # averaged emission multiplier for this bin
        avg_mult = sum(emission_values[i] for i in idxs) / len(idxs)
        bin_emission = emission_strength * avg_mult
        positions = []
        # index rows by position with iloc
        for i in idxs:
            row = star_data.iloc[i]
            try:
                ra_h = row['ra_hours']
                dec_d = row['dec_degrees']
            except KeyError:
                ra_deg = row.get('ra_degrees') or row.get('RA_degrees')
                if ra_deg is None:
                    continue
                ra_h = ra_deg / 15.0
                dec_d = row.get('dec_degrees') or row.get('DE_degrees') or row.get('dec')
            x, y, z = star_to_xyz(ra_h, dec_d, km_to_BU(radius_km))
            positions.append((x, y, z))
        dome_name = f"StarDome_bin{bi+1}"
        star_dome = create_star_dome_mesh(dome_name, positions)

        # material / prototype per bin
        proto_name = f"StarProto_bin{bi+1}"
        mat_name = f"StarEmissive_bin{bi+1}"
        mat = _bpy.data.materials.get(mat_name)
        if not mat:
            mat = _bpy.data.materials.new(mat_name)
            mat.use_nodes = True
            n_nodes = mat.node_tree.nodes; lnk = mat.node_tree.links
            n_nodes.clear()
            em_node = n_nodes.new("ShaderNodeEmission"); em_node.name = "Emission"
            em_node.inputs[0].default_value = (1, 1, 0.95, 1)
            try: em_node.inputs[1].default_value = bin_emission
            except Exception: pass
            out_node = n_nodes.new("ShaderNodeOutputMaterial"); lnk.new(em_node.outputs[0], out_node.inputs[0])
        else:
            if mat.use_nodes:
                em_node = mat.node_tree.nodes.get("Emission") or next((nd for nd in mat.node_tree.nodes if nd.type=="EMISSION"), None)
                if em_node:
                    try: em_node.inputs[1].default_value = bin_emission
                    except Exception: pass
        proto = _bpy.data.objects.get(proto_name)
        if proto is None:
            _bpy.ops.mesh.primitive_uv_sphere_add(radius=proto_radius, location=(0,0,0))
            proto = _bpy.context.active_object
            proto.name = proto_name
        try:
            if proto.data.materials:
                proto.data.materials[0] = mat
            else:
                proto.data.materials.append(mat)
        except Exception:
            pass
        try:
            proto.hide_render = True; proto.hide_viewport = True
        except Exception:
            pass

        # vertex instancing per bin (parent + instance_type='VERTS')
        try:
            proto.parent = star_dome
            proto.matrix_parent_inverse = star_dome.matrix_world.inverted()
            star_dome.instance_type = 'VERTS'
            try:
                star_dome.show_instancer_for_render = False
            except Exception:
                pass
            try:
                star_dome.show_instancer_for_viewport = False
            except Exception:
                pass
            try:
                proto.hide_render = False
                proto.hide_viewport = False
            except Exception:
                pass
        except Exception as e:
            print(f"[Stars][Error] Vertex instancing bin {bi+1} failed: {e}")

        # visibility flags
        star_dome.hide_select = True
        star_dome.show_in_front = True
        star_dome.hide_render = False
        results.append(star_dome)
        print(f"[Stars] Bin {bi+1}/{actual_bins}: {len(positions)} stars, emission ~ {bin_emission:.2f}")

    print(f"[Stars] Distance-modulated star domes created (bins={actual_bins}). Radius: {radius_km:.0f} km ({km_to_BU(radius_km):.1f} BU)")
    return results


def _make_star_bin_object(name_suffix, positions, emission_strength, proto_radius, color):
    """Create one emissive vertex-instanced star-dome object for a group of stars.

    Lets each magnitude bucket render at its own emission strength while sharing the
    VERTS-instancing path.
    """
    import bpy as _bpy

    dome_name = f"StarDome_{name_suffix}"
    mat_name = f"StarEmissive_{name_suffix}"
    proto_name = f"StarProto_{name_suffix}"

    star_dome = create_star_dome_mesh(dome_name, positions)

    mat = _bpy.data.materials.get(mat_name)
    if not mat:
        mat = _bpy.data.materials.new(mat_name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()
    em = nodes.new("ShaderNodeEmission"); em.name = "Emission"
    em.inputs[0].default_value = color
    try:
        em.inputs[1].default_value = float(emission_strength)
    except Exception:
        pass
    out = nodes.new("ShaderNodeOutputMaterial")
    links.new(em.outputs[0], out.inputs[0])

    proto = _bpy.data.objects.get(proto_name)
    if proto is None:
        _bpy.ops.mesh.primitive_uv_sphere_add(radius=proto_radius, location=(0, 0, 0))
        proto = _bpy.context.active_object
        proto.name = proto_name
    if proto.data.materials:
        proto.data.materials[0] = mat
    else:
        proto.data.materials.append(mat)

    try:
        proto.parent = star_dome
        proto.matrix_parent_inverse = star_dome.matrix_world.inverted()
        star_dome.instance_type = 'VERTS'
        star_dome.show_instancer_for_render = False
        star_dome.show_instancer_for_viewport = False
        proto.hide_render = False
        proto.hide_viewport = False
    except Exception as e:
        print(f"[Stars][Error] Vertex instancing for {dome_name} failed: {e}")

    star_dome.hide_select = True
    star_dome.show_in_front = True
    star_dome.hide_render = False
    return star_dome


def build_star_dome_photometric(
    mag_limit=7.0,
    radius_km=1_000_000,
    proto_radius_bu=None,
    psf_target_px=1.5,
    camera=None,
    mag_ref=0.0,
    emission_at_ref=12.0,
    mag_quant=0.1,
    max_emission=None,
    star_color=(1.0, 1.0, 0.96, 1.0),
    catalog_out_path=None,
    gaia_csv=None,
):
    """Build a photometrically-graded star dome and optionally write a truth catalog sidecar.

    Per-star emission follows Pogson's relation
    I = emission_at_ref * 10**(-0.4*(mag - mag_ref)) (2.512x flux per magnitude,
    anchored at mag_ref ~ Vega). Stars are quantized into mag_quant-wide buckets, each
    a separate emitter object, so brightness is effectively continuous over the
    VERTS-instancing path.

    If camera is given, proto_radius_bu is derived so each star subtends psf_target_px
    pixels (multi-pixel spot for sub-pixel centroiding) instead of a sub-pixel pinprick.

    catalog_out_path (JSON) records per-star HIP id, RA/Dec, magnitude, world-frame unit
    direction, and emission -- the ground-truth catalog the star validator consumes. Star
    directions are equatorial J2000 (ECI-like): +X=vernal equinox, +Z=celestial north,
    placed with identity rotation (world == J2000).

    Returns the list of dome objects (one per magnitude bucket).
    """
    import math
    import json
    import bpy as _bpy
    from utils import load_hipparcos_stars

    # clean out any prior star-dome objects/materials/protos
    for obj in list(_bpy.data.objects):
        if obj.name.startswith("StarDome") or obj.name.startswith("StarProto"):
            try:
                _bpy.data.objects.remove(obj, do_unlink=True)
            except Exception:
                pass

    if gaia_csv:
        from utils import load_gaia_stars
        df = load_gaia_stars(gaia_csv, mag_limit)
    else:
        df = load_hipparcos_stars(mag_limit)
    if df is None or len(df) == 0:
        print("[Stars] No star data available; aborting photometric star dome.")
        return None

    radius_bu = km_to_BU(radius_km)

    # derive prototype radius from the desired pixel footprint when a camera is given
    if proto_radius_bu is None:
        if camera is not None:
            try:
                cam_data = camera.data
                scene = _bpy.context.scene
                width_px = scene.render.resolution_x
                fx = cam_data.lens * width_px / cam_data.sensor_width  # focal length in px
                ang_per_px = 1.0 / fx  # rad/pixel (small-angle)
                proto_radius_bu = float(psf_target_px) * ang_per_px * radius_bu
                print(f"[Stars] proto_radius derived from camera: fx={fx:.1f}px, "
                      f"{psf_target_px}px -> {proto_radius_bu:.2f} BU")
            except Exception as e:
                print(f"[Stars][Warn] Could not derive proto radius from camera: {e}; using 0.02 BU")
                proto_radius_bu = 0.02
        else:
            proto_radius_bu = 0.02

    # the dome sits at radius_bu, which is far beyond a typical RSO-inspection clip_end
    # (~1e4 BU); without this every star is culled by the camera's far clip plane.
    if camera is not None:
        try:
            need = radius_bu * 2.0
            if camera.data.clip_end < need:
                print(f"[Stars] extending camera clip_end {camera.data.clip_end:.0f} -> "
                      f"{need:.0f} BU to include the star dome")
                camera.data.clip_end = need
        except Exception as e:
            print(f"[Stars][Warn] could not extend camera clip_end for the dome: {e}")

    # gather per-star records (HIP id is the DataFrame index in Skyfield's catalog)
    records = []
    for hip_id, row in df.iterrows():
        try:
            ra_h = float(row['ra_hours'])
            dec_d = float(row['dec_degrees'])
        except (KeyError, TypeError):
            ra_deg = row.get('ra_degrees') if hasattr(row, 'get') else None
            if ra_deg is None:
                continue
            ra_h = float(ra_deg) / 15.0
            dec_d = float(row.get('dec_degrees'))
        try:
            mag = float(row['magnitude'])
        except (KeyError, TypeError, ValueError):
            continue
        if not math.isfinite(mag):
            continue
        ra_rad = math.radians(ra_h * 15.0)
        dec_rad = math.radians(dec_d)
        ux = math.cos(dec_rad) * math.cos(ra_rad)
        uy = math.cos(dec_rad) * math.sin(ra_rad)
        uz = math.sin(dec_rad)
        emission = emission_at_ref * (10.0 ** (-0.4 * (mag - mag_ref)))
        if max_emission is not None:
            emission = min(emission, float(max_emission))
        records.append({
            "hip": int(hip_id),
            "ra_hours": ra_h,
            "dec_degrees": dec_d,
            "magnitude": mag,
            "u_world": [ux, uy, uz],
            "emission": emission,
        })

    if not records:
        print("[Stars] No usable star records; aborting photometric star dome.")
        return None

    # bucket by quantized magnitude so each bucket shares one emission strength
    buckets = {}
    for rec in records:
        key = round(rec["magnitude"] / mag_quant)
        buckets.setdefault(key, []).append(rec)

    domes = []
    for key in sorted(buckets.keys()):
        recs = buckets[key]
        mag_center = key * mag_quant
        emission = emission_at_ref * (10.0 ** (-0.4 * (mag_center - mag_ref)))
        if max_emission is not None:
            emission = min(emission, float(max_emission))
        positions = [tuple(r * radius_bu for r in rec["u_world"]) for rec in recs]
        suffix = f"m{mag_center:+.2f}".replace('.', 'p').replace('+', 'p').replace('-', 'n')
        dome = _make_star_bin_object(suffix, positions, emission, proto_radius_bu, star_color)
        domes.append(dome)

    print(f"[Stars] Photometric star dome: {len(records)} stars in {len(buckets)} mag buckets "
          f"(mag<={mag_limit}), radius {radius_km:.0f} km ({radius_bu:.1f} BU), "
          f"proto {proto_radius_bu:.3f} BU")

    if catalog_out_path:
        try:
            os.makedirs(os.path.dirname(os.path.abspath(catalog_out_path)), exist_ok=True)
            catalog = {
                "frame": "equatorial J2000 (ECI-like): +X=vernal equinox, +Z=celestial north; "
                         "placed as Blender world with identity rotation (world == J2000)",
                "radius_km": radius_km,
                "radius_bu": radius_bu,
                "mag_limit": mag_limit,
                "mag_ref": mag_ref,
                "emission_at_ref": emission_at_ref,
                "proto_radius_bu": proto_radius_bu,
                "n_stars": len(records),
                "stars": records,
            }
            with open(catalog_out_path, 'w', encoding='utf-8') as f:
                json.dump(catalog, f, indent=1)
            print(f"[Stars] Wrote truth catalog ({len(records)} stars) -> {catalog_out_path}")
        except Exception as e:
            print(f"[Stars][Warn] Failed to write star catalog sidecar: {e}")

    return domes


