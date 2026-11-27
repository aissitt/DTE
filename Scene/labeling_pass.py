"""Shared component-mask labeling pass.

Builds flat label materials from a labels JSON, swaps an RSO's component meshes to
those colors by object name, and renders an exact-color segmentation mask (samples=1,
BOX filter, no denoise, Standard view) - the same machinery the inspection pipeline
uses in animation_core, factored out so ephemeris_mode (SDA) composes with the DTE
labeling stack too. Also wraps the masks_to_coco / coco_to_yolo_grouped export.
"""
import json
import subprocess
import sys
from pathlib import Path

import bpy


def resolve_labels_json(label_cfg, rso_name, project_root):
    """labels_json from config, or auto labels_<RSO>.json. Returns absolute Path or None."""
    lj = (label_cfg or {}).get("labels_json")
    if not lj or str(lj).strip().lower() == "auto":
        lj = f"labeling_tools/class_keys/labels_{rso_name}.json"
    p = Path(lj)
    if not p.is_absolute() and project_root:
        p = Path(project_root) / lj
    return p if p.exists() else None


def load_label_map(labels_json_path):
    """Returns [(component_name, hexcolor), ...] from a labels JSON (hex -> {name})."""
    try:
        raw = json.loads(Path(labels_json_path).read_text())
    except Exception as e:
        print(f"[LABEL] could not read {labels_json_path}: {e}")
        return []
    return [(v.get("name", k), k) for k, v in raw.items()
            if isinstance(v, dict) and not k.startswith("_")]


def _hex_to_rgba(hx):
    hx = hx.lstrip("#")
    return (int(hx[0:2], 16) / 255.0, int(hx[2:4], 16) / 255.0, int(hx[4:6], 16) / 255.0, 1.0)


def build_label_materials(label_items):
    """name -> flat emission material at the label color."""
    mats = {}
    for name, hx in label_items:
        m = bpy.data.materials.new(f"__MASK_{name}")
        m.use_nodes = True
        nt = m.node_tree
        for n in list(nt.nodes):
            nt.nodes.remove(n)
        emit = nt.nodes.new("ShaderNodeEmission")
        emit.inputs["Color"].default_value = _hex_to_rgba(hx)
        emit.inputs["Strength"].default_value = 1.0
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
        mats[name] = m
    return mats


def load_label_meta(labels_json_path):
    """{HEX: {kind, class, on_body}} from a labels JSON, for multi_target_label_map."""
    raw = json.loads(Path(labels_json_path).read_text())
    return {k.lstrip("#").upper(): {f: v[f] for f in ("kind", "class", "on_body", "fused_group") if f in v}
            for k, v in raw.items() if isinstance(v, dict) and not k.startswith("_")}


def multi_target_label_map(base_items, target_ids, base_meta=None):
    """Per-target colour palettes so several copies of one model stay separable.

    Target 0 keeps the original colours and names. Each later target gets the same
    components at a dimmed intensity (255 >> k) and its name suffixed with the target
    id, e.g. Body -> Body_36605. Halving the intensity keeps every colour far outside
    masks_to_coco's nearest-colour tolerance (10 L1) while never reaching 000000, which
    is the background.

    base_meta (from load_label_meta) is copied to every target's entries: the suffixed
    names cannot be looked up in component_classes.json afterwards.

    Returns (per_target_items, combined_hex_map) - the second being a labels JSON body
    ready to hand to masks_to_coco.
    """
    per_target, combined = [], {}
    for k, tid in enumerate(target_ids):
        shift = 255 >> k                       # 255, 127, 63, 31 ...
        items = []
        for name, hx in base_items:
            hx = hx.lstrip("#")
            if k == 0:
                new_hx, new_name = hx.upper(), name
            else:
                rgb = [int(hx[i:i+2], 16) for i in (0, 2, 4)]
                rgb = [max(1, round(c * shift / 255.0)) if c else 0 for c in rgb]
                new_hx = "".join(f"{c:02X}" for c in rgb)
                new_name = f"{name}_{tid}" if tid else f"{name}_t{k}"
            # keyed by the ORIGINAL component name: the duplicated meshes are still
            # called Solar_left.001 etc, so the mask pass matches on that. only the
            # colour and the exported class name carry the target id.
            items.append((name, new_hx))
            combined[new_hx] = {"name": new_name, "supercategory": "component", "target": k,
                                **(base_meta or {}).get(hx.upper(), {})}
        per_target.append(items)
    return per_target, combined


def _basename(n):
    # strip Blender's ".001" duplicate suffix so names match the labels JSON
    if "." in n:
        head, tail = n.rsplit(".", 1)
        if tail.isdigit():
            return head
    return n


def render_mask_frame(scene, cam, rso_meshes, label_mats, out_path):
    """Render one exact-color component mask from `cam`: hide everything but the RSO,
    swap each component mesh to its label color by name, render, then restore.

    Multi-target: pass `rso_meshes` as a list of (meshes, label_mats) pairs and
    `label_mats` as None. Each target gets its own palette, so two copies of the same
    model stay separable in the mask - which is the whole point for spacecraft ID."""
    if label_mats is None:
        groups = list(rso_meshes)
    else:
        groups = [(rso_meshes, label_mats)]
    rso_meshes = [m for g, _ in groups for m in g]
    label_mats = {}
    for _g, mats in groups:
        label_mats.update(mats)
    mesh_palette = {}
    for g, mats in groups:
        for o in g:
            mesh_palette[o.name] = mats
    snap = dict(trans=scene.render.film_transparent, fmt=scene.render.image_settings.file_format,
                mode=scene.render.image_settings.color_mode, depth=scene.render.image_settings.color_depth,
                path=scene.render.filepath, samples=scene.cycles.samples,
                ft=scene.cycles.pixel_filter_type, fw=scene.cycles.filter_width,
                den=scene.cycles.use_denoising, vt=scene.view_settings.view_transform,
                look=scene.view_settings.look, cam=scene.camera)
    hide_stash = {o.name: (o.hide_render, o.hide_viewport) for o in bpy.data.objects}
    rso_set = {o.name for o in rso_meshes}
    mat_stash = {}
    for o in bpy.data.objects:
        if o.name not in rso_set:
            try:
                o.hide_render = True
            except Exception:
                pass
    for o in rso_meshes:
        mats = mesh_palette.get(o.name, label_mats)
        key = o.name if o.name in mats else _basename(o.name)
        if key in mats and o.data and o.data.materials:
            mat_stash[o.name] = [m for m in o.data.materials]
            lm = mats[key]
            for i in range(len(o.data.materials)):
                o.data.materials[i] = lm
            o.hide_render = False
        else:
            o.hide_render = True
    try:
        scene.camera = cam
        scene.render.film_transparent = True
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGB"
        scene.render.image_settings.color_depth = "8"
        scene.cycles.samples = 1
        scene.cycles.pixel_filter_type = "BOX"
        scene.cycles.filter_width = 0.01
        scene.cycles.use_denoising = False
        # Raw, not Standard: Standard applies the sRGB curve, so a mid-intensity label
        # colour like 7F renders as BB and exact-colour matching fails. Only 00 and FF
        # are fixed points of that curve, which is why a pure palette used to work.
        # Raw writes the linear value straight out, so every label colour is exact.
        try:
            scene.view_settings.view_transform = "Raw"
        except Exception:
            scene.view_settings.view_transform = "Standard"
        scene.view_settings.look = "None"
        scene.render.filepath = out_path
        bpy.ops.render.render(write_still=True)
    finally:
        for name, mats in mat_stash.items():
            obj = bpy.data.objects.get(name)
            if obj and obj.data:
                for i, m in enumerate(mats):
                    if i < len(obj.data.materials):
                        obj.data.materials[i] = m
        for name, (hr, hv) in hide_stash.items():
            obj = bpy.data.objects.get(name)
            if obj:
                try:
                    obj.hide_render, obj.hide_viewport = hr, hv
                except Exception:
                    pass
        scene.camera = snap["cam"]
        scene.render.film_transparent = snap["trans"]
        scene.render.image_settings.file_format = snap["fmt"]
        scene.render.image_settings.color_mode = snap["mode"]
        scene.render.image_settings.color_depth = snap["depth"]
        scene.render.filepath = snap["path"]
        scene.cycles.samples = snap["samples"]
        scene.cycles.pixel_filter_type = snap["ft"]
        scene.cycles.filter_width = snap["fw"]
        scene.cycles.use_denoising = snap["den"]
        scene.view_settings.view_transform = snap["vt"]
        scene.view_settings.look = snap["look"]


def export_coco_yolo(project_root, rgb_dir, mask_dir, ann_dir, labels_path, fps=1,
                     video_name="seq", export_yolo=False, whole_object_name=None, class_set="fused"):
    """Run masks_to_coco (+ optional coco_to_yolo_grouped) over a rendered sequence."""
    coco_script = Path(project_root) / "labeling_tools" / "masks_to_coco.py"
    Path(ann_dir).mkdir(parents=True, exist_ok=True)
    coco_out = Path(ann_dir) / "annotations_coco.json"
    cmd = [sys.executable, str(coco_script), "--mask_dir", str(mask_dir), "--rgb_dir", str(rgb_dir),
           "--labels", str(labels_path), "--out", str(coco_out), "--fps", str(float(fps)),
           "--video_name", video_name, "--compressed_rle"]
    if whole_object_name:
        cmd += ["--whole_object_name", str(whole_object_name)]
    print(f"[LABEL] COCO export: {' '.join(cmd)}")
    subprocess.run(cmd, check=False)
    if export_yolo:
        # coco_to_yolo_grouped.py takes --coco/--images-dir/--output-dir/--rgb-dirname (and
        # --root as the sequence dir). It was previously called with --seq_dir/--rgb_dirname/
        # --labels, none of which it accepts, so the YOLO export always died on argparse.
        yolo_script = Path(project_root) / "labeling_tools" / "coco_to_yolo_grouped.py"
        cmd2 = [sys.executable, str(yolo_script), "--coco", str(coco_out),
                "--images-dir", str(rgb_dir), "--rgb-dirname", Path(rgb_dir).name,
                "--root", str(Path(rgb_dir).parent), "--output-dir", str(ann_dir),
                "--class-set", str(class_set)]
        print(f"[LABEL] YOLO export: {' '.join(cmd2)}")
        subprocess.run(cmd2, check=False)
    return coco_out
