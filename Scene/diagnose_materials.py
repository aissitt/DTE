"""Dump a JSON report of scene materials, nodes, and texture paths for debugging.

Run via Blender headless on a built scene; writes diagnostics_materials.json next
to the blend.
"""
import bpy
import json


def _safe_default(sock):
    if sock is None:
        return None
    try:
        return list(sock.default_value)
    except Exception:
        try:
            return sock.default_value
        except Exception:
            return None


def _link_info(sock):
    if sock is None or not getattr(sock, "is_linked", False):
        return None
    try:
        link = sock.links[0]
        return {
            "from_node": link.from_node.name,
            "from_type": link.from_node.type,
            "from_socket": link.from_socket.name,
        }
    except Exception:
        return {"from_node": None, "from_type": None, "from_socket": None}


def _image_info(node):
    img = getattr(node, "image", None)
    if img is None:
        return None
    return {
        "name": img.name,
        "filepath": img.filepath,
        "packed": getattr(img, "packed_file", None) is not None,
        "colorspace": getattr(img.colorspace_settings, "name", None),
    }


def _material_summary(mat):
    summary = {
        "name": mat.name,
        "use_nodes": mat.use_nodes,
        "blend_method": getattr(mat, "blend_method", None),
        "shadow_method": getattr(mat, "shadow_method", None),
        "has_principled": False,
        "has_osl_script": False,
        "osl_scripts": [],
        "has_earth_surface": False,
        "has_earth_clouds": False,
        "uses_metallic_map": False,
        "base_color_linked": None,
    }

    if not mat.use_nodes or not mat.node_tree:
        return summary

    for n in mat.node_tree.nodes:
        if n.type == "BSDF_PRINCIPLED":
            summary["has_principled"] = True
            base_color = n.inputs.get("Base Color")
            summary["base_color_linked"] = base_color.is_linked if base_color else None
            metallic = n.inputs.get("Metallic")
            if metallic and metallic.is_linked:
                summary["uses_metallic_map"] = True
                # record where the metallic link comes from
                info = _link_info(metallic)
                if info:
                    summary["metallic_from"] = info
        elif n.type == "SCRIPT":
            summary["has_osl_script"] = True
            fp = getattr(n, "filepath", None)
            entry = {"name": n.name, "filepath": fp}
            summary["osl_scripts"].append(entry)
            if isinstance(fp, str):
                if "earth_surface.osl" in fp:
                    summary["has_earth_surface"] = True
                if "earth_clouds.osl" in fp:
                    summary["has_earth_clouds"] = True
        elif n.type == "TEX_IMAGE":
            img = getattr(n, "image", None)
            if img and isinstance(img.filepath, str):
                if "metal" in img.filepath.lower():
                    summary["uses_metallic_map"] = True

    return summary


def _node_details(n):
    ent = {"name": n.name, "type": n.type}

    if n.type == "BSDF_PRINCIPLED":
        ent["inputs"] = {
            "Base Color": {
                "default": _safe_default(n.inputs.get("Base Color")),
                "linked": _link_info(n.inputs.get("Base Color")),
            },
            "Roughness": {
                "default": _safe_default(n.inputs.get("Roughness")),
                "linked": _link_info(n.inputs.get("Roughness")),
            },
            "Metallic": {
                "default": _safe_default(n.inputs.get("Metallic")),
                "linked": _link_info(n.inputs.get("Metallic")),
            },
            "Specular": {
                "default": _safe_default(n.inputs.get("Specular")),
                "linked": _link_info(n.inputs.get("Specular")),
            },
            "Specular IOR Level": {
                "default": _safe_default(n.inputs.get("Specular IOR Level")),
                "linked": _link_info(n.inputs.get("Specular IOR Level")),
            },
            "Normal": {
                "linked": _link_info(n.inputs.get("Normal")),
            },
        }

    if n.type == "TEX_IMAGE":
        ent["image"] = _image_info(n)

    if n.type == "SCRIPT":
        ent["filepath"] = getattr(n, "filepath", None)
        ent["mode"] = getattr(n, "mode", None)
        ent["inputs"] = [i.name for i in n.inputs] if hasattr(n, "inputs") else []

    if n.type == "GROUP":
        ent["group"] = getattr(n, "node_tree", None).name if getattr(n, "node_tree", None) else None

    return ent


def _material_report(mat):
    entry = _material_summary(mat)
    entry["nodes"] = []
    if mat.use_nodes and mat.node_tree:
        for n in mat.node_tree.nodes:
            if n.type in {
                "BSDF_PRINCIPLED", "TEX_IMAGE", "SCRIPT", "GROUP",
                "NORMAL_MAP", "BUMP", "MIX_RGB", "MIX", "DISPLACEMENT",
                "OUTPUT_MATERIAL", "EMISSION"
            }:
                entry["nodes"].append(_node_details(n))
    return entry


def obj_report(obj):
    """Material/visibility summary dict for one object (and its mesh materials)."""
    out = {
        "name": obj.name,
        "type": obj.type,
        "color": list(obj.color),
        "hide_viewport": obj.hide_viewport,
        "hide_render": obj.hide_render,
        "material_slots": [],
    }
    if obj.type == "MESH":
        for idx, slot in enumerate(obj.material_slots):
            mat = slot.material
            out["material_slots"].append({
                "index": idx,
                "material": mat.name if mat else None,
                "link": getattr(slot, "link", None),
            })

        out["materials"] = []
        for m in obj.data.materials:
            if m is None:
                out["materials"].append({"name": None})
                continue
            out["materials"].append(_material_report(m))
    return out


def main():
    scene = bpy.context.scene
    data = {
        "render_engine": scene.render.engine,
        "view_transform": scene.view_settings.view_transform,
        "exposure": scene.view_settings.exposure,
        "gamma": scene.view_settings.gamma,
        "world_color": list(scene.world.color) if scene.world else None,
        "world_use_nodes": scene.world.use_nodes if scene.world else None,
        "lights": [
            {
                "name": o.name,
                "type": o.data.type,
                "energy": o.data.energy,
                "location": list(o.location),
            }
            for o in bpy.data.objects
            if o.type == "LIGHT"
        ],
        "objects": [],
    }

    # track missing/empty image paths
    img_verify = {
        "total_images": 0,
        "missing_paths": 0,
        "missing": [],
    }

    rso = bpy.data.objects.get("Cassini") or bpy.data.objects.get("RSO")
    if rso:
        data["objects"].append(obj_report(rso))
        for c in rso.children:
            data["objects"].append(obj_report(c))
    earth = bpy.data.objects.get("Earth")
    if earth and (not rso or earth != rso):
        data["objects"].append(obj_report(earth))
    moon = bpy.data.objects.get("Moon")
    if moon:
        data["objects"].append(obj_report(moon))
    clouds = bpy.data.objects.get("clouds")
    if clouds:
        data["objects"].append(obj_report(clouds))

    # check every texture node for an empty filepath
    for obj in data["objects"]:
        for mat in obj.get("materials", []) or []:
            for node in mat.get("nodes", []) or []:
                if node.get("type") != "TEX_IMAGE":
                    continue
                img = node.get("image") or {}
                name = img.get("name")
                path = img.get("filepath") or ""
                img_verify["total_images"] += 1
                if not path:
                    img_verify["missing_paths"] += 1
                    img_verify["missing"].append({"name": name, "filepath": path})

    data["image_verification"] = img_verify

    print("\n=== MATERIAL DIAGNOSTICS ===")
    print(json.dumps(data, indent=2))
    out_path = bpy.path.abspath("//diagnostics_materials.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print("[OK] Wrote", out_path)


if __name__ == "__main__":
    main()
