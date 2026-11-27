#!/usr/bin/env python3
"""
Export a segmented .blend (Components collection) to a GLB with separate objects.
Run inside Blender:
  blender -b <segmented.blend> --python export_segmented_glb.py -- --out <out.glb>
"""

import bpy
import sys
import os
import argparse


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description="Export Components collection to GLB")
    ap.add_argument("--out", required=True, help="Output .glb path")
    ap.add_argument("--collection", default="Components", help="Collection to export")
    return ap.parse_args(argv)


def main():
    a = parse_args()
    out_path = a.out
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    coll = bpy.data.collections.get(a.collection)
    if not coll:
        raise SystemExit(f"Collection '{a.collection}' not found.")

    # select only the collection's meshes so use_selection export is clean
    bpy.ops.object.select_all(action="DESELECT")
    export_objs = [o for o in coll.all_objects if o.type == "MESH"]
    if not export_objs:
        raise SystemExit(f"No mesh objects found in collection '{a.collection}'.")

    for o in export_objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = export_objs[0]

    bpy.ops.export_scene.gltf(
        filepath=out_path,
        export_format="GLB",
        use_selection=True,
        export_apply=False,
        export_yup=True,
    )

    print(f"[OK] Exported segmented GLB: {out_path}")


if __name__ == "__main__":
    main()
