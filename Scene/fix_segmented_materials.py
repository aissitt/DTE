"""Clean up and fix materials in segmented satellite .blend files.

For each segmented .blend:
  1. Remove unused material slots (inherited from original model but not assigned to faces)
  2. Recalculate normals (ensure consistent outward-facing normals)
  3. Report per-object material/face statistics
  4. Save the cleaned .blend (backup created first)
  5. Re-export to .glb

Usage:
    blender -b -P Scene/fix_segmented_materials.py

    # Fix a specific satellite:
    blender -b -P Scene/fix_segmented_materials.py -- --sat Jason-1

    # Dry run (report only, no changes):
    blender -b -P Scene/fix_segmented_materials.py -- --dry-run
"""
import os
import sys
import shutil
import argparse
import re
from pathlib import Path
from collections import Counter

import bpy
import bmesh


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _sat_name_from_blend(blend_path: str) -> str:
    stem = Path(blend_path).stem
    return re.sub(r'^sat_components_', '', stem)


def _count_faces_per_slot(obj):
    """Return a dict {slot_index: face_count} for a mesh object."""
    counts = Counter()
    if obj.type != 'MESH' or not obj.data:
        return counts
    for poly in obj.data.polygons:
        counts[poly.material_index] += 1
    return counts


def _remove_unused_material_slots(obj, dry_run=False):
    """Remove material slots that have zero faces assigned.

    Returns list of removed material names.
    """
    if obj.type != 'MESH' or not obj.data:
        return []

    face_counts = _count_faces_per_slot(obj)
    num_slots = len(obj.material_slots)

    # Find unused slots (iterate in reverse to preserve indices)
    unused = []
    for i in range(num_slots - 1, -1, -1):
        if face_counts.get(i, 0) == 0:
            mat = obj.material_slots[i].material
            mat_name = mat.name if mat else f"(empty slot {i})"
            unused.append(mat_name)
            if not dry_run:
                obj.active_material_index = i
                bpy.context.view_layer.objects.active = obj
                bpy.ops.object.material_slot_remove()

    unused.reverse()  # report in original order
    return unused


def _recalculate_normals(obj, dry_run=False):
    """Recalculate normals to face outward consistently.

    Returns number of flipped normals.
    """
    if obj.type != 'MESH' or not obj.data or dry_run:
        return 0

    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode='EDIT')
    bm = bmesh.from_edit_mesh(obj.data)
    # snapshot normals so we can count how many recalc flips
    bm.faces.ensure_lookup_table()
    before_normals = [(f.index, tuple(f.normal)) for f in bm.faces]
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.faces.ensure_lookup_table()
    flipped = 0
    for f in bm.faces:
        idx = f.index
        if idx < len(before_normals):
            old_n = before_normals[idx][1]
            new_n = tuple(f.normal)
            # Check if normal direction changed significantly
            dot = sum(a * b for a, b in zip(old_n, new_n))
            if dot < 0.5:  # significant change
                flipped += 1
    bmesh.update_edit_mesh(obj.data)
    bpy.ops.object.mode_set(mode='OBJECT')
    return flipped


def _audit_object(obj):
    """Return audit info for a mesh object."""
    info = {
        'name': obj.name,
        'verts': len(obj.data.vertices) if obj.data else 0,
        'faces': len(obj.data.polygons) if obj.data else 0,
        'material_slots': len(obj.material_slots),
        'materials': [],
        'has_uv': len(obj.data.uv_layers) > 0 if obj.data else False,
    }
    face_counts = _count_faces_per_slot(obj)
    for i, slot in enumerate(obj.material_slots):
        mat = slot.material
        info['materials'].append({
            'index': i,
            'name': mat.name if mat else None,
            'faces': face_counts.get(i, 0),
            'has_nodes': mat.use_nodes if mat else False,
        })
    return info


# ---------------------------------------------------------------------------
# per-satellite processing
# ---------------------------------------------------------------------------

def fix_satellite(blend_path, output_dir=None, dry_run=False):
    """Open a segmented .blend, clean materials, fix normals, save, re-export.

    Returns dict with results.
    """
    blend_path = str(Path(blend_path).resolve())
    sat_name = _sat_name_from_blend(blend_path)
    out_dir = output_dir or str(Path(blend_path).parent)

    print(f"\n{'='*60}")
    print(f"  Processing: {sat_name}")
    print(f"  .blend: {blend_path}")
    print(f"  dry_run: {dry_run}")
    print(f"{'='*60}")

    # Backup original .blend
    if not dry_run:
        backup_path = blend_path + '.bak'
        if not os.path.exists(backup_path):
            shutil.copy2(blend_path, backup_path)
            print(f"  [BACKUP] Created: {backup_path}")
        else:
            print(f"  [BACKUP] Already exists: {backup_path}")

    # Open blend
    bpy.ops.wm.open_mainfile(filepath=blend_path)

    mesh_objs = [obj for obj in bpy.data.objects if obj.type == 'MESH']
    print(f"\n  Found {len(mesh_objs)} mesh objects")

    total_removed = 0
    total_flipped = 0
    results = []

    # Deselect all first
    bpy.ops.object.select_all(action='DESELECT')

    for obj in mesh_objs:
        print(f"\n  --- {obj.name} ---")
        audit_before = _audit_object(obj)

        # Report material slots and face counts
        face_counts = _count_faces_per_slot(obj)
        used_slots = sum(1 for i in range(len(obj.material_slots)) if face_counts.get(i, 0) > 0)
        unused_slots = len(obj.material_slots) - used_slots
        print(f"    {audit_before['verts']} verts, {audit_before['faces']} faces, "
              f"{audit_before['material_slots']} material slots "
              f"({used_slots} used, {unused_slots} unused)")

        for m in audit_before['materials']:
            status = "USED" if m['faces'] > 0 else "UNUSED"
            print(f"    [{status:>6}] slot {m['index']:>2}: '{m['name']}' ({m['faces']} faces)")

        # Remove unused material slots
        removed = _remove_unused_material_slots(obj, dry_run=dry_run)
        if removed:
            print(f"    {'[DRY]' if dry_run else '[FIX]'} Removed {len(removed)} unused slots: {removed}")
            total_removed += len(removed)

        # Recalculate normals
        flipped = _recalculate_normals(obj, dry_run=dry_run)
        if flipped:
            print(f"    {'[DRY]' if dry_run else '[FIX]'} Recalculated normals ({flipped} faces changed)")
            total_flipped += flipped
        else:
            print("    [OK] Normals consistent")

        audit_after = _audit_object(obj) if not dry_run else audit_before
        results.append({
            'name': obj.name,
            'before': audit_before,
            'after': audit_after,
            'removed_materials': removed,
            'normals_flipped': flipped,
        })

    # Save cleaned .blend
    if not dry_run and (total_removed > 0 or total_flipped > 0):
        print(f"\n  [SAVE] Saving cleaned .blend: {blend_path}")
        bpy.ops.wm.save_mainfile(filepath=blend_path)
    elif not dry_run:
        print(f"\n  [SKIP] No changes needed for {sat_name}")

    # Re-export to .glb
    glb_path = os.path.join(out_dir, f"sat_components_{sat_name}.glb")
    if not dry_run:
        print(f"  [EXPORT] Exporting to: {glb_path}")
        bpy.ops.object.select_all(action='SELECT')
        bpy.ops.export_scene.gltf(
            filepath=glb_path,
            export_format='GLB',
            use_selection=False,
            export_apply=True,
            export_materials='EXPORT',
        )
        size_mb = os.path.getsize(glb_path) / (1024 * 1024)
        print(f"  [EXPORT] Done: {glb_path} ({size_mb:.1f} MB)")

    # Summary
    print(f"\n  --- Summary for {sat_name} ---")
    print(f"    Material slots removed: {total_removed}")
    print(f"    Normals recalculated: {total_flipped} faces")

    return {
        'sat_name': sat_name,
        'total_removed': total_removed,
        'total_flipped': total_flipped,
        'objects': results,
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    argv = sys.argv
    if '--' in argv:
        argv = argv[argv.index('--') + 1:]
    else:
        argv = []

    parser = argparse.ArgumentParser(description="Fix segmented .blend materials")
    parser.add_argument('--sat', type=str, default=None,
                        help='Satellite name (e.g. Jason-1). If not set, fix all.')
    parser.add_argument('--seg_dir', type=str, default=None,
                        help='Directory of segmented .blend files. Default: DTE/CAD/segmented_blend/. GLBs always go to CAD/segmented/.')
    parser.add_argument('--dry-run', action='store_true',
                        help='Report only, do not modify files.')
    args = parser.parse_args(argv)

    project_root = Path(__file__).resolve().parent.parent
    seg_dir = Path(args.seg_dir) if args.seg_dir else project_root / 'CAD' / 'segmented_blend'
    if not seg_dir.is_absolute():
        seg_dir = project_root / seg_dir

    # Find targets
    targets = []
    if args.sat:
        blend_path = seg_dir / f"sat_components_{args.sat}.blend"
        if not blend_path.exists():
            print(f"[ERROR] Not found: {blend_path}")
            sys.exit(1)
        targets.append(str(blend_path))
    else:
        targets = sorted(str(f) for f in seg_dir.glob("sat_components_*.blend"))

    if not targets:
        print("[ERROR] No segmented .blend files found.")
        sys.exit(1)

    print(f"\n{'#'*60}")
    print("  SEGMENTED MODEL MATERIAL FIX")
    print(f"  Directory: {seg_dir}")
    print(f"  Targets: {len(targets)}")
    print(f"  Mode: {'DRY RUN' if args.dry_run else 'LIVE (will modify files)'}")
    print(f"{'#'*60}")

    all_results = []
    for blend_path in targets:
        result = fix_satellite(blend_path, output_dir=str(project_root / 'CAD' / 'segmented'), dry_run=args.dry_run)
        all_results.append(result)

    # Grand summary
    print(f"\n\n{'='*60}")
    print("  GRAND SUMMARY")
    print(f"{'='*60}")
    for r in all_results:
        print(f"  {r['sat_name']:.<30s} removed={r['total_removed']} slots, normals_fixed={r['total_flipped']} faces")
    total_slots = sum(r['total_removed'] for r in all_results)
    total_normals = sum(r['total_flipped'] for r in all_results)
    print(f"\n  Total: {total_slots} unused material slots removed, {total_normals} normals fixed")
    if args.dry_run:
        print("  (DRY RUN — no files were modified)")
    print()


if __name__ == '__main__':
    main()
