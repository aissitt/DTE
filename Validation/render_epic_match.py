#!/usr/bin/env python3
"""Render Earth scenes matched to DSCOVR/EPIC geometry.

Runs inside Blender:
    blender --background Scene/programmatic_setup.blend \
        -P Validation/render_epic_match.py -- \
        --metadata Validation/epic_cache/metadata.json \
        --output_dir Validation/results/hapke_full \
        --resolution 1024 \
        --project_root <repo>

Always runs scene_setup.main() to (re)load Earth, clouds, shaders, etc.
"""

import os
import sys
import json
import math
import argparse
import numpy as np
from pathlib import Path

import bpy

# Ensure Scene/ is on the path
script_dir = os.path.dirname(bpy.data.filepath) if bpy.data.filepath else os.path.dirname(__file__)
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

scene_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Scene")
if scene_dir not in sys.path:
    sys.path.insert(0, scene_dir)

from utils import km_to_BU, MEAN_SUN_DISTANCE_KM, BASE_SOLAR_ENERGY
from rendering_utils import set_object_sun_dir_vector
from import_objects import setup_sun_light
from utils import clear_sunlight


# ─────────────────────────────────────────
# Cloud texture swapping
# ─────────────────────────────────────────

def swap_cloud_texture(cloud_map_path):
    """Point the cloud layer (every lookup of its map, the bump samples included) and the
    Earth's cloud-shadow lookup at a date-specific cloud map (grayscale PNG)."""
    if not os.path.exists(cloud_map_path):
        print(f"[WARN] Cloud map not found: {cloud_map_path}")
        return False
    new_img = bpy.data.images.load(cloud_map_path, check_existing=True)
    new_img.colorspace_settings.name = 'Non-Color'
    swapped = 0
    for obj_name, node_name in (("clouds", None), ("Earth", "CloudShadowMap")):
        obj = bpy.data.objects.get(obj_name)
        if not obj or not obj.data.materials or not obj.data.materials[0].use_nodes:
            continue
        nodes = obj.data.materials[0].node_tree.nodes
        texs = [nodes.get(node_name)] if node_name else [n for n in nodes if n.type == 'TEX_IMAGE' and n.image]
        for tex in texs:
            if tex is not None:
                tex.image = new_img
                swapped += 1
    print(f"[EPIC] Cloud texture -> {os.path.basename(cloud_map_path)} ({swapped} nodes)")
    return swapped > 0


def get_cloud_map_for_date(date_str, cloud_dir):
    """Cloud map (clouds_YYYY-MM-DD.png) under cloud_dir for date_str, or None."""
    if not cloud_dir:
        return None
    cloud_path = os.path.join(cloud_dir, f"clouds_{date_str}.png")
    if os.path.exists(cloud_path):
        return cloud_path
    return None


# ─────────────────────────────────────────
# Geometry helpers
# ─────────────────────────────────────────

def compute_gmst_deg(year, month, day, hour, minute, second):
    """Greenwich Mean Sidereal Time in degrees at the EPIC frame's own timestamp.

    The angle comes from utils.gmst_rad, the same definition the render pipeline spins
    Earth by, so a validation frame and a rendered dataset put the geography in the
    same place. The time source stays the EPIC image's UTC.
    """
    from utils import gmst_rad
    return math.degrees(gmst_rad((year, month, day, hour, minute, second)))


def parse_epic_datetime(date_str):
    """Parse EPIC date string 'YYYY-MM-DD HH:MM:SS' into components."""
    parts = date_str.split(" ")
    ymd = list(map(int, parts[0].split("-")))
    hms = list(map(float, parts[1].split(":")))
    return ymd + hms  # [year, month, day, hour, minute, second]


def j2000_to_vec(j2000_dict):
    """Convert EPIC J2000 position dict to numpy array in km."""
    return np.array([j2000_dict["x"], j2000_dict["y"], j2000_dict["z"]])


def compute_epic_lens_mm(dscovr_dist_km, sensor_width_mm=36.0, match_fov_deg=0.62):
    """Focal length matching EPIC's 0.62 deg FOV.
    FOV = 2 * atan(sensor_width / (2 * focal_length)).
    """
    half_fov_rad = math.radians(match_fov_deg / 2.0)
    focal_mm = (sensor_width_mm / 2.0) / math.tan(half_fov_rad)
    return focal_mm  # ~3327 mm for 36mm sensor


# ─────────────────────────────────────────
# Core render function
# ─────────────────────────────────────────

def render_epic_matched(epic_record, output_dir, resolution=1024, ablation="hapke_full",
                        cloud_dir=None, hide_atmo=False):
    """Render one Earth frame matched to EPIC geometry.

    epic_record: dict from metadata.json (sun/dscovr J2000, date, identifier).
    ablation: label for the render condition.
    cloud_dir: date-specific cloud maps (clouds_YYYY-MM-DD.png).
    Returns a render-info dict, or None on failure.
    """
    import mathutils as mu

    identifier = epic_record["identifier"]
    date_str = epic_record["date"]  # "2024-02-18 01:04:37"
    dt = parse_epic_datetime(date_str)

    # ── 0. Swap cloud texture for this date ──
    if cloud_dir:
        day_str = date_str.split(" ")[0]  # "2024-02-18"
        cloud_path = get_cloud_map_for_date(day_str, cloud_dir)
        if cloud_path:
            swap_cloud_texture(cloud_path)
        else:
            print(f"[WARN] No cloud map for {day_str}, using existing texture")

    sun_j2000_km = j2000_to_vec(epic_record["sun_j2000_position"])
    dscovr_j2000_km = j2000_to_vec(epic_record["dscovr_j2000_position"])

    # ── Earth object ──
    earth_obj = bpy.data.objects.get("Earth")
    if not earth_obj:
        print("[ERROR] Earth object not found in scene")
        return None

    # Store original orientation
    orig_earth_mode = earth_obj.rotation_mode
    orig_earth_quat = earth_obj.rotation_quaternion.copy()
    orig_earth_rot = earth_obj.rotation_euler.copy()

    # ── 1. Orient the Earth at the frame time (clouds and Atmo are its children) ──
    from utils import earth_rotation_quaternion
    gmst_deg = compute_gmst_deg(*dt)
    earth_obj.rotation_mode = 'QUATERNION'
    earth_obj.rotation_quaternion = earth_rotation_quaternion(tuple(dt))

    print(f"[EPIC] {identifier}: ITRS orientation (GMST={gmst_deg:.2f}°)")

    # ── 2. Sun direction and lighting ──
    # sun_dir = observer -> Sun
    sun_dir = sun_j2000_km / np.linalg.norm(sun_j2000_km)
    sun_dist_km = np.linalg.norm(sun_j2000_km)

    clear_sunlight()
    sun_light = setup_sun_light()

    # drop any leftover animation on SunLight
    if sun_light.animation_data:
        sun_light.animation_data_clear()
    if sun_light.data.animation_data:
        sun_light.data.animation_data_clear()

    # negate sun_dir so rays travel FROM sun TO Earth (DSCOVR is on the sun side, so
    # the un-negated earth-test shortcut would light the wrong hemisphere)
    quat = mu.Vector((-sun_dir).tolist()).to_track_quat('-Z', 'Y')
    sun_light.rotation_mode = 'QUATERNION'
    sun_light.rotation_quaternion = quat
    sun_light.data.energy = BASE_SOLAR_ENERGY * (MEAN_SUN_DISTANCE_KM / sun_dist_km) ** 2

    # inject sun_dir and the irradiance at this Sun distance into Earth/clouds/Atmo
    from rendering_utils import set_object_sun_irradiance
    for _name in ("Earth", "clouds", "Atmo"):
        set_object_sun_dir_vector(_name, sun_dir.tolist())
        set_object_sun_irradiance(_name, sun_dist_km)

    # confirm sun_dir reached the shaders
    def _sunvec_for(obj_name):
        obj = bpy.data.objects.get(obj_name)
        if not obj or not obj.data.materials:
            return None
        m = obj.data.materials[0]
        if not m.use_nodes:
            return None
        n = m.node_tree.nodes
        vec = n.get('SunDirectionVector')
        if not vec:
            return None
        return (vec.inputs[0].default_value, vec.inputs[1].default_value, vec.inputs[2].default_value)

    print(f"[SunDir] Earth: {_sunvec_for('Earth')} | Clouds: {_sunvec_for('clouds')}")

    # ── 3. Camera at DSCOVR position ──
    # DSCOVR J2000 position is relative to Earth center
    dscovr_dist_km = np.linalg.norm(dscovr_j2000_km)
    cam_distance = km_to_BU(dscovr_dist_km)

    # camera along the DSCOVR direction from Earth
    dscovr_dir = dscovr_j2000_km / dscovr_dist_km
    cam_loc = mu.Vector(earth_obj.location) + mu.Vector(dscovr_dir.tolist()) * cam_distance
    cam_dir = mu.Vector(earth_obj.location) - cam_loc
    cam_rot = cam_dir.to_track_quat('-Z', 'Y')

    cam_name = "EpicMatchCam"
    if cam_name in bpy.data.objects:
        bpy.data.objects.remove(bpy.data.objects[cam_name], do_unlink=True)
    cam_data = bpy.data.cameras.new(cam_name)
    cam_obj = bpy.data.objects.new(cam_name, cam_data)
    bpy.context.collection.objects.link(cam_obj)
    cam_obj.location = cam_loc
    cam_obj.rotation_mode = 'QUATERNION'
    cam_obj.rotation_quaternion = cam_rot
    bpy.context.scene.camera = cam_obj

    # deep-space camera clipping
    cam_obj.data.lens = compute_epic_lens_mm(dscovr_dist_km)  # ~3327 mm for EPIC 0.62 deg FOV
    cam_obj.data.sensor_width = 36.0
    cam_obj.data.clip_start = km_to_BU(0.0001)  # 10 cm
    cam_obj.data.clip_end = km_to_BU(3_000_000)  # 3M km

    print(f"[EPIC] Camera: dist={dscovr_dist_km:.0f} km, lens={cam_obj.data.lens:.0f} mm, "
          f"loc={tuple(f'{v:.1f}' for v in cam_loc)}")

    # ── 4. Hide RSO, stardome, chaser cameras ──
    for obj_name in ["RSO", "Cassini", "Jason-1", "Clementine", "ICESatB", "Sentinel-6"]:
        obj = bpy.data.objects.get(obj_name)
        if obj:
            obj.hide_render = True

    for obj in bpy.data.objects:
        if "Chaser" in obj.name and obj.type == 'CAMERA':
            obj.hide_render = True
        if obj.name.startswith("StarDome") or obj.name.startswith("StarProto"):
            obj.hide_render = True

    atmo_obj = bpy.data.objects.get("Atmo")
    if atmo_obj:
        atmo_obj.hide_render = hide_atmo

    # ── 5. Render ──
    os.makedirs(output_dir, exist_ok=True)
    scene = bpy.context.scene

    # Standard (not Filmic) color management for physically accurate output
    scene.display_settings.display_device = 'sRGB'
    scene.view_settings.view_transform = 'Standard'
    scene.view_settings.look = 'None'
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0

    scene.render.image_settings.file_format = 'PNG'
    scene.render.resolution_x = resolution
    scene.render.resolution_y = resolution
    scene.render.resolution_percentage = 100

    out_filename = f"dte_{ablation}_{identifier}.png"
    scene.render.filepath = os.path.join(output_dir, out_filename)

    bpy.context.view_layer.update()
    bpy.ops.render.render(write_still=True)
    print(f"[EPIC] Rendered: {out_filename}")

    earth_obj.rotation_mode = orig_earth_mode
    earth_obj.rotation_quaternion = orig_earth_quat
    earth_obj.rotation_euler = orig_earth_rot

    return {
        "identifier": identifier,
        "output_path": scene.render.filepath,
        "gmst_deg": gmst_deg,
        "sun_dist_km": sun_dist_km,
        "dscovr_dist_km": dscovr_dist_km,
        "lens_mm": cam_data.lens,
    }


# ─────────────────────────────────────────
# Batch render
# ─────────────────────────────────────────

def render_epic_batch(metadata_path, output_dir, resolution=1024, ablation="hapke_full",
                      cloud_dir=None, hide_atmo=False):
    """Render all records from a metadata.json file. Returns result dicts."""
    with open(metadata_path) as f:
        records = json.load(f)

    print(f"\n=== EPIC Batch Render: {len(records)} records ===")
    print(f"  Output: {output_dir}")
    print(f"  Resolution: {resolution}x{resolution}")
    print(f"  Ablation: {ablation}")
    if cloud_dir:
        print(f"  Cloud maps: {cloud_dir}")
    print(f"  Atmo: {'hidden' if hide_atmo else 'shown'}")

    results = []
    for i, rec in enumerate(records):
        print(f"\n--- [{i+1}/{len(records)}] {rec['identifier']} ---")
        result = render_epic_matched(rec, output_dir, resolution, ablation,
                                     cloud_dir=cloud_dir, hide_atmo=hide_atmo)
        if result:
            results.append(result)

    manifest_path = os.path.join(output_dir, "render_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved render manifest to {manifest_path}")

    return results


# ─────────────────────────────────────────
# Checks
# ─────────────────────────────────────────

def check_renders(output_dir, metadata_path):
    """Verify rendered images exist and are non-trivial."""
    with open(metadata_path) as f:
        records = json.load(f)

    issues = []
    n_ok = 0

    for rec in records:
        identifier = rec["identifier"]
        # match any ablation label
        found = False
        for f in os.listdir(output_dir):
            if identifier in f and f.endswith(".png"):
                fpath = os.path.join(output_dir, f)
                fsize = os.path.getsize(fpath)
                if fsize < 1000:
                    issues.append(f"  {identifier}: render too small ({fsize} bytes)")
                else:
                    n_ok += 1
                    found = True
                break
        if not found and not any(identifier in iss for iss in issues):
            issues.append(f"  {identifier}: no rendered image found")

    print(f"\n=== Render Check: {output_dir} ===")
    print(f"  Expected: {len(records)}, Found OK: {n_ok}, Issues: {len(issues)}")
    for iss in issues:
        print(iss)
    return len(issues) == 0


# ─────────────────────────────────────────
# CLI (inside Blender)
# ─────────────────────────────────────────

def parse_args():
    """Parse CLI args after Blender's '--' separator."""
    argv = sys.argv
    if '--' in argv:
        argv = argv[argv.index('--') + 1:]
    else:
        argv = []

    parser = argparse.ArgumentParser(description="Render EPIC-matched DTE Earth images")
    parser.add_argument("--metadata", required=True,
                        help="Path to metadata.json from pull_epic.py")
    parser.add_argument("--output_dir", default="Validation/results/hapke_full",
                        help="Output directory for rendered images")
    parser.add_argument("--resolution", type=int, default=1024,
                        help="Render resolution (square, default 1024)")
    parser.add_argument("--ablation", default="hapke_full",
                        help="Ablation label (hapke_full, principled, lambertian)")
    parser.add_argument("--project_root",
                        help="DTE project root (for resolving paths)")
    parser.add_argument("--cloud_dir",
                        help="Directory with date-specific cloud maps (clouds_YYYY-MM-DD.png)")
    parser.add_argument("--hide_atmo", action="store_true",
                        help="Hide the atmosphere shell")
    parser.add_argument("--check_only", action="store_true",
                        help="Only check existing renders")
    return parser.parse_args(argv)


def init_scene(project_root, ablation="hapke_full"):
    """Initialize the scene via scene_setup.main() (Earth, clouds, shaders, Moon, RSO).

    ablation: 'hapke_full' uses the Hapke BRDF, 'principled' the Principled BSDF.
    """
    import scene_setup

    use_brdf = (ablation != "principled")
    cfg = {
        "project_root": str(project_root),
        "use_brdf": use_brdf,
        "use_gpu": True,
        "compute_backend": "OPTIX",
        "render_engine": "CYCLES",
        "RSO_name": "Jason-1",  # hidden anyway
        "orbit_radius_km": 7090.0,
        "start_time": "2025-02-08 08:46:03",
        "orbit_inclination": 0.0,
    }
    print(f"[EPIC] Initializing scene via scene_setup.main() (use_brdf={use_brdf})")
    scene_setup.main(cfg)
    print("[EPIC] Scene initialization complete")


def main():
    args = parse_args()

    # resolve paths relative to project root if provided
    if args.project_root:
        root = Path(args.project_root)
        if not Path(args.metadata).is_absolute():
            args.metadata = str(root / args.metadata)
        if not Path(args.output_dir).is_absolute():
            args.output_dir = str(root / args.output_dir)
        if args.cloud_dir and not Path(args.cloud_dir).is_absolute():
            args.cloud_dir = str(root / args.cloud_dir)

    if args.check_only:
        ok = check_renders(args.output_dir, args.metadata)
        sys.exit(0 if ok else 1)

    # always run scene_setup: the blend file may hold stale objects from a prior
    # session with textures not wired up
    if not args.project_root:
        print("[ERROR] --project_root is required for scene initialization.")
        sys.exit(1)
    init_scene(args.project_root, ablation=args.ablation)

    render_epic_batch(
        metadata_path=args.metadata,
        output_dir=args.output_dir,
        resolution=args.resolution,
        ablation=args.ablation,
        cloud_dir=args.cloud_dir,
        hide_atmo=args.hide_atmo,
    )

    ok = check_renders(args.output_dir, args.metadata)
    if not ok:
        print("[WARN] Some renders failed checks")


if __name__ == "__main__":
    main()
