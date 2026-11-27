r"""Star-field validation renderer.

Renders a star-only scene (black world, no Earth/RSO) at known camera attitudes,
using the photometric star dome (apparent-magnitude flux ladder + multi-pixel PSF +
truth-catalog sidecar). Outputs feed the star-based attitude validator:

  <out>/frames/frame_XXX.png    rendered star fields
  <out>/star_catalog.json       per-star HIP/RA/Dec/mag/world-unit-vector/emission
  <out>/gt_poses.json           per-frame ground-truth camera pose (world, OpenCV, NeRF)
  <out>/camera_intrinsics.json  fx, fy, cx, cy, w, h, K

World frame is equatorial J2000 (ECI-like), same frame the dataset extrinsics export
against, so a recovered attitude matching GT confirms catalog -> world -> camera -> pixel.

Run headless:
  blender -b -P Validation/render_star_field.py -- --out /path/out --mag_limit 7 \
      --emission_at_ref 500 --psf_px 1.5 --blur_px 2 --res 640 640
"""
import os
import sys
import json
import math
import argparse

# Make Scene/ importable (utils, camera_utils, import_objects, rendering_utils)
_THIS = os.path.dirname(os.path.abspath(__file__))
_SCENE = os.path.normpath(os.path.join(_THIS, "..", "Scene"))
for _p in (_SCENE, os.path.dirname(_THIS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bpy
import mathutils

import utils
import camera_utils
import rendering_utils
import import_objects


# Default boresights: (ra_hours, dec_degrees, roll_degrees). Star-dense regions plus
# a near-pole case for the up-vector fallback.
DEFAULT_BORESIGHTS = [
    (5.5, 0.0, 0.0),     # Orion belt region
    (5.5, 0.0, 30.0),    # same field, rolled 30 deg (roll-axis check)
    (11.0, 55.0, 0.0),   # Ursa Major / Big Dipper
    (17.5, -30.0, 0.0),  # Scorpius / toward galactic center
    (3.8, 24.0, 15.0),   # Taurus / Pleiades, rolled
    (2.5, 80.0, 0.0),    # near north pole (up-vector fallback)
]


def fibonacci_boresights(n):
    """n near-uniform boresights over the whole sky (Fibonacci sphere) with a
    decorrelated roll sweep. Returns (ra_hours, dec_degrees, roll_degrees)."""
    golden = math.radians(137.50776405003785)  # golden angle for the RA spiral
    out = []
    for i in range(n):
        z = 1.0 - 2.0 * (i + 0.5) / n            # latitude band, even in sin(dec)
        dec = math.degrees(math.asin(max(-1.0, min(1.0, z))))
        ra_h = (math.degrees(i * golden) % 360.0) / 15.0
        roll = (i * 257.0) % 360.0               # 257 is coprime with 360 -> even roll spread
        out.append((ra_h, dec, roll))
    return out


def _enable_gpu(scene):
    """Configure Cycles for GPU rendering, preferring OptiX then CUDA."""
    scene.render.engine = "CYCLES"
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        chosen = None
        for backend in ("OPTIX", "CUDA"):
            try:
                prefs.compute_device_type = backend
                prefs.get_devices()
                gpus = [d for d in prefs.devices if d.type == backend]
                if gpus:
                    for d in prefs.devices:
                        d.use = (d.type == backend)
                    chosen = backend
                    break
            except Exception:
                continue
        if chosen:
            scene.cycles.device = "GPU"
            print(f"[StarField] Cycles GPU enabled via {chosen} "
                  f"({sum(1 for d in prefs.devices if d.use and d.type == chosen)} device(s))")
        else:
            scene.cycles.device = "CPU"
            print("[StarField][Warn] No GPU device found; falling back to CPU")
    except Exception as e:
        print(f"[StarField][Warn] GPU setup failed ({e}); using CPU")
        scene.cycles.device = "CPU"


def _setup_compositor_blur(scene, blur_px):
    """Add a compositor Gaussian blur to give each star a soft PSF.

    Energy-conserving, so the per-star flux ladder is preserved while the spot widens
    to a few pixels (FWHM ~ 2.355 * blur radius) for sub-pixel centroiding.
    Disabled when blur_px <= 0.
    """
    if blur_px is None or blur_px <= 0:
        scene.use_nodes = False
        return
    scene.use_nodes = True
    tree = scene.node_tree
    for n in list(tree.nodes):
        tree.nodes.remove(n)
    rl = tree.nodes.new("CompositorNodeRLayers")
    blur = tree.nodes.new("CompositorNodeBlur")
    blur.filter_type = "GAUSS"
    blur.use_relative = False
    blur.size_x = int(round(blur_px))
    blur.size_y = int(round(blur_px))
    comp = tree.nodes.new("CompositorNodeComposite")
    tree.links.new(rl.outputs["Image"], blur.inputs["Image"])
    tree.links.new(blur.outputs["Image"], comp.inputs["Image"])
    print(f"[StarField] Compositor Gaussian blur enabled: {blur.size_x}px")


def _boresight_matrix(ra_hours, dec_degrees, roll_degrees):
    """Camera matrix_world (cam-to-world) looking along (RA, Dec).

    Blender camera views down local -Z. World frame is equatorial J2000:
    +X=vernal equinox, +Z=celestial north. Returns a 4x4 mathutils.Matrix at the
    origin (stars at infinity, so camera position is irrelevant).
    """
    ra = math.radians(ra_hours * 15.0)
    dec = math.radians(dec_degrees)
    # Boresight (view direction) unit vector in world.
    f = mathutils.Vector((
        math.cos(dec) * math.cos(ra),
        math.cos(dec) * math.sin(ra),
        math.sin(dec),
    )).normalized()

    up0 = mathutils.Vector((0.0, 0.0, 1.0))   # celestial north
    if abs(f.dot(up0)) > 0.999:               # near pole -> fallback up
        up0 = mathutils.Vector((0.0, 1.0, 0.0))

    Zc = -f                                    # camera local +Z (back), view dir is -Z
    Xc = up0.cross(Zc).normalized()
    Yc = Zc.cross(Xc).normalized()

    # roll about the boresight (local Z)
    r = math.radians(roll_degrees)
    cr, sr = math.cos(r), math.sin(r)
    Xr = (Xc * cr + Yc * sr).normalized()
    Yr = (Xc * (-sr) + Yc * cr).normalized()

    return mathutils.Matrix((
        (Xr.x, Yr.x, Zc.x, 0.0),
        (Xr.y, Yr.y, Zc.y, 0.0),
        (Xr.z, Yr.z, Zc.z, 0.0),
        (0.0,  0.0,  0.0,  1.0),
    ))


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description="Render a star-only validation field at known attitudes")
    ap.add_argument("--out", required=True, help="Output directory")
    ap.add_argument("--mag_limit", type=float, default=7.0)
    ap.add_argument("--mag_ref", type=float, default=0.0)
    ap.add_argument("--emission_at_ref", type=float, default=500.0,
                    help="Emission strength for a magnitude=mag_ref star (tune for exposure)")
    ap.add_argument("--radius_km", type=float, default=1_000_000.0)
    ap.add_argument("--psf_px", type=float, default=1.5,
                    help="Target star disk radius in pixels (proto sphere size)")
    ap.add_argument("--blur_px", type=float, default=2.0,
                    help="Compositor Gaussian blur radius in px (0 disables)")
    ap.add_argument("--lens_mm", type=float, default=50.0)
    ap.add_argument("--sensor_mm", type=float, default=36.0)
    ap.add_argument("--res", type=int, nargs=2, default=[640, 640])
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--no_denoise", action="store_true",
                    help="disable the Cycles denoiser (use with high samples for a tighter centroid floor)")
    ap.add_argument("--boresights", type=str, default=None,
                    help="JSON list of [ra_hours, dec_deg, roll_deg]; default uses a built-in set")
    ap.add_argument("--n_frames", type=int, default=0,
                    help="if >0, generate this many Fibonacci-sphere boresights with a roll sweep")
    args = ap.parse_args(argv)

    out_dir = os.path.abspath(args.out)
    frames_dir = os.path.join(out_dir, "frames")
    os.makedirs(frames_dir, exist_ok=True)

    if args.n_frames and args.n_frames > 0:
        boresights = fibonacci_boresights(args.n_frames)
    elif args.boresights:
        boresights = json.loads(args.boresights)
    else:
        boresights = DEFAULT_BORESIGHTS

    # --- Fresh black scene ---
    utils.clear_scene()
    scene = bpy.context.scene
    scene.render.resolution_x = int(args.res[0])
    scene.render.resolution_y = int(args.res[1])
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    _enable_gpu(scene)
    scene.cycles.samples = int(args.samples)
    # denoiser smooths faint PSFs and biases star centroids; off + more samples gives
    # a tighter centroiding floor
    try:
        scene.cycles.use_denoising = (not args.no_denoise)
        print(f"[StarField] denoiser {'OFF' if args.no_denoise else 'ON'}, samples={args.samples}")
    except Exception as e:
        print(f"[StarField][Warn] could not set denoiser: {e}")
    # linear-ish tonemap so the magnitude ladder reads correctly
    try:
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.look = "None"
        scene.view_settings.exposure = 0.0
        scene.view_settings.gamma = 1.0
    except Exception as e:
        print(f"[StarField][Warn] Could not set Standard view transform: {e}")
    rendering_utils.set_black_render_background()

    # --- Camera at the origin with the configured intrinsics ---
    cam_data = bpy.data.cameras.new("StarCam")
    cam_data.lens = float(args.lens_mm)
    cam_data.sensor_width = float(args.sensor_mm)
    # match the production chaser camera: square sensor + AUTO fit so a square render
    # gives fy == fx (default sensor_height of 24 would make fl_y wrong)
    cam_data.sensor_height = float(args.sensor_mm)
    cam_data.sensor_fit = "AUTO"
    cam_data.clip_start = 0.1
    cam_data.clip_end = utils.km_to_BU(args.radius_km) * 2.0
    cam = bpy.data.objects.new("StarCam", cam_data)
    scene.collection.objects.link(cam)
    cam.location = (0.0, 0.0, 0.0)
    cam.rotation_mode = "QUATERNION"
    scene.camera = cam

    # --- Photometric star dome + truth catalog sidecar ---
    import_objects.build_star_dome_photometric(
        mag_limit=args.mag_limit,
        radius_km=args.radius_km,
        psf_target_px=args.psf_px,
        camera=cam,
        mag_ref=args.mag_ref,
        emission_at_ref=args.emission_at_ref,
        catalog_out_path=os.path.join(out_dir, "star_catalog.json"),
    )

    _setup_compositor_blur(scene, args.blur_px)

    # --- Intrinsics (single source of truth: camera_utils) ---
    intr = camera_utils.calculate_camera_parameters(cam)
    intr = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in intr.items()}
    with open(os.path.join(out_dir, "camera_intrinsics.json"), "w", encoding="utf-8") as f:
        json.dump(intr, f, indent=2)

    # --- Render each known attitude and record ground-truth poses ---
    poses = []
    for i, (ra_h, dec_d, roll_d) in enumerate(boresights):
        M = _boresight_matrix(ra_h, dec_d, roll_d)
        cam.matrix_world = M
        bpy.context.view_layer.update()

        fname = f"frame_{i:03d}.png"
        scene.render.filepath = os.path.join(frames_dir, fname)
        bpy.ops.render.render(write_still=True)
        print(f"[StarField] Rendered {fname}: boresight RA={ra_h}h Dec={dec_d} roll={roll_d}")

        R_w2cv, t_w2cv = camera_utils.matrix_world_to_opencv(M)
        T_nerf = camera_utils.matrix_world_to_nerf(M)
        poses.append({
            "frame_index": i,
            "file": f"frames/{fname}",
            "boresight_ra_hours": ra_h,
            "boresight_dec_degrees": dec_d,
            "roll_degrees": roll_d,
            "matrix_world": [list(row) for row in M],
            "opencv_R_w2c": [list(r) for r in R_w2cv],
            "opencv_t_w2c": list(t_w2cv),
            "nerf_c2w": [list(r) for r in T_nerf],
        })

    with open(os.path.join(out_dir, "gt_poses.json"), "w", encoding="utf-8") as f:
        json.dump({
            "frame": "equatorial J2000 (ECI-like); world == J2000, identity rotation",
            "convention_note": "opencv_*: world->camera, +Z fwd/+X right/+Y down. "
                               "nerf_c2w: camera->world, OpenGL (+Y up, -Z fwd).",
            "poses": poses,
        }, f, indent=2, default=float)

    print(f"[StarField] Done. {len(poses)} frames -> {frames_dir}")
    print(f"[StarField] Catalog -> {os.path.join(out_dir, 'star_catalog.json')}")
    print(f"[StarField] GT poses -> {os.path.join(out_dir, 'gt_poses.json')}")


if __name__ == "__main__":
    main()
