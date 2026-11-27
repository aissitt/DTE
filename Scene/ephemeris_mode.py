"""CSV ephemeris mode: drive the scene from a recorded mission CSV instead of
analytic orbit generation + Skyfield.

Runs after scene_setup.main() has built the world (real Hapke Earth, clouds,
RSO, star dome, chaser camera), so it inherits that scene and only drives
per-frame placement + render. Dispatched from run.py on inspection_orbit ==
"EPHEMERIS_CSV". Parallels turntable.py but keeps the full Earth world.

Each CSV row is one frame: target(RSO) + chaser ECI poses, Sun/Moon ECI
positions, attitudes. Target sits at the scene origin; everything else is placed
relative to it (to_scene_units_km(body_eci - target_eci)), matching the rest of
the pipeline. The chaser is the imaging sensor; at SDA range the target is a
small blob, so GT centroid/bbox are projected analytically rather than masked.

Outputs (per chaser frame): RGB, camera_intrinsics.json, transforms_nerf.json,
transforms_opencv.json, and mission_meta.json (time, ECI states, range, phase
angle, target pixel centroid + size, lighting flag).
"""
import json
import math
import os
import shutil

import numpy as np

import bpy
from mathutils import Quaternion, Vector

import mission_csv
from utils import to_scene_units_km
from camera_utils import (blender_camera_intrinsics, PointingError, matrix_world_to_nerf,
                          matrix_world_to_opencv, transform_convention,
                          CAMERA_AXES_BLENDER, CAMERA_AXES_OPENCV)

# ======================
# PHOTOMETRY CONSTANTS
# ======================
M_SUN_APPARENT = -26.74  # Sun's apparent V magnitude
STAR_MAG_LIMIT = 7.0  # faintest catalog star placed on the dome and fetched from Gaia


def _load_camera_preset(cfg):
    """Resolve the sensor config. If cfg has "camera_preset", load that entry from
    configs/cameras.json; otherwise fall back to an inline "sda_sensor" block. Inline
    "sda_sensor" keys override preset keys so a run can tweak one value."""
    preset = {}
    name = cfg.get("camera_preset")
    if name:
        root = cfg.get("project_root") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = os.path.join(root, "configs", "cameras.json")
        try:
            with open(path) as f:
                cams = json.load(f)
            preset = dict(cams.get(name, {}))
            if not preset:
                print(f"[ephemeris] camera_preset '{name}' not in {path}; using sda_sensor block")
            else:
                print(f"[ephemeris] camera preset '{name}' ({preset.get('description','')})")
        except Exception as e:
            print(f"[ephemeris] could not load camera preset '{name}': {e}")
    preset.update(cfg.get("sda_sensor", {}) or {})  # inline overrides win
    return preset


def _set_sda_sensor(cam_obj, cam_cfg):
    """Override the chaser camera with the sensor from config, and return the EFFECTIVE
    across-track FOV in degrees.

    cam_cfg keys, in the order they are preferred:
      focal_length_mm (or lens_mm) + pixel_pitch_um  - exact intrinsics from the detector
      focal_length_mm (or lens_mm) + sensor_width_mm - the regular inspection-camera form
      focal_length_mm (or lens_mm) + ffov_across_deg - sensor derived from the stated FOV
      sensor_width_mm + ffov_across_deg              - lens derived from the stated FOV
    plus resolution_x, resolution_y.

    Both spellings of the focal length are accepted because the SDA presets in
    configs/cameras.json use `focal_length_mm` while the inspection presets (and
    render_config.json's camera block) use `lens_mm`; without the alias an inspection
    preset silently fell through to the HyperScape defaults and built a 580 mm lens.

    The RETURNED FOV is measured back off the camera that was actually built, not copied
    from ffov_across_deg. Those differ - the HyperScape100's focal+pitch give 2.2252 deg
    against a stated 2.22 - and a preset that states no FOV at all has nothing to copy.
    Every pixel-scale calculation downstream should use the returned value.
    """
    d = cam_obj.data
    # Simera Sense HyperScape100 (datasheet): 4096 x 3072, 5.5 um pixels, 580 mm focal,
    # f/6.1 -> 2.22 deg across-track x 1.67 deg along-track, ~1.96 arcsec/px.
    rx = int(cam_cfg.get("resolution_x", 4096))
    ry = int(cam_cfg.get("resolution_y", 3072))
    fovx_cfg = float(cam_cfg.get("ffov_across_deg", 2.22))
    scene = bpy.context.scene
    scene.render.resolution_x = rx
    scene.render.resolution_y = ry
    scene.render.resolution_percentage = 100
    d.sensor_fit = "HORIZONTAL"
    focal = cam_cfg.get("focal_length_mm", cam_cfg.get("lens_mm"))
    pitch_um = cam_cfg.get("pixel_pitch_um")
    sensor_mm = cam_cfg.get("sensor_width_mm")
    if focal is None and pitch_um is None and sensor_mm is None:
        focal, pitch_um = 580.0, 5.5  # bare config with no optics at all -> HyperScape100
    if focal and pitch_um:
        # exact intrinsics straight from the detector: fx = focal / pixel_pitch
        d.lens = float(focal)
        d.sensor_width = rx * float(pitch_um) / 1000.0  # mm
    elif focal and sensor_mm:
        d.lens = float(focal)
        d.sensor_width = float(sensor_mm)
    elif focal:
        d.lens = float(focal)
        d.sensor_width = 2.0 * float(focal) * math.tan(math.radians(fovx_cfg) / 2.0)
    else:
        sw = float(sensor_mm)
        d.sensor_width = sw
        d.lens = 0.5 * sw / math.tan(math.radians(fovx_cfg) / 2.0)
    # clip past everything: the star dome now sits at ~1e9 km (1e8 BU) so the chaser's
    # motion doesn't parallax-shift the stars, plus Sun (~1.5e7 BU) and Moon (~4e4 BU)
    d.clip_start = 1.0e-4
    d.clip_end = float(cam_cfg.get("clip_end_bu", 1.0e9))  # BU; dome ~1e8, Sun ~1.5e7
    # measure the FOV back off the camera we just built; square pixels -> the along-track
    # FOV follows from the aspect ratio
    fovx = math.degrees(2.0 * math.atan(d.sensor_width / (2.0 * d.lens)))
    fovy = 2.0 * math.degrees(math.atan((ry / rx) * math.tan(math.radians(fovx) / 2.0)))
    note = "" if abs(fovx - fovx_cfg) < 1e-3 else f" [config said {fovx_cfg:.3f}]"
    print(f"[ephemeris] sensor {rx}x{ry}  FOV {fovx:.3f}x{fovy:.3f} deg  lens {d.lens:.2f}mm "
          f"sensor {d.sensor_width:.2f}mm ({fovx * 3600.0 / rx:.3f} arcsec/px){note}")
    return fovx


def _aim_camera(cam_obj, target_scene_loc, chaser_quat, mode, boresight="+Z"):
    """Orient the chaser. mode 'look_at' points at target_scene_loc; 'quaternion' uses
    the CSV Chaser_q (wxyz), which is the spacecraft BODY attitude.

    A Blender camera looks down its local -Z, but a spacecraft body quaternion puts the
    sensor boresight on some body axis - +Z for the multi-target CSVs (measured: the
    body +Z sits 0.00 deg off the line to target 1 over every frame). Applying the body
    quaternion raw would therefore aim the camera 180 deg away from the target, so
    correct it by the rotation that carries camera -Z onto the boresight axis."""
    cam_obj.rotation_mode = "QUATERNION"
    if mode == "quaternion":
        q = Quaternion((chaser_quat[0], chaser_quat[1], chaser_quat[2], chaser_quat[3]))
        corr = {
            "+Z": Quaternion(Vector((1.0, 0.0, 0.0)), math.pi),      # -Z -> +Z
            "-Z": Quaternion(),                                       # already aligned
            "+X": Quaternion(Vector((0.0, 1.0, 0.0)), -math.pi / 2),
            "-X": Quaternion(Vector((0.0, 1.0, 0.0)), math.pi / 2),
            "+Y": Quaternion(Vector((1.0, 0.0, 0.0)), math.pi / 2),
            "-Y": Quaternion(Vector((1.0, 0.0, 0.0)), -math.pi / 2),
        }.get(str(boresight).upper(), Quaternion(Vector((1.0, 0.0, 0.0)), math.pi))
        cam_obj.rotation_quaternion = q @ corr
    else:
        look = (Vector(target_scene_loc) - cam_obj.location)
        if look.length < 1e-12:
            return
        cam_obj.rotation_quaternion = look.normalized().to_track_quat("-Z", "Y")


def _project_target(cam_obj, scene, target_scene_loc):
    """Project a world point to pixels via the camera. Returns (u, v, in_front)
    in pixel coords with origin top-left (image convention)."""
    intr = blender_camera_intrinsics(cam_obj, scene)
    fx, fy = intr["fl_x"], intr["fl_y"]
    cx, cy = intr["cx"], intr["cy"]
    # world -> camera (Blender cam looks down -Z, +Y up); flip to +Z forward, +Y down
    cam_T_world = cam_obj.matrix_world.inverted()
    p_cam = cam_T_world @ Vector(target_scene_loc)
    x, y, z = p_cam.x, -p_cam.y, -p_cam.z  # OpenCV-style: +Z forward, +Y down
    if z <= 1e-9:
        return None, None, False
    u = fx * (x / z) + cx
    v = fy * (y / z) + cy
    return u, v, True


def _write_preview(master_path, preview_path, stretch=5000.0):
    """asinh-stretched 8-bit preview of a 16-bit master, so frames are viewable.

    The linear master is near-black to a normal viewer (bright target ~20% of full
    scale, stars ~0.05%); asinh compresses that range so target + faint stars show
    together. The master stays the radiometric data product; this is just for eyes.
    """
    try:
        import cv2
        a = cv2.imread(master_path, cv2.IMREAD_UNCHANGED)
        if a is None:
            return
        a = a.astype(np.float64)
        mx = float(a.max())
        if mx <= 0:
            return
        out = np.arcsinh((a / mx) * stretch) / np.arcsinh(stretch)
        cv2.imwrite(preview_path, np.clip(out * 255.0, 0, 255).astype(np.uint8))
    except Exception as e:
        print(f"[ephemeris] preview failed ({os.path.basename(master_path)}): {e}")


def _quantize_bits(master_path, bits):
    """Quantize a 16-bit PNG master to `bits` levels (e.g. 12-bit ADC), kept in the
    16-bit container. Mirrors the real sensor's quantization without losing the
    asinh-previewable headroom."""
    try:
        import cv2
        a = cv2.imread(master_path, cv2.IMREAD_UNCHANGED)
        if a is None:
            return
        levels = (1 << int(bits)) - 1
        q = np.round(a.astype(np.float64) / 65535.0 * levels) / levels * 65535.0
        cv2.imwrite(master_path, np.clip(q, 0, 65535).astype(np.uint16))
    except Exception as e:
        print(f"[ephemeris] quantize to {bits}-bit failed: {e}")


def _write_linear8(master_path, out_path, vref=65535.0):
    """8-bit, common-LINEAR rescale of the 16-bit master (value/vref*255). Unlike the
    asinh preview this preserves the linear radiance ratio between frames, so brightness
    is honest frame-to-frame, matching a linear scape-to-RGB mapping (no tone curve)."""
    try:
        import cv2
        a = cv2.imread(master_path, cv2.IMREAD_UNCHANGED)
        if a is None:
            return
        cv2.imwrite(out_path, np.clip(a.astype(np.float64) / vref * 255.0, 0, 255).astype(np.uint8))
    except Exception as e:
        print(f"[ephemeris] linear8 failed ({os.path.basename(master_path)}): {e}")


def _add_sensor_noise(master_path, full_well_e, read_noise_e, seed=0):
    """Add physical shot + read noise to the linear 16-bit master in place. Real captures
    are never a clean black void - without this the background is exactly 0, which both is
    unrealistic for training and collapses any percentile stretch. Per pixel the noise sigma
    is sqrt(signal_e + read_noise_e^2) (Poisson shot + Gaussian read), with full scale
    (65535) = full_well_e electrons."""
    try:
        import cv2
        a = cv2.imread(master_path, cv2.IMREAD_UNCHANGED)
        if a is None:
            return
        a = a.astype(np.float64)
        signal_e = a / 65535.0 * float(full_well_e)
        sigma_e = np.sqrt(np.clip(signal_e, 0, None) + float(read_noise_e) ** 2)
        rng = np.random.default_rng(int(seed))
        noisy_e = signal_e + rng.standard_normal(a.shape) * sigma_e
        out = noisy_e / float(full_well_e) * 65535.0
        cv2.imwrite(master_path, np.clip(out, 0, 65535).astype(np.uint16))
    except Exception as e:
        print(f"[ephemeris] sensor noise failed ({os.path.basename(master_path)}): {e}")


def _write_detector(master_path, out_path, pct_lo=85.0, pct_hi=99.9,
                    vmin_override=None, vmax_override=None):
    """Detector-ready 8-bit image: a linear stretch to [0,255], replicated to 3 channels,
    so the frame looks like what the detection model is trained/run on. The black point
    sits near the top of the noise floor (default 85th pct) so the sky reads dark with
    bright target/streaks on it - the right look for a sparse star field, unlike a low (2nd
    pct) black point which washes the amplified noise to mid-gray.

    The noisy detector frame derives vmin/vmax from its own percentiles. The clean GT
    frame (detector_clean) must instead be driven with explicit overrides: vmin=0 (true
    black, no noise floor) and vmax = the NOISY frame's white point, so it shows the same
    sources as detector/. Deriving the clean frame's own percentiles would land on the
    saturated target and crush the faint streaked stars to black (and a fully noiseless
    frame is >98% black, which would stretch to all-zero).

    Returns (vmin, vmax) actually used, or None on failure."""
    try:
        import cv2
        a = cv2.imread(master_path, cv2.IMREAD_UNCHANGED)
        if a is None:
            return None
        g = a.astype(np.float64)
        g = g.mean(2) if g.ndim == 3 else g
        vmin = float(vmin_override) if vmin_override is not None else float(np.percentile(g, pct_lo))
        vmax = float(vmax_override) if vmax_override is not None else float(np.percentile(g, pct_hi))
        if vmax <= vmin:
            # Sparse frame with no usable percentile spread (e.g. a clean frame written
            # without overrides): fall back to the signal pixels so it is not all-zero.
            sig = g[g > vmin]
            if sig.size:
                vmax = float(np.percentile(sig, pct_hi))
                if vmax <= vmin:
                    vmax = float(sig.max())
        if vmax <= vmin:
            out = np.zeros(g.shape, np.uint8)
        else:
            out = np.clip((g - vmin) / (vmax - vmin) * 255.0, 0, 255).astype(np.uint8)
        cv2.imwrite(out_path, np.stack([out, out, out], axis=2))
        return vmin, vmax
    except Exception as e:
        print(f"[ephemeris] detector image failed ({os.path.basename(master_path)}): {e}")
        return None


def _streak_kernel(length_px, angle_rad):
    """Normalized directional line kernel for motion blur."""
    L = max(int(round(length_px)), 1)
    k = np.zeros((L, L), np.float32)
    c = (L - 1) / 2.0
    for t in np.linspace(0, L - 1, L * 4):
        x = int(round(c + (t - c) * math.cos(angle_rad)))
        y = int(round(c + (t - c) * math.sin(angle_rad)))
        if 0 <= x < L and 0 <= y < L:
            k[y, x] = 1.0
    s = k.sum()
    return (k / s) if s > 0 else None


def _streak_vector(cam, los_a, los_b, dt, fx):
    """Apparent star-field drift (px/s) and image-space angle while the camera tracks the
    target: as the line of sight slews from los_a to los_b over dt, an inertial star near
    boresight sweeps across the focal plane at this rate. The tracked target stays fixed."""
    from mathutils import Vector
    Rw2c = cam.matrix_world.to_3x3().inverted()

    def proj(v):
        vc = Rw2c @ v
        z = -vc.z
        return Vector((fx * vc.x / z, fx * (-vc.y) / z)) if z > 1e-9 else None

    a = Vector((los_a[0], los_a[1], los_a[2])).normalized()
    b = Vector((los_b[0], los_b[1], los_b[2])).normalized()
    axis = a.cross(b)
    if axis.length < 1e-12 or dt <= 0:
        return 0.0, 0.0
    axis.normalize()
    ang = math.acos(max(-1.0, min(1.0, a.dot(b))))
    base = (cam.matrix_world.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()  # boresight, world
    t = -ang  # rotate a boresight star backward by one LOS step (Rodrigues)
    rb = base * math.cos(t) + axis.cross(base) * math.sin(t) + axis * axis.dot(base) * (1 - math.cos(t))
    p0, p1 = proj(base), proj(rb)
    if p0 is None or p1 is None:
        return 0.0, 0.0
    drift = p1 - p0
    return drift.length / dt, math.atan2(drift.y, drift.x)


def _gaia_cone_for_sequence(d, fovx_deg, fovy_deg, stars_cfg, extra_margin_deg=0.0):
    """Compute the inertial sky cone that covers the camera boresight over the whole CSV
    sequence (plus the FOV and a margin) and fetch/cache the Gaia stars in it. The boresight
    tracks the target, so the cone center is the mean line of sight and the radius spans the
    boresight sweep + half the field diagonal. Returns the cached CSV path, or None."""
    from utils import fetch_gaia_cone
    los = d["target_pos_km"] - d["chaser_pos_km"]
    los = los / np.linalg.norm(los, axis=1, keepdims=True)
    center = los.mean(axis=0)
    center = center / np.linalg.norm(center)
    ra_deg = math.degrees(math.atan2(center[1], center[0])) % 360.0
    dec_deg = math.degrees(math.asin(max(-1.0, min(1.0, center[2]))))
    sweep_deg = math.degrees(np.arccos(np.clip(los @ center, -1.0, 1.0)).max())
    fov_half_diag = 0.5 * math.hypot(float(fovx_deg), float(fovy_deg))
    # extra_margin_deg covers a boresight that is deliberately mis-pointed (pointing error),
    # so the cone still contains the field the camera actually sees
    radius_deg = (sweep_deg + fov_half_diag + float(extra_margin_deg)
                  + float(stars_cfg.get("gaia_radius_margin_deg", 0.5)))
    # An RPO trajectory that loops around the target swings the line of sight through most
    # of the sky, and a "cone" wider than a hemisphere is not a cone - the TAP query would
    # be nonsense (and gets rejected). Fall straight through to the all-sky Hipparcos
    # catalog instead of burning a network round trip to find that out.
    if radius_deg > 90.0:
        print(f"[ephemeris] boresight sweeps {sweep_deg:.1f} deg over the sequence "
              f"(cone r={radius_deg:.1f} deg > 90) - skipping the Gaia cone, using all-sky Hipparcos")
        return None
    csv = fetch_gaia_cone(ra_deg, dec_deg, radius_deg,
                          float(stars_cfg.get("mag_limit", STAR_MAG_LIMIT)),
                          stars_cfg.get("gaia_cache_dir"))
    print(f"[ephemeris] gaia cone RA={ra_deg:.2f} Dec={dec_deg:.2f} r={radius_deg:.2f}deg "
          f"-> {'ready' if csv else 'unavailable, using Hipparcos'}")
    return csv


def _render_iss_only(scene, cam, rso_meshes, out_path):
    """Quick sun-lit render of only the target (black bg) at the current pose - used as the
    sharp-target footprint when compositing the streaked star/Earth field."""
    rso_set = {o.name for o in rso_meshes}
    hide_stash, samp = {}, scene.cycles.samples
    for o in bpy.data.objects:
        if o.type == "MESH" and o.name not in rso_set:
            hide_stash[o.name] = o.hide_render
            o.hide_render = True
    trans, path = scene.render.film_transparent, scene.render.filepath
    cmode = scene.render.image_settings.color_mode
    try:
        # transparent bg + RGBA so the alpha channel is the target's exact silhouette,
        # which masks the full body (incl. dark structure) regardless of brightness
        scene.render.film_transparent = True
        scene.render.image_settings.color_mode = "RGBA"
        scene.cycles.samples = min(samp, 16)
        scene.render.filepath = out_path
        bpy.ops.render.render(write_still=True)
    finally:
        scene.render.film_transparent, scene.render.filepath = trans, path
        scene.render.image_settings.color_mode = cmode
        scene.cycles.samples = samp
        for name, hr in hide_stash.items():
            o = bpy.data.objects.get(name)
            if o:
                o.hide_render = hr


def _apply_streak(master_path, iss_path, length_px, angle_rad,
                  target_len_px=0.0, target_angle_rad=0.0):
    """Directional-blur the star+Earth field by the camera slew while keeping the tracked
    target sharp. Operates on the linear 16-bit master in place (before bit-depth quantize).

    target_len_px smears the target too, by its own (shorter) kernel: perfect tracking
    holds the target still on the detector, but a pointing error that is *moving* during
    the exposure drags it as well. Both kernels are normalized, so total flux is
    conserved and the smeared target correctly spreads past its sharp silhouette."""
    try:
        import cv2
        full = cv2.imread(master_path, cv2.IMREAD_UNCHANGED)
        iss = cv2.imread(iss_path, cv2.IMREAD_UNCHANGED)
        k = _streak_kernel(length_px, angle_rad)
        kt = _streak_kernel(target_len_px, target_angle_rad) if target_len_px >= 1.0 else None
        if full is None or iss is None or k is None:
            return False
        full = full.astype(np.float32)
        # target footprint from the silhouette: alpha channel if present (covers the whole
        # body incl. dark parts), else fall back to a brightness threshold
        if iss.ndim == 3 and iss.shape[2] == 4:
            m = iss[..., 3] > 0
        else:
            issg = iss.astype(np.float32)
            m = (issg if issg.ndim == 2 else issg[..., :3].max(2)) > 1.0
        m = cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0  # catch AA edges
        mm = np.repeat(m[..., None], full.shape[2], 2) if full.ndim == 3 else m
        target = np.where(mm, full, 0)
        if kt is not None:
            target = cv2.filter2D(target, -1, kt)
        out = cv2.filter2D(np.where(mm, 0, full), -1, k) + target
        cv2.imwrite(master_path, np.clip(out, 0, 65535).astype(np.uint16))
        return True
    except Exception as e:
        print(f"[ephemeris] streak failed ({os.path.basename(master_path)}): {e}")
        return False


def _whole_bbox_from_silhouette(iss_path):
    """Tight whole-target bbox [x, y, w, h] in px from the alpha silhouette of the
    target-only render, or None when the target is off-frame."""
    try:
        import cv2
        a = cv2.imread(iss_path, cv2.IMREAD_UNCHANGED)
        if a is None:
            return None
        if a.ndim == 3 and a.shape[2] == 4:
            sil = a[..., 3]
        else:
            sil = a if a.ndim == 2 else a[..., :3].max(2)
        ys, xs = np.where(sil > 0)
        if xs.size == 0:
            return None
        x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
        return [x0, y0, x1 - x0 + 1, y1 - y0 + 1]
    except Exception as e:
        print(f"[ephemeris] bbox failed: {e}")
        return None


def _grow_bbox(bbox, dx_px, dy_px, img_w, img_h):
    """Expand [x, y, w, h] by a motion smear of (dx, dy) px, keeping the center fixed
    (the blur kernel is centered on the sharp position) and clipping to the frame."""
    x, y, w, h = bbox
    x0 = max(0.0, x - dx_px / 2.0)
    y0 = max(0.0, y - dy_px / 2.0)
    x1 = min(float(img_w), x + w + dx_px / 2.0)
    y1 = min(float(img_h), y + h + dy_px / 2.0)
    return [x0, y0, max(0.0, x1 - x0), max(0.0, y1 - y0)]


def _write_yolo_boxes(label_path, boxes, img_w, img_h):
    """Write one YOLO line per target: 'class cx cy w h', normalized, class = target
    index. Targets with no box (off-frame or fully occluded) are simply omitted, so an
    empty file means nothing was visible that frame."""
    lines = []
    for cls, bbox in boxes:
        if bbox is None:
            continue
        x, y, w, h = bbox
        lines.append(f"{cls} {(x + w / 2.0) / img_w:.6f} {(y + h / 2.0) / img_h:.6f} "
                     f"{w / img_w:.6f} {h / img_h:.6f}")
    with open(label_path, "w") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))


def _write_yolo_box(label_path, bbox, img_w, img_h, cls=0):
    """Write a single whole-object YOLO line (class cx cy w h, normalized); empty if no box."""
    if bbox is None:
        open(label_path, "w").close()
        return
    x, y, w, h = bbox
    with open(label_path, "w") as f:
        f.write(f"{cls} {(x + w / 2.0) / img_w:.6f} {(y + h / 2.0) / img_h:.6f} "
                f"{w / img_w:.6f} {h / img_h:.6f}\n")


def _rendered_magnitude(iss_path, full_well_e, zero_point, exposure_s):
    """Apparent magnitude measured from the target's rendered (sun-lit, noise-free)
    silhouette, so the GT matches the pixels rather than a Lambertian-sphere approximation.
    Integrated signal_e = sum(DN)/65535 * full_well_e (65535 = full well), and
    signal_e = zero_point * 10^(-0.4 mag) * exposure_s, so the magnitude is
    exposure-independent. Returns (magnitude, saturated); a saturated (clipped) target is
    under-measured, so its true magnitude is brighter than reported."""
    try:
        import cv2
        a = cv2.imread(iss_path, cv2.IMREAD_UNCHANGED)
        if a is None or exposure_s <= 0 or zero_point <= 0:
            return None, False
        a = a.astype(np.float64)
        if a.ndim == 3 and a.shape[2] == 4:
            sig = a[..., :3].mean(2) * (a[..., 3] > 0)
            peak = a[..., :3].max()
        else:
            sig = a if a.ndim == 2 else a[..., :3].mean(2)
            peak = sig.max()
        total_dn = float(sig.sum())
        if total_dn <= 0:
            return None, False
        signal_e = total_dn / 65535.0 * float(full_well_e)
        mag = -2.5 * math.log10(signal_e / (float(zero_point) * float(exposure_s)))
        return mag, bool(peak >= 0.99 * 65535)
    except Exception as e:
        print(f"[ephemeris] rendered magnitude failed: {e}")
        return None, False


def _phase_angle_deg(target_eci, chaser_eci, sun_eci):
    """Sun-target-observer phase angle (deg): 0 = fully lit, 180 = backlit."""
    to_sun = sun_eci - target_eci
    to_obs = chaser_eci - target_eci
    c = float(np.dot(to_sun, to_obs) / (np.linalg.norm(to_sun) * np.linalg.norm(to_obs) + 1e-30))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def _apparent_magnitude(range_km, phase_deg, albedo, cross_section_m2):
    """Physical apparent magnitude of a sunlit diffuse target.

    m = m_sun - 2.5 log10( albedo * A * Phi(alpha) / (pi * d^2) ), with a Lambertian
    sphere phase function Phi. Reproduces the ISS's known ~ -4 mag at a 400 km zenith
    pass; gives ~ +1 at SDA range. Range/phase falloff is reproduced by the render
    itself, so this just sets the absolute scale + is exported as GT.
    """
    d = range_km * 1000.0
    a = math.radians(phase_deg)
    phi = (math.sin(a) + (math.pi - a) * math.cos(a)) / math.pi
    flux_ratio = albedo * cross_section_m2 * max(phi, 1e-6) / (math.pi * d * d)
    return M_SUN_APPARENT - 2.5 * math.log10(flux_ratio)


def render_from_csv(cfg):
    """Render one chaser frame per CSV row. The world is already built by
    scene_setup.main(); this drives placement + render + GT export."""
    csv_path = cfg.get("ephemeris_csv")
    if not csv_path or not os.path.exists(csv_path):
        raise FileNotFoundError(f"ephemeris_csv not found: {csv_path}")
    d = mission_csv.load_mission_csv(csv_path)
    n = d["n"]
    print(f"[ephemeris] {os.path.basename(csv_path)}: {n} frames")

    scene = bpy.context.scene
    # camera preset (configs/cameras.json) or inline sda_sensor block; either way the
    # inspection "camera" config can't shadow it
    cam_cfg = _load_camera_preset(cfg)
    # tame Cycles fireflies (bright specks that read as fake stars on the black scene):
    # clamp indirect samples and don't denoise, so real point-stars survive untouched
    try:
        scene.cycles.sample_clamp_indirect = float(cfg.get("firefly_clamp_indirect", 10.0))
        # denoiser stalls on the huge-bounds star dome (~1e8 BU) and would erase faint
        # point-stars anyway, so leave it off for SDA
        scene.cycles.use_denoising = bool(cfg.get("use_denoising", False))
        if cfg.get("cycles_samples"):
            scene.cycles.samples = int(cfg["cycles_samples"])
    except Exception as e:
        print(f"[ephemeris] firefly clamp setup skipped: {e}")

    # Exposure-driven photometry: brightness of stars AND ISS share one physical scale
    # set by exposure_s + the derived zero-point (configs/cameras.json photometry block).
    # render_k_star / render_k_sun are the render-response calibration (emission and sun
    # energy per second of exposure); emission_at_ref = k_star*exposure, sun = k_sun*exposure.
    phot = cam_cfg.get("photometry", {}) or {}
    exposure_s = float(cam_cfg.get("exposure_s", 0.0) or 0.0)
    k_star = float(phot.get("render_k_star", 0.0) or 0.0)
    k_sun = float(phot.get("render_k_sun", 0.0) or 0.0)
    exp_emission = (k_star * exposure_s) if (k_star > 0 and exposure_s > 0) else None
    exp_sun = (k_sun * exposure_s) if (k_sun > 0 and exposure_s > 0) else None
    # explicit overrides for calibration runs (set known emission/sun, measure response)
    sun_energy = float(cfg["sun_energy"]) if cfg.get("sun_energy") is not None else exp_sun
    # linear (radiometric) master when photometry is active, so DN is proportional to flux
    linear_master = bool(cfg.get("output_linear", exp_emission is not None or cfg.get("sun_energy") is not None))
    if exp_emission is not None:
        print(f"[ephemeris] exposure {exposure_s*1000:.2f} ms -> emission_at_ref={exp_emission:.4g}, sun_energy={sun_energy}")

    # Motion-blur streak: while the chaser slews to track the target, the inertial star
    # (and Earth) field smears by slew_rate*exposure_s; the tracked target stays sharp.
    # Length is computed per frame from the LOS rate, so it's automatic once exposure_s set.
    streak_cfg = (cfg.get("streak") or cam_cfg.get("streak") or {})
    streak_on = bool(streak_cfg.get("enabled", False))
    streak_min_px = float(streak_cfg.get("min_px", 2.0))
    if streak_on:
        print(f"[ephemeris] streak ON (exposure {exposure_s*1000:.1f} ms; min {streak_min_px:.0f}px)")

    cam_name = cfg.get("chaser_name", "Chaser Cam")
    cam = bpy.data.objects.get(cam_name)
    if cam is None:
        raise RuntimeError(f"chaser camera '{cam_name}' not found (scene_setup must run first)")
    # effective optics, measured off the camera that was actually built - use these and
    # never cam_cfg["ffov_across_deg"], which is a nominal value that can disagree with
    # the focal/pitch the camera was built from (or be absent entirely)
    fovx_deg = _set_sda_sensor(cam, cam_cfg)
    _cam_intr = blender_camera_intrinsics(cam, scene)
    fovy_deg = math.degrees(float(_cam_intr["camera_angle_y"]))
    fx_px = float(_cam_intr["fl_x"])
    _deg_per_px = fovx_deg / max(1, int(_cam_intr["w"]))

    # Pointing error: the chaser never tracks perfectly. The boresight drifts at a constant
    # rate and reverses at +/-amplitude (attitude-control deadband limit cycle), so the
    # target wanders off boresight instead of sitting pinned to the principal point - which
    # is what a detector trained on these frames has to cope with. Two effects, both fed
    # from the same wave: a per-frame mis-point (always applied) and, because the boresight
    # is *moving* during the exposure, an extra smear on top of the tracking streak (only
    # when streak is on, so pristine reference frames stay instantaneous).
    pointing = PointingError.from_config(cfg, cam_cfg)
    if pointing:
        print(f"[ephemeris] pointing error ON: {pointing.describe(_deg_per_px)}")
    # scene_setup built the star dome sized for the inspection camera's wide FOV; the
    # star prototype angular size (PSF) is camera-dependent, so rebuild against the now
    # narrow SDA sensor or every star renders as a huge faint disk instead of a point.
    if bool(cfg.get("enable_stars", False)):
        try:
            from import_objects import setup_star_dome_in_scene
            # scene_setup already built a dome using the pre-preset camera fx (oversized
            # ~18px star protos); remove it so only the SDA-sized rebuild remains
            for obj in list(bpy.data.objects):
                if obj.name.startswith(("StarDome", "StarProto")):
                    bpy.data.objects.remove(obj, do_unlink=True)
            stars_cfg = cfg.get("stars", {}) if isinstance(cfg.get("stars"), dict) else {}
            # provision the Gaia cone automatically for this trajectory's pointing (cached,
            # so it's portable to a fresh machine without hand-placed catalog CSVs). An
            # explicit stars.gaia_csv overrides; if the fetch fails we fall back to Hipparcos.
            gaia_csv = stars_cfg.get("gaia_csv")
            if gaia_csv is None and str(stars_cfg.get("catalog", "")).lower() == "gaia":
                gaia_csv = _gaia_cone_for_sequence(
                    d, fovx_deg, fovy_deg, stars_cfg,
                    extra_margin_deg=pointing.amplitude_deg if pointing else 0.0)
            setup_star_dome_in_scene(
                mag_limit=float(stars_cfg.get("mag_limit", STAR_MAG_LIMIT)),
                # far enough (~1e9 km) that the chaser's orbital motion doesn't shift the
                # stars: parallax = baseline/radius < ~0.3px even at the max range
                radius_km=float(stars_cfg.get("radius_km", 1_000_000_000)),
                brightness_mode="magnitude",
                mag_ref=float(stars_cfg.get("mag_ref", 0.0)),
                # emission_at_ref sets star brightness (final value comes from the real
                # sensor exposure/sensitivity); keep it below the 12-bit ceiling so stars
                # don't saturate, since a saturated proto blooms its apparent size.
                emission_at_ref=float(exp_emission if exp_emission is not None else stars_cfg.get("emission_at_ref", 10.0)),
                mag_quant=float(stars_cfg.get("mag_quant", 0.1)),
                # small PSF proto so stars stay sharp (~2-3px) instead of fat blobs
                psf_target_px=float(stars_cfg.get("psf_target_px", 0.5)),
                catalog_out_path=stars_cfg.get("catalog_out_path"),
                gaia_csv=gaia_csv,
                camera=cam,
            )
            print("[ephemeris] rebuilt star dome PSF for the SDA sensor")
        except Exception as e:
            print(f"[ephemeris] star dome rebuild failed: {e}")

    rso_name = cfg.get("RSO_name") or cfg.get("RSO") or cfg.get("satellite")
    rso = bpy.data.objects.get(rso_name) if rso_name else None
    if rso is None:
        # scene_setup parents the imported RSO under a root empty named for the satellite;
        # fall back to the first top-level non-helper object
        rso = next((o for o in bpy.data.objects
                    if o.parent is None and o.type in ("EMPTY", "MESH")
                    and o not in (cam,) and not o.name.startswith(("Earth", "Moon", "clouds",
                                                                    "SunLight", "StarDome"))), None)
    earth = bpy.data.objects.get("Earth")
    moon = bpy.data.objects.get("Moon")
    sun_light = bpy.data.objects.get("SunLight")

    cam_mode = str(cfg.get("chaser_camera_mode", "look_at")).lower().strip()
    # which body axis the CSV quaternion puts the sensor boresight on (quaternion mode only)
    cam_boresight = str(cfg.get("chaser_boresight_axis", "+Z")).upper().strip()
    if cam_mode == "quaternion":
        print(f"[ephemeris] pointing from the CSV chaser quaternion, boresight = body {cam_boresight}")
    albedo = float(cfg.get("target_albedo", 0.2))
    # the target's own size (largest catalog dimension) unless given; this used to default
    # to the ISS's 109 m span for every target, which skewed target_size_px and the
    # apparent magnitude in mission_meta.json for anything else
    body_m = cfg.get("target_size_m")
    if body_m is None:
        from import_objects import (get_satellite_dimensions, _canon_sat_name, SATELLITE_SIZES_M,
                                    SATELLITE_SIZES_EXTENDED_M)
        key = _canon_sat_name(rso_name) if rso_name else None
        if key not in SATELLITE_SIZES_EXTENDED_M and key not in SATELLITE_SIZES_M:
            raise ValueError(f"[ephemeris] {rso_name!r} is not in CAD/Sat_Dimensions.json: set "
                             f"target_size_m (and target_cross_section_m2) in the config")
        body_m = max(get_satellite_dimensions(rso_name, extended=True))
    body_m = float(body_m)
    # effective reflecting cross-section; default ~ (0.18 * span^2) for a sparse
    # truss/array structure, override with target_cross_section_m2 for accuracy
    cross_section_m2 = float(cfg.get("target_cross_section_m2", 0.18 * body_m * body_m))
    out_dir = cfg.get("output_path") or cfg.get("output_dir") or "./csv_output"
    rgb_dir = os.path.join(out_dir, "chaser")
    os.makedirs(rgb_dir, exist_ok=True)
    write_preview = bool(cfg.get("write_preview", True))
    preview_dir = os.path.join(out_dir, "previews")
    if write_preview:
        os.makedirs(preview_dir, exist_ok=True)
    write_linear8 = bool(cfg.get("write_linear8", True))
    linear_dir = os.path.join(out_dir, "chaser_linear")
    if write_linear8:
        os.makedirs(linear_dir, exist_ok=True)
    # whole-target YOLO bounding boxes (one box per frame, from the target silhouette)
    write_bbox = bool(cfg.get("whole_object_bbox", False))
    bbox_dir = os.path.join(out_dir, "labels")
    if write_bbox:
        os.makedirs(bbox_dir, exist_ok=True)
    # realistic sensor noise (so the frame isn't a clean black void) + detector-ready output
    add_noise = bool(cfg.get("sensor_noise", True))
    write_detector = bool(cfg.get("write_detector", True))
    detector_dir = os.path.join(out_dir, "detector")
    if write_detector:
        os.makedirs(detector_dir, exist_ok=True)
    # optionally also emit a noise-free pair (same render, so no extra render cost)
    emit_clean = bool(cfg.get("emit_clean", False)) and add_noise
    clean_dir = os.path.join(out_dir, "chaser_clean")
    det_clean_dir = os.path.join(out_dir, "detector_clean")
    if emit_clean:
        os.makedirs(clean_dir, exist_ok=True)
        if write_detector:
            os.makedirs(det_clean_dir, exist_ok=True)
    _full_well_e = float(phot.get("full_well_e", 13500))
    _read_noise_e = float(phot.get("read_noise_e", 13))
    _zero_point = float(phot.get("zero_point_e_per_s_mag0", 0.0) or 0.0)
    _det_pct = cfg.get("detector_stretch_pct", [85.0, 99.9])  # [black, white] percentiles

    # optional DTE labeling pass (component masks -> COCO/YOLO), exactly like the
    # inspection pipeline; needs the segmented RSO (named component meshes, which the
    # rebuilt textured segmented model has) + labels_<RSO>.json. Compose with render_masks.
    do_labeling = bool(cfg.get("render_masks", False))
    label_cfg = (cfg.get("labeling") or {}).get("dte", cfg.get("labeling") or {})
    label_mats, labels_path, mask_dir = {}, None, None
    rso_meshes = [o for o in (([rso] + list(rso.children_recursive)) if rso else []) if o.type == "MESH"]

    # ---------------------------------------------------------------- multi-target
    # A multi-target CSV appends more Target_<id>_* blocks. The scene only has the one
    # imported RSO, so duplicate it (linked mesh data - the copies share geometry and
    # materials, so N targets cost almost nothing in memory) and drive each from its own
    # columns. Target 0 stays at the origin exactly as in the single-target case, and the
    # rest are placed relative to it, so nothing changes for a one-target run.
    csv_targets = d.get("targets") or [{"id": None, "pos_km": d["target_pos_km"],
                                        "quat": d["target_quat"]}]
    targets = []
    for ti, spec in enumerate(csv_targets):
        if ti == 0:
            obj, meshes = rso, rso_meshes
        elif rso is not None:
            # NOTE: the mesh data must be COPIED, not linked. Materials live on the mesh
            # datablock, so linked copies would share one material slot and the second
            # target's mask palette would overwrite the first's.
            obj = rso.copy()
            if rso.data is not None:
                obj.data = rso.data.copy()
            bpy.context.collection.objects.link(obj)
            for ch in rso.children_recursive:
                c = ch.copy()
                if ch.data is not None:
                    c.data = ch.data.copy()
                bpy.context.collection.objects.link(c)
                c.parent = obj if ch.parent is rso else None
                c.matrix_parent_inverse = ch.matrix_parent_inverse.copy()
            meshes = [o for o in ([obj] + list(obj.children_recursive)) if o.type == "MESH"]
            print(f"[ephemeris] duplicated RSO for target {ti} (id {spec.get('id')}): "
                  f"{len(meshes)} meshes, copied data")
        else:
            obj, meshes = None, []
        targets.append({"idx": ti, "id": spec.get("id"), "obj": obj, "meshes": meshes,
                        "pos_km": spec["pos_km"], "quat": spec["quat"],
                        "name": (f"{rso_name}_{spec['id']}" if spec.get("id") else rso_name)})
    n_targets = len(targets)
    if n_targets > 1:
        print(f"[ephemeris] {n_targets} targets: "
              + ", ".join(f"{t['idx']}={t['name']}" for t in targets))
    if do_labeling and rso_meshes:
        import labeling_pass as _lp
        labels_path = _lp.resolve_labels_json(label_cfg, rso_name, cfg.get("project_root"))
        if labels_path:
            _base_items = _lp.load_label_map(labels_path)
            if n_targets > 1:
                # each target gets its own palette and id-suffixed class names, so two
                # copies of the same model are separable in the mask
                _per, _combined = _lp.multi_target_label_map(
                    _base_items, [t["id"] for t in targets], _lp.load_label_meta(labels_path))
                for t, items in zip(targets, _per):
                    t["label_mats"] = _lp.build_label_materials(items)
                label_mats = targets[0]["label_mats"]
                # masks_to_coco needs a labels json covering every colour we emit
                from pathlib import Path as _Path
                os.makedirs(out_dir, exist_ok=True)
                labels_path = _Path(out_dir) / "labels_multitarget.json"
                with open(labels_path, "w") as _lf:
                    json.dump(_combined, _lf, indent=2)
                print(f"[ephemeris] multi-target labels: {len(_combined)} classes -> "
                      f"{labels_path.name}")
            else:
                label_mats = _lp.build_label_materials(_base_items)
                targets[0]["label_mats"] = label_mats
            mask_dir = os.path.join(out_dir, "masks")
            os.makedirs(mask_dir, exist_ok=True)
            print(f"[ephemeris] labeling on: {len(label_mats)} components ({labels_path.name})")
        else:
            do_labeling = False
            print("[ephemeris] render_masks set but labels json not found; skipping labeling")
    elif do_labeling:
        do_labeling = False
        print("[ephemeris] render_masks set but RSO has no component meshes; skipping labeling")

    # frame_step subsamples the CSV to a coarser output cadence (e.g. 0.2 fps from a 1 Hz
    # ephemeris) while the streak slew is still measured between native-resolution rows, so
    # motion blur stays accurate. Output frames are renumbered 1..n_out contiguously.
    step = max(1, int(cfg.get("frame_step", 1)))
    selected = list(range(0, n, step))
    n_out = len(selected)
    scene.frame_start = 1
    scene.frame_end = n_out
    # we place + render each frame in-loop, so drop any stale keyframes that would
    # otherwise override the direct transforms at frame_set
    for obj in (rso, earth, moon, sun_light, cam):
        if obj is not None:
            obj.animation_data_clear()

    out_bits = int(cfg.get("output_bit_depth", cam_cfg.get("bit_depth", 12)))

    # ------------------------------------------------------------------ resume
    # A CSV run is often thousands of frames and hours long, so a crash, a kill, or a
    # bad flag shouldn't mean starting from frame 1. Each finished frame appends its
    # meta + pose to a jsonl sidecar; on restart those are replayed verbatim (NOT
    # recomputed - the silhouette-derived bbox and rendered magnitude can't be
    # recovered without re-rendering) and the frame is skipped if its image is still
    # on disk. The sidecar is deleted once the run completes.
    #
    # Guarded by a fingerprint of everything that changes what a frame looks like. An
    # existing frame_0001.png proves nothing on its own - it could be from a different
    # resolution, camera or bias setting, and silently reusing it would splice two
    # datasets together.
    resume = bool(cfg.get("resume", True))
    partial_path = os.path.join(out_dir, "_partial_frames.jsonl")
    fingerprint = {
        "csv": os.path.basename(csv_path), "frame_step": step, "n_out": n_out,
        "resolution": [int(scene.render.resolution_x), int(scene.render.resolution_y)],
        "fovx_deg": round(fovx_deg, 6), "bit_depth": out_bits,
        "camera_mode": cam_mode, "pointing_error": pointing.as_dict(),
        "streak": streak_on, "sensor_noise": add_noise, "emit_clean": emit_clean,
    }
    done = {}
    if resume and os.path.exists(partial_path):
        try:
            with open(partial_path) as _pf:
                head = json.loads(_pf.readline() or "{}")
                if head.get("fingerprint") == fingerprint:
                    for line in _pf:
                        try:
                            rec = json.loads(line)
                        except ValueError:
                            break  # truncated final line from a hard kill; stop here
                        done[rec["meta"]["frame"]] = rec
                    print(f"[ephemeris] resume: {len(done)} frames already done, skipping those")
                else:
                    diff = [k for k in fingerprint
                            if head.get("fingerprint", {}).get(k) != fingerprint[k]]
                    print(f"[ephemeris] resume: settings changed ({', '.join(diff)}) - "
                          f"ignoring {os.path.basename(partial_path)} and re-rendering everything")
        except Exception as e:
            print(f"[ephemeris] resume: could not read {os.path.basename(partial_path)} ({e}); "
                  f"re-rendering everything")
            done = {}
    if not done:
        with open(partial_path, "w") as _pf:
            _pf.write(json.dumps({"fingerprint": fingerprint}) + "\n")

    # True output cadence, for the COCO video metadata. Derived from the CSV timestamps
    # and frame_step rather than cfg["framerate"] - that key is the ANALYTIC orbit
    # generator's simulation rate and means nothing here, where the cadence is whatever
    # the ephemeris rows say. Subsampling a 10 s CSV by 2 gives 0.05 fps, so this is
    # normally well below 1 and has to stay a float.
    if len(selected) >= 2:
        _dts = [abs((d["time"][selected[k + 1]] - d["time"][selected[k]]).total_seconds())
                for k in range(len(selected) - 1)]
        _dts = [x for x in _dts if x > 0]
        _dt_out = sorted(_dts)[len(_dts) // 2] if _dts else 0.0
        out_fps = (1.0 / _dt_out) if _dt_out > 0 else float(cfg.get("framerate") or 1)
    else:
        out_fps = float(cfg.get("framerate") or 1)
    print(f"[ephemeris] output cadence {1.0/out_fps:.1f} s/frame = {out_fps:.6g} fps "
          f"(recorded in the COCO video metadata)")

    meta = []
    poses = []
    for out_idx, i in enumerate(selected):
        frame = out_idx + 1
        # replay a frame we already rendered, as long as its image is still there
        _prev = done.get(frame)
        if _prev is not None and os.path.exists(os.path.join(out_dir, "chaser", f"frame_{frame:04d}.png")):
            meta.append(_prev["meta"])
            poses.append((_prev["pose"][0], _prev["pose"][1]))
            if frame % 100 == 0:
                print(f"[ephemeris] frame {frame}/{n_out} already done, skipping")
            continue
        scene.frame_set(frame)
        tp = d["target_pos_km"][i]
        cp = d["chaser_pos_km"][i]
        sp = d["sun_pos_km"][i]
        mp = d["moon_pos_km"][i]

        # targets: index 0 sits at the origin (as in the single-target case) and any
        # others are placed relative to it, all with their own CSV attitude
        for t in targets:
            if t["obj"] is None:
                continue
            rel = t["pos_km"][i] - tp
            t["obj"].location = Vector(to_scene_units_km(rel))
            t["obj"].rotation_mode = "QUATERNION"
            q = t["quat"][i]
            t["obj"].rotation_quaternion = Quaternion((q[0], q[1], q[2], q[3]))

        # Earth / Moon placed relative to the target
        if earth is not None:
            earth.location = Vector(to_scene_units_km(-tp))
            # Orient Earth to the epoch via GMST so the terminator falls on the correct
            # geography. The CSV positions are inertial (ECI); without this spin the
            # Earth texture stays at an arbitrary longitude. clouds and Atmo are
            # children of Earth and turn with it.
            from utils import earth_rotation_quaternion
            earth.rotation_mode = "QUATERNION"
            earth.rotation_quaternion = earth_rotation_quaternion(d["time"][i])
        if moon is not None:
            moon.location = Vector(to_scene_units_km(mp - tp))
            # IAU orientation at the row's time (it used to keep the setup orientation)
            from moon_orientation import body_to_scene_quaternion
            from utils import _skyfield_time
            moon.rotation_mode = "QUATERNION"
            moon.rotation_quaternion = body_to_scene_quaternion(_skyfield_time(d["time"][i]))

        # Sun: light direction + Hapke shader sun direction
        if sun_light is not None:
            sun_dir = Vector((sp - tp)); sun_dir.normalize()
            sun_light.rotation_mode = "QUATERNION"
            sun_light.rotation_quaternion = (-sun_dir).to_track_quat("-Z", "Y")
            if sun_energy is not None:
                sun_light.data.energy = float(sun_energy)
        try:
            from animation_core import update_hapke_sun_direction
            update_hapke_sun_direction(frame, sp, tp)
        except Exception as e:
            if i == 0:
                print(f"[ephemeris] hapke sun update unavailable: {e}")

        # chaser camera
        cam.location = Vector(to_scene_units_km(cp - tp))
        # with several targets the chaser tracks their centre of mass, not target 0
        if n_targets > 1:
            _aim = Vector((0.0, 0.0, 0.0))
            for t in targets:
                _aim += Vector(to_scene_units_km(t["pos_km"][i] - tp))
            _aim /= float(n_targets)
        else:
            _aim = (0, 0, 0)
        _aim_camera(cam, _aim, d["chaser_quat"][i], cam_mode, boresight=cam_boresight)
        # pointing error, driven by elapsed mission time (not frame index) so the drift is
        # the same physical wave whatever cadence frame_step picks
        pe = pointing.apply(cam, (d["time"][i] - d["time"][0]).total_seconds())
        bpy.context.view_layer.update()

        # Always render a 16-bit PNG container (scene_setup/star setup resets it to 8),
        # then quantize down to the sensor's real ADC depth in post so the bright target
        # + faint stars survive while still matching the HyperScape100 (12-bit).
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_depth = "16"
        if linear_master:
            # radiometric master: no tone curve so pixel DN is proportional to flux,
            # which the exposure/zero-point photometry requires
            try:
                scene.view_settings.view_transform = "Raw"
            except Exception:
                scene.view_settings.view_transform = "Standard"
        scene.camera = cam
        rel_path = os.path.join("chaser", f"frame_{frame:04d}.png")
        master_path = os.path.join(out_dir, rel_path)
        scene.render.filepath = master_path
        bpy.ops.render.render(write_still=True)

        # motion-blur streak from the camera slew during this exposure (prod-configurable)
        # The whole-target bbox and the motion-blur streak both need the target silhouette,
        # so render it once and reuse. The bbox is written whenever requested; the streak is
        # applied only when the slew during the exposure exceeds the threshold.
        bbox = None
        rendered_mag, rendered_mag_sat = None, False
        pxs = streak_px = ang_img = pe_streak_px = pe_streak_ang = 0.0
        do_streak = False
        if streak_on and exposure_s > 0:
            # (a) inertial field drift while the camera tracks the target
            sx = sy = 0.0
            if n >= 2:
                j = i + 1 if i + 1 < n else i - 1
                los_a = d["target_pos_km"][i] - d["chaser_pos_km"][i]
                los_b = d["target_pos_km"][j] - d["chaser_pos_km"][j]
                dt = abs((d["time"][j] - d["time"][i]).total_seconds()) or 1.0
                pxs, ang_img = _streak_vector(cam, los_a, los_b, dt, fx_px)
                sx, sy = pxs * math.cos(ang_img), pxs * math.sin(ang_img)
            # (b) pointing drift. This one is a rotation of the camera itself, so it moves
            # EVERYTHING on the detector: it adds to the star drift and, unlike the tracking
            # slew, also smears the target (which tracking would otherwise hold still).
            ex = pe["pan_rate_deg_s"] / _deg_per_px
            ey = pe["tilt_rate_deg_s"] / _deg_per_px
            if ex or ey:
                pe_streak_px = math.hypot(ex, ey) * exposure_s
                pe_streak_ang = math.atan2(ey, ex)
            dx, dy = (sx + ex) * exposure_s, (sy + ey) * exposure_s
            streak_px, ang_img = math.hypot(dx, dy), math.atan2(dy, dx)
            do_streak = streak_px >= streak_min_px or pe_streak_px >= streak_min_px
        if write_bbox or do_streak:
            iss_tmp = os.path.join(out_dir, "chaser", f"_iss_tmp_{frame:04d}.png")
            _all_meshes = [m for t in targets for m in t["meshes"]] if n_targets > 1 else rso_meshes
            _render_iss_only(scene, cam, _all_meshes, iss_tmp)
            # smear the target by the pointing drift only when it is worth a kernel
            tgt_smear = pe_streak_px if pe_streak_px >= streak_min_px else 0.0
            if write_bbox:
                # one box per target, each from its OWN silhouette so the boxes stay
                # separable when the two overlap on the detector. yolo class = target
                # index, which is what makes this usable for multi-target id.
                RX, RY = scene.render.resolution_x, scene.render.resolution_y
                for t in targets:
                    if n_targets > 1:
                        t_tmp = os.path.join(out_dir, "chaser", f"_t{t['idx']}_tmp_{frame:04d}.png")
                        _render_iss_only(scene, cam, t["meshes"], t_tmp)
                    else:
                        t_tmp = iss_tmp
                    bb = _whole_bbox_from_silhouette(t_tmp)
                    if bb and tgt_smear:
                        bb = _grow_bbox(bb, abs(tgt_smear * math.cos(pe_streak_ang)),
                                        abs(tgt_smear * math.sin(pe_streak_ang)), RX, RY)
                    t["bbox"] = bb
                    if n_targets > 1:
                        try:
                            os.remove(t_tmp)
                        except OSError:
                            pass
                bbox = targets[0].get("bbox")
                _write_yolo_boxes(os.path.join(bbox_dir, f"frame_{frame:04d}.txt"),
                                  [(t["idx"], t.get("bbox")) for t in targets], RX, RY)
            if _zero_point > 0:
                rendered_mag, rendered_mag_sat = _rendered_magnitude(
                    iss_tmp, _full_well_e, _zero_point, exposure_s)
            if do_streak:
                _apply_streak(master_path, iss_tmp, streak_px, ang_img,
                              tgt_smear, pe_streak_ang)
                if i == 0 or frame % 25 == 0:
                    print(f"[ephemeris] frame {frame}: streak {streak_px:.1f}px "
                          f"(slew {pxs:.0f}px/s x {exposure_s*1000:.0f}ms)"
                          + (f" + target {tgt_smear:.1f}px from pointing" if tgt_smear else ""))
            try:
                os.remove(iss_tmp)
            except Exception:
                pass

        # noise-free variant copied from the pre-noise master (clean GT: target+stars on
        # true black). The detector_clean image is written below, after the noisy detector,
        # so it can reuse the noisy frame's white point.
        if emit_clean:
            clean_master = os.path.join(clean_dir, f"frame_{frame:04d}.png")
            shutil.copyfile(master_path, clean_master)
            if out_bits < 16:
                _quantize_bits(clean_master, out_bits)
        # read + shot noise on the assembled (streaked) signal, before ADC quantization
        if add_noise:
            _add_sensor_noise(master_path, _full_well_e, _read_noise_e, seed=frame)
        if out_bits < 16:
            _quantize_bits(master_path, out_bits)
        if write_detector:
            det_params = _write_detector(master_path, os.path.join(detector_dir, f"frame_{frame:04d}.png"),
                                         float(_det_pct[0]), float(_det_pct[1]))
            # detector_clean: same white point as detector/ (so it shows the same sources),
            # but black point 0 - the clean frame has true-black background and the faint
            # streaked stars are below the noise floor, so reusing detector's vmin would
            # crush them. Deriving the clean frame's own percentile would land on the
            # saturated target instead and crush them too.
            if emit_clean and det_params is not None:
                _write_detector(clean_master, os.path.join(det_clean_dir, f"frame_{frame:04d}.png"),
                                vmin_override=0.0, vmax_override=det_params[1])
        poses.append((rel_path, [list(row) for row in cam.matrix_world]))
        if write_linear8:
            _write_linear8(master_path, os.path.join(linear_dir, f"frame_{frame:04d}.png"),
                           float(cfg.get("linear8_vref", 65535.0)))
        if write_preview:
            _write_preview(master_path, os.path.join(preview_dir, f"frame_{frame:04d}.png"),
                           float(cfg.get("preview_stretch", 5000.0)))
        if do_labeling and label_mats:
            import labeling_pass as _lp
            _groups = ([(t["meshes"], t["label_mats"]) for t in targets]
                       if n_targets > 1 else rso_meshes)
            _lp.render_mask_frame(scene, cam, _groups,
                                  None if n_targets > 1 else label_mats,
                                  os.path.join(mask_dir, f"mask_{frame:05d}.png"))

        # analytic GT: project each target into the chaser. target 0 is at the origin,
        # so the single-target numbers below are unchanged.
        per_target = []
        for t in targets:
            rel = t["pos_km"][i] - tp
            loc = to_scene_units_km(rel)
            tu, tv, tin = _project_target(cam, scene, loc)
            trng = float(np.linalg.norm(t["pos_km"][i] - cp))
            per_target.append({
                "index": t["idx"],
                "id": t["id"],
                "name": t["name"],
                "range_km": trng,
                "size_px": (body_m / (trng * 1000.0)) * fx_px,
                "centroid_px": [tu, tv] if tin else None,
                "bbox_xywh": t.get("bbox"),
                "eci_km": t["pos_km"][i].tolist(),
                "in_frame": bool(tin and 0 <= (tu or -1) < scene.render.resolution_x
                                 and 0 <= (tv or -1) < scene.render.resolution_y),
                "phase_angle_deg": _phase_angle_deg(t["pos_km"][i], cp, sp),
            })
        u, v, infront = _project_target(cam, scene, (0, 0, 0))
        rng_km = float(np.linalg.norm(cp - tp))
        phase = _phase_angle_deg(tp, cp, sp)
        size_px = (body_m / (rng_km * 1000.0)) * fx_px
        meta.append({
            "frame": frame,
            "time": d["time"][i].isoformat(),
            "lighting": int(d["lighting"][i]),
            "range_km": rng_km,
            "phase_angle_deg": phase,
            "apparent_magnitude": _apparent_magnitude(rng_km, phase, albedo, cross_section_m2),
            "rendered_magnitude": rendered_mag,
            "rendered_magnitude_saturated": rendered_mag_sat,
            "target_eci_km": tp.tolist(),
            "chaser_eci_km": cp.tolist(),
            "sun_eci_km": sp.tolist(),
            "moon_eci_km": mp.tolist(),
            "target_centroid_px": [u, v] if infront else None,
            "target_size_px": size_px,
            "whole_object_bbox_xywh": bbox,
            # every target for this frame; index 0 duplicates the flat fields above so
            # single-target consumers keep working unchanged
            "targets": per_target,
            "target_separation_m": (float(np.linalg.norm(
                targets[1]["pos_km"][i] - targets[0]["pos_km"][i]) * 1000.0)
                if n_targets > 1 else None),
            # boresight mis-point for this frame: how far off-center the pointing error
            # put the target, the direction it is drifting, and the smear it added
            "pointing_error_deg": pe["offset_deg"] if pointing else None,
            "pointing_error_px": (pe["offset_deg"] / _deg_per_px) if pointing else None,
            "pointing_error_pan_px": (pe["pan_deg"] / _deg_per_px) if pointing else None,
            "pointing_error_tilt_px": (pe["tilt_deg"] / _deg_per_px) if pointing else None,
            "pointing_rate_deg_s": pe["rate_deg_s"] if pointing else None,
            "pointing_smear_px": pe_streak_px if pointing else None,
            "in_frame": bool(infront and 0 <= (u or -1) < scene.render.resolution_x
                             and 0 <= (v or -1) < scene.render.resolution_y),
        })
        # checkpoint this frame so a restart can replay it instead of re-rendering.
        # flushed per frame - a hard kill mid-write only ever costs the last line, which
        # the reader drops.
        try:
            with open(partial_path, "a") as _pf:
                _pf.write(json.dumps({"meta": meta[-1], "pose": poses[-1]}) + "\n")
                _pf.flush()
        except Exception as _ce:
            if frame == 1:
                print(f"[ephemeris] checkpoint write failed ({_ce}); resume will not work")
        if frame % 25 == 0 or frame == n_out:
            print(f"[ephemeris] frame {frame}/{n_out}  range {rng_km:.0f} km  target {size_px:.1f}px")

    # exports
    from animation_core import write_camera_intrinsics
    write_camera_intrinsics(out_dir, cam_name)
    _write_transforms(out_dir, cam, scene, poses)
    with open(os.path.join(out_dir, "mission_meta.json"), "w") as f:
        json.dump({"source_csv": os.path.basename(csv_path), "n_frames": n_out,
                   "frame_step": step, "camera_mode": cam_mode,
                   "output_fps": out_fps, "seconds_per_frame": (1.0 / out_fps) if out_fps else None,
                   "n_targets": n_targets,
                   "target_classes": [{"index": t["idx"], "id": t["id"], "name": t["name"]}
                                      for t in targets],
                   "pointing_error": pointing.as_dict(_deg_per_px),
                   "frames": meta}, f, indent=2)
    if do_labeling and label_mats and labels_path and mask_dir:
        import labeling_pass as _lp
        _lp.export_coco_yolo(
            cfg.get("project_root"), rgb_dir, mask_dir,
            os.path.join(out_dir, "chaser_annotations"), labels_path,
            fps=out_fps,
            video_name=os.path.basename(out_dir.rstrip("/")) or "seq",
            export_yolo=bool(label_cfg.get("export_yolo_grouped", cfg.get("export_yolo", False))),
            whole_object_name=rso_name,
            class_set=label_cfg.get("class_set", "fused"))
    # the run finished, so the resume checkpoint has nothing left to protect - drop it
    # rather than leave a file that looks like state in a delivered dataset
    try:
        os.remove(partial_path)
    except OSError:
        pass
    print(f"[ephemeris] done: {n_out} frames -> {out_dir}")


def _write_transforms(out_dir, cam_obj, scene, poses):
    """Write transforms_nerf.json (Blender camera-to-world, the nerf-synthetic convention)
    and transforms_opencv.json (world-to-camera R, t in OpenCV axes plus K), in the same
    schema as the inspection pipeline so the same readers and converters apply."""
    intr = blender_camera_intrinsics(cam_obj, scene)
    base = {
        "camera_angle_x": 2.0 * math.atan(0.5 * intr["w"] / intr["fl_x"]),
        "fl_x": intr["fl_x"], "fl_y": intr["fl_y"],
        "cx": intr["cx"], "cy": intr["cy"], "w": intr["w"], "h": intr["h"],
    }
    nerf = dict(base, convention=transform_convention("world", "camera_to_world", CAMERA_AXES_BLENDER),
                frames=[{"file_path": fp, "transform_matrix": matrix_world_to_nerf(m).tolist()}
                        for fp, m in poses])
    cv_frames = []
    for fp, m in poses:
        R, t = matrix_world_to_opencv(m)
        cv_frames.append({"file_path": fp, "R": R.tolist(), "t": t.tolist()})
    cv = dict(base, K=np.asarray(intr["K"]).tolist(),
              convention=transform_convention("world", "world_to_camera", CAMERA_AXES_OPENCV),
              frames=cv_frames)
    with open(os.path.join(out_dir, "transforms_nerf.json"), "w") as f:
        json.dump(nerf, f, indent=2)
    with open(os.path.join(out_dir, "transforms_opencv.json"), "w") as f:
        json.dump(cv, f, indent=2)
