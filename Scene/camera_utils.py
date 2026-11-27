"""Camera utilities for DTE: setup, validation, orientation, LVLH/HILMI pose
export, and pinhole intrinsics for Blender scenes."""

import math
import re
import numpy as np
import bpy
import mathutils
from mathutils import Vector
from config_loader import run_config
from utils import BU_to_meters, meters_to_BU, km_to_BU, SCENE_UNIT_IN_METERS, frame_time_seconds
import json

from orbit_utils import calculate_angular_velocity, lvlh_to_eci_matrix

# Blender camera basis (-Z forward, +Y up) -> OpenCV basis (+Z forward, +Y down)
R_B2CV = np.diag([1.0, -1.0, -1.0])


def camera_cfg(cfg=None):
    """The "camera" block of a run config, or of the process config when cfg is None."""
    block = (cfg if isinstance(cfg, dict) else run_config()).get('camera')
    return block if isinstance(block, dict) else {}


# ======================
# CAMERA SETUP
# ======================

def setup_chaser_camera(rso_name, validate=True, cfg=None):
    """
    Set up a chaser camera positioned relative to the RSO for inspection imaging.
    Args:
        rso_name (str): Name of the RSO (Resident Space Object) to track
        validate (bool): run the close-inspection accuracy validation report. Off for
            SDA/ephemeris mode, where the camera is reconfigured by the sensor preset and
            the target sits at km range (the inspection-distance report is meaningless there).
        cfg (dict): merged run config; its "camera" block (lens_mm, sensor_width_mm,
            clip_start_m, clip_end_km, resolution_x, resolution_y) is applied, and the
            standoff comes from its delta_x. Falls back to the process config.
    """
    cfg = cfg if isinstance(cfg, dict) else run_config()
    CAMERA_NAME = cfg.get('chaser_name', 'Chaser Cam')
    from import_objects import remove_existing_object
    remove_existing_object(CAMERA_NAME)

    cam_cfg = camera_cfg(cfg)
    cam_data = bpy.data.cameras.new(name=CAMERA_NAME)
    cam_data.clip_start = meters_to_BU(cam_cfg.get('clip_start_m', 0.1))
    cam_data.clip_end = km_to_BU(cam_cfg.get('clip_end_km', 100000))
    try:
        cam_data.lens = cam_cfg.get('lens_mm', getattr(cam_data, 'lens', 50.0))
    except Exception:
        pass
    try:
        cam_data.sensor_width = cam_cfg.get('sensor_width_mm', getattr(cam_data, 'sensor_width', 36.0))
    except Exception:
        pass
    cam_object = bpy.data.objects.new(CAMERA_NAME, cam_data)

    rso_object = bpy.data.objects.get(rso_name)
    if not rso_object:
        print(f"[Error] RSO '{rso_name}' not found.")
        return

    # bounding box max X in world space, then place camera just past it
    bbox_world = [rso_object.matrix_world @ Vector(corner) for corner in rso_object.bound_box]
    max_x = max([v.x for v in bbox_world])
    CHASER_OFFSET_M = float(cfg.get('delta_x', 20))  # standoff in meters, from the orbit config
    cam_x = max_x + meters_to_BU(CHASER_OFFSET_M)
    cam_object.location = Vector((cam_x, 0, 0))

    print(f"[Debug] RSO bounding box max_x: {max_x:.6f} BU ({BU_to_meters(max_x):.2f} m)")
    print(f"[Debug] Camera offset: {meters_to_BU(CHASER_OFFSET_M):.6f} BU ({CHASER_OFFSET_M} m)")
    print(f"[Debug] Camera final position: {cam_object.location}")

    # point camera at RSO origin
    direction = rso_object.location - cam_object.location
    cam_object.rotation_mode = 'QUATERNION'
    cam_object.rotation_quaternion = direction.to_track_quat('-Z', 'Y')

    bpy.context.collection.objects.link(cam_object)
    bpy.context.scene.camera = cam_object

    if validate:
        validate_and_setup_camera_for_accuracy(cam_object, rso_object, cam_cfg=cam_cfg)

    print(f"[Success] Chaser camera placed {BU_to_meters(direction.length):.2f} m from '{rso_name}' and oriented toward it")
    print(f"[Note] Camera position: {cam_object.location}")
    print("[Note] The animation moves the camera along the inspection orbit; lens, sensor and resolution are kept")

# ======================
# CAMERA VALIDATION
# ======================

def validate_and_setup_camera_for_accuracy(cam_object, target_object, cam_cfg=None):
    """
    Configure camera for accurate distance measurement and validation.
    Applies the lens, square sensor and render resolution from the camera config
    (defaults 50 mm, 36 mm, 640x640) and prints a validation report.
    Args:
        cam_object: Blender camera object
        target_object: Target object to view
        cam_cfg: the "camera" block of the run config
    Returns:
        dict: Validation results
    """
    cam_cfg = cam_cfg or {}
    cam_data = cam_object.data
    scene = bpy.context.scene
    cam_data.lens = float(cam_cfg.get('lens_mm', 50.0))
    cam_data.sensor_width = float(cam_cfg.get('sensor_width_mm', 36.0))
    cam_data.sensor_height = cam_data.sensor_width
    cam_data.sensor_fit = 'AUTO'
    scene.render.resolution_x = int(cam_cfg.get('resolution_x', 640))
    scene.render.resolution_y = int(cam_cfg.get('resolution_y', scene.render.resolution_x))
    scene.render.resolution_percentage = 100
    cam_pos = np.array(cam_object.location)
    target_pos = np.array(target_object.location)
    distance_vector = target_pos - cam_pos
    distance_BU = np.linalg.norm(distance_vector)
    distance_m = BU_to_meters(distance_BU)
    # area-based pixel coverage (matches viewpoint_scoring.py)
    rso_name = target_object.name
    from import_objects import get_satellite_dimensions
    # target radius in meters: prefer database, then bounding box, else default
    target_size_m = get_satellite_dimensions(rso_name, extended=True)
    if target_size_m and all(target_size_m):
        target_radius_m = max(target_size_m) / 2.0
        print(f"Using database size for {rso_name}: {target_size_m}")
    elif hasattr(target_object, 'dimensions') and any(target_object.dimensions):
        target_radius_BU = max(target_object.dimensions) / 2.0
        target_radius_m = BU_to_meters(target_radius_BU)
        print(f"Using bounding box dimensions: {target_object.dimensions}")
    else:
        target_radius_m = 3.0
        print("Using default satellite size: 3.0m radius")

    # Camera/image parameters
    width = scene.render.resolution_x
    height = scene.render.resolution_y
    sensor_width = cam_data.sensor_width
    sensor_height = cam_data.sensor_height if hasattr(cam_data, 'sensor_height') else sensor_width
    focal_length = cam_data.lens

    # Project target radius into pixel space (circular projection)
    focal_length_px_x = focal_length * width / sensor_width if sensor_width > 0 else 0.0
    if distance_m > 0:
        pixel_radius = (target_radius_m * focal_length_px_x) / distance_m
    else:
        pixel_radius = 0.0
    pixel_area = math.pi * pixel_radius * pixel_radius
    image_area = width * height
    analytic_obj_frac = pixel_area / image_area if image_area > 0 else 0.0

    # For reporting, also compute angular size and FOV
    fov_rad = 2 * math.atan(sensor_width / (2 * focal_length))
    fov_deg = math.degrees(fov_rad)
    angular_size_rad = 2 * math.atan(target_radius_m / distance_m) if distance_m > 0 else 0.0
    angular_size_deg = math.degrees(angular_size_rad)
    pixels_diameter = 2 * pixel_radius

    print("\n=== CAMERA VALIDATION REPORT ===")
    print(f"Camera Focal Length: {focal_length:.1f}mm")
    print(f"Sensor Size: {sensor_width:.1f} x {sensor_height:.1f}mm")
    print(f"Resolution: {width} x {height}")
    print(f"Field of View: {fov_deg:.2f}°")
    print(f"Distance to Target: {distance_m:.2f}m ({distance_BU:.6f} BU)")
    print(f"Target Radius: {target_radius_m:.2f}m")
    print(f"Target Angular Size: {angular_size_deg:.4f}°")
    print(f"Target Size in Image: {pixels_diameter:.1f} pixels diameter")
    print(f"Target Area in Image: {pixel_area:.1f} pixels²")
    print(f"Target Coverage: {analytic_obj_frac*100:.2f}% of image area")

    # Validation checks (using area-based coverage)
    validation_passed = True
    min_area_frac = 10.0 / (width * height)  # e.g. 10 pixels area minimum
    max_area_frac = 0.5  # 50% of image area
    if analytic_obj_frac < min_area_frac:
        print("WARNING: Target very small in image (<10 pixels area)")
        validation_passed = False
    elif analytic_obj_frac > max_area_frac:
        print("WARNING: Target too large in image (>50% of image area)")
        validation_passed = False
    else:
        print("Target size appropriate for imaging")

    if distance_m < 5:
        print("WARNING: Camera too close to target")
        validation_passed = False
    elif distance_m > 200:
        print("WARNING: Camera too far from target")
        validation_passed = False
    else:
        print("Distance appropriate for inspection")

    if width == height:
        print("Square sensor configuration correct")
    else:
        print("WARNING: Non-square sensor configuration")
        validation_passed = False

    if validation_passed:
        print("Overall Validation: PASSED")
    else:
        print("Overall Validation: FAILED")

    print("================================")
    return {
        'distance_m': distance_m,
        'target_radius_m': target_radius_m,
        'fov_deg': fov_deg,
        'angular_size_deg': angular_size_deg,
        'pixels_diameter': pixels_diameter,
        'pixel_area': pixel_area,
        'analytic_obj_frac': analytic_obj_frac
    }

def validate_camera_setup(cam_object, target_object, expected_distance_m=None):
    """
    Validate camera setup and calculate viewing parameters.
    Args:
        cam_object: Blender camera object
        target_object: Target object to view
        expected_distance_m: Expected distance in meters (optional)
    Returns:
        Dictionary with validation results
    """
    cam_data = cam_object.data
    scene = bpy.context.scene
    
    # Calculate distance
    cam_pos = np.array(cam_object.location)
    target_pos = np.array(target_object.location)
    distance_vector = target_pos - cam_pos
    distance_BU = np.linalg.norm(distance_vector)
    distance_m = BU_to_meters(distance_BU)
    
    # Calculate field of view
    fov_rad = 2 * math.atan(cam_data.sensor_width / (2 * cam_data.lens))
    fov_deg = math.degrees(fov_rad)
    
    # Get target dimensions (simplified - assumes bounding box)
    if hasattr(target_object, 'dimensions') and any(target_object.dimensions):
        target_size_BU = max(target_object.dimensions)
        target_size_m = BU_to_meters(target_size_BU)
    else:
        target_size_m = 10.0  # Default assumption
    
    # Calculate angular size
    angular_size_rad = 2 * math.atan(target_size_m / (2 * distance_m))
    angular_size_deg = math.degrees(angular_size_rad)
    
    # Calculate pixels covered
    pixels_covered = (angular_size_deg / fov_deg) * scene.render.resolution_x
    
    validation_results = {
        'distance_m': distance_m,
        'distance_BU': distance_BU,
        'fov_deg': fov_deg,
        'angular_size_deg': angular_size_deg,
        'pixels_covered': pixels_covered,
        'target_coverage_percent': (pixels_covered / scene.render.resolution_x) * 100
    }
    
    # Validation checks
    validation_passed = True
    warnings = []
    
    if pixels_covered < 10:
        warnings.append("Target too small in image (<10 pixels)")
        validation_passed = False
    elif pixels_covered > scene.render.resolution_x * 0.5:
        warnings.append("Target too large in image (>50% of image)")
        validation_passed = False
    
    if expected_distance_m and abs(distance_m - expected_distance_m) > expected_distance_m * 0.1:
        warnings.append(f"Distance error: expected {expected_distance_m:.1f}m, got {distance_m:.1f}m")
        validation_passed = False
    
    validation_results['validation_passed'] = validation_passed
    validation_results['warnings'] = warnings
    
    return validation_results

def print_validation_report(validation_results, cam_name="Camera", target_name="Target"):
    """
    Print a formatted validation report for camera validation results.
    Args:
        validation_results: Dictionary from validate_camera_setup
        cam_name: Name of the camera
        target_name: Name of the target object
    """
    print(f"\n=== {cam_name} VALIDATION REPORT ===")
    print(f"Target: {target_name}")
    print(f"Distance: {validation_results['distance_m']:.2f}m ({validation_results['distance_BU']:.6f} BU)")
    print(f"Field of View: {validation_results['fov_deg']:.2f}°")
    print(f"Target Angular Size: {validation_results['angular_size_deg']:.4f}°")
    print(f"Target Size in Image: {validation_results['pixels_covered']:.1f} pixels")
    print(f"Target Coverage: {validation_results['target_coverage_percent']:.2f}% of image")
    
    if validation_results['warnings']:
        print("\nWarnings:")
        for warning in validation_results['warnings']:
            print(f"  - {warning}")
    
    print(f"Validation: {'PASSED' if validation_results['validation_passed'] else 'FAILED'}")
    print("="*40)

# ======================
# CAMERA ORIENTATION
# ======================

def look_at_quaternion(from_point, to_point, up_axis=mathutils.Vector((0, 0, 1))):
    """
    Compute a quaternion for a camera to look from one point to another.
    Args:
        from_point: Starting point (camera location)
        to_point: Target point to look at
        up_axis: Up direction vector (default Z)
    Returns:
        mathutils.Quaternion for camera orientation
    """
    from_vec = mathutils.Vector(from_point)
    to_vec = mathutils.Vector(to_point)
    forward = (to_vec - from_vec).normalized()
    right = forward.cross(up_axis)
    if right.length == 0:
        up_axis = mathutils.Vector((1, 0, 0))  # fallback
        right = forward.cross(up_axis)
    right.normalize()
    up = right.cross(forward).normalized()
    rot_matrix = mathutils.Matrix((right, up, -forward)).transposed()
    return rot_matrix.to_quaternion()


def look_at(camera_obj, target_location, up_axis_world=Vector((0, 0, 1))):
    """
    Orient a camera so its -Z points at the target and +Y is as upright as possible.
    """
    if camera_obj is None:
        return
    from_point = Vector(camera_obj.location)
    to_point = Vector(target_location)
    forward = (to_point - from_point)
    if forward.length == 0:
        return
    fwd = forward.normalized()
    up = Vector(up_axis_world).normalized()
    # If up is parallel to forward, pick a fallback
    if abs(fwd.dot(up)) > 0.999:
        up = Vector((1, 0, 0)) if abs(fwd.dot(Vector((1, 0, 0)))) < 0.999 else Vector((0, 1, 0))
    cam_quat = fwd.to_track_quat('-Z', 'Y')
    # Adjust to use requested up axis via look_at_quaternion
    cam_quat = look_at_quaternion(from_point, to_point, up_axis=up)
    camera_obj.rotation_mode = 'QUATERNION'
    camera_obj.rotation_quaternion = cam_quat


# ======================
# POINTING ERROR
# ======================

# Incommensurate ratio between the two axis rates in "wander" mode. Any irrational
# ratio works; the golden ratio is the standard choice for filling a box evenly without
# the path closing on itself.
_GOLDEN = 0.6180339887498949


class PointingError:
    """Boresight pointing error for a target-tracking camera.

    No chaser tracks perfectly. This models the residual as a pan at a constant angular
    rate that reverses at +/-amplitude - the limit cycle an attitude controller runs
    inside its deadband, so the error sweeps the band linearly rather than jumping about.
    With the DTE defaults (0.002 deg/s over +/-0.05 deg) one full back-and-forth takes
    4*amp/rate = 100 s. The effect is that the target wanders around the principal point
    instead of sitting pinned to it, which is what a detector trained on the frames has
    to cope with. The motion is fully deterministic, so the offset stays ground truth.

    Used by both render paths - the SDA / ephemeris-CSV mode (Scene/ephemeris_mode.py)
    and the regular inspection animation (Scene/animation_core.py) - so a run of either
    kind can be given the same pointing budget. Config block (in the run config, or on a
    camera preset in configs/cameras.json):

        "pointing_error": {"enabled": true, "rate_deg_s": 0.002,
                           "amplitude_deg": 0.05, "axis": "pan", "phase_deg": 0.0}

    `axis` picks the path the boresight traces:
      "pan"    - about the camera's local +Y (up): the target slides horizontally
      "tilt"   - about local +X (right): vertically
      "both"   - one wave driving both, so the path is a diagonal line
      "wander" - two INDEPENDENT waves, the tilt one running at `tilt_rate_ratio` times
                 the pan rate. Because that ratio is irrational by default the path never
                 closes, so the boresight fills a 2D box instead of retracing a line -
                 the realistic case, and the one to use when a detector should not be
                 able to learn the error as a 1D artifact.

    Drive it with elapsed mission seconds, never a frame index, so the physical wave is
    the same whatever output cadence the run uses.
    """

    def __init__(self, enabled=False, rate_deg_s=0.002, amplitude_deg=0.05,
                 axis="pan", phase_deg=0.0, tilt_rate_ratio=_GOLDEN,
                 tilt_amplitude_deg=None, tilt_phase_deg=0.0):
        self.enabled = bool(enabled)
        self.rate_deg_s = float(rate_deg_s)
        self.amplitude_deg = float(amplitude_deg)
        self.axis = str(axis).lower().strip() or "pan"
        self.phase_deg = float(phase_deg)
        # "wander" only: the tilt axis runs its own wave
        self.tilt_rate_ratio = float(tilt_rate_ratio)
        self.tilt_amplitude_deg = (float(tilt_amplitude_deg)
                                   if tilt_amplitude_deg is not None else self.amplitude_deg)
        self.tilt_phase_deg = float(tilt_phase_deg)

    @classmethod
    def from_config(cls, *sources):
        """Build from the first source carrying a "pointing_error" block (run config
        first, then the camera preset, say). Returns a disabled instance if none do."""
        for src in sources:
            if isinstance(src, dict) and isinstance(src.get("pointing_error"), dict):
                blk = src["pointing_error"]
                return cls(enabled=blk.get("enabled", False),
                           rate_deg_s=blk.get("rate_deg_s", 0.002),
                           amplitude_deg=blk.get("amplitude_deg", 0.05),
                           axis=blk.get("axis", "pan"),
                           phase_deg=blk.get("phase_deg", 0.0),
                           tilt_rate_ratio=blk.get("tilt_rate_ratio", _GOLDEN),
                           tilt_amplitude_deg=blk.get("tilt_amplitude_deg"),
                           tilt_phase_deg=blk.get("tilt_phase_deg", 0.0))
        return cls(enabled=False)

    def __bool__(self):
        return self.enabled and self.rate_deg_s > 0.0 and self.amplitude_deg > 0.0

    @property
    def cycle_s(self):
        """Seconds for one full back-and-forth sweep of the pan axis."""
        return (4.0 * self.amplitude_deg / self.rate_deg_s) if self.rate_deg_s > 0 else 0.0

    @staticmethod
    def _wave(t_s, rate_deg_s, amp_deg, phase_deg):
        """One triangle wave: (offset_deg, signed_rate_deg_s) at t_s. Constant |rate|,
        reversing at +/-amp. The rate matters as much as the offset - a boresight moving
        during an exposure smears the target."""
        if rate_deg_s <= 0.0 or amp_deg <= 0.0:
            return 0.0, 0.0
        a = float(amp_deg)
        # path coordinate: distance travelled along the wave, one full cycle = 4*amp
        start = max(-a, min(a, float(phase_deg)))
        u = (rate_deg_s * float(t_s) + (start if start >= 0.0 else start + 4.0 * a)) % (4.0 * a)
        if u <= a:
            return u, rate_deg_s              # rising  0 -> +amp
        if u <= 3.0 * a:
            return 2.0 * a - u, -rate_deg_s   # falling +amp -> -amp
        return u - 4.0 * a, rate_deg_s        # rising  -amp -> 0

    def state_at(self, t_s):
        """Full per-frame state as a dict:

            pan_deg, tilt_deg              boresight offset about each camera axis
            pan_rate_deg_s, tilt_rate_deg_s  how fast each is moving, signed
            offset_deg                     total angular offset from the nominal boresight
            rate_deg_s                     total angular rate

        All zero when disabled, so callers need no special case."""
        zero = {"pan_deg": 0.0, "tilt_deg": 0.0, "pan_rate_deg_s": 0.0,
                "tilt_rate_deg_s": 0.0, "offset_deg": 0.0, "rate_deg_s": 0.0}
        if not self:
            return zero
        if self.axis == "wander":
            pan, pan_r = self._wave(t_s, self.rate_deg_s, self.amplitude_deg, self.phase_deg)
            tilt, tilt_r = self._wave(t_s, self.rate_deg_s * self.tilt_rate_ratio,
                                      self.tilt_amplitude_deg, self.tilt_phase_deg)
        else:
            off, rate = self._wave(t_s, self.rate_deg_s, self.amplitude_deg, self.phase_deg)
            if self.axis == "tilt":
                pan, tilt, pan_r, tilt_r = 0.0, off, 0.0, rate
            elif self.axis == "both":
                # split so the combined excursion is still amplitude_deg
                k = 1.0 / math.sqrt(2.0)
                pan = tilt = off * k
                pan_r = tilt_r = rate * k
            else:
                pan, tilt, pan_r, tilt_r = off, 0.0, rate, 0.0
        # exact angle between the nominal and the mis-pointed boresight
        total = math.degrees(math.acos(max(-1.0, min(1.0,
            math.cos(math.radians(pan)) * math.cos(math.radians(tilt))))))
        return {"pan_deg": pan, "tilt_deg": tilt,
                "pan_rate_deg_s": pan_r, "tilt_rate_deg_s": tilt_r,
                "offset_deg": total, "rate_deg_s": math.hypot(pan_r, tilt_r)}

    def apply(self, cam_obj, t_s):
        """Mis-point an ALREADY-AIMED camera by the error at t_s, and return the
        state_at() dict. Call right after the aim (look_at / quaternion) and before any
        keyframe_insert, so the error is baked into the pose that renders.

        Pan is about the camera's local +Y (up), moving the scene horizontally; tilt is
        about local +X (right), vertically. Post-multiplying keeps it a body-frame
        offset, so it composes with whatever aim convention the caller used."""
        st = self.state_at(t_s)
        pan, tilt = st["pan_deg"], st["tilt_deg"]
        if cam_obj is None or (not pan and not tilt):
            return st
        cam_obj.rotation_mode = 'QUATERNION'
        q = cam_obj.rotation_quaternion.copy()
        if pan:
            q = q @ mathutils.Quaternion(Vector((0.0, 1.0, 0.0)), math.radians(pan))
        if tilt:
            q = q @ mathutils.Quaternion(Vector((1.0, 0.0, 0.0)), math.radians(tilt))
        cam_obj.rotation_quaternion = q
        return st

    def as_dict(self, deg_per_px=None):
        """Provenance record for the dataset metadata, or None when disabled."""
        if not self:
            return None
        d = {"axis": self.axis, "rate_deg_s": self.rate_deg_s,
             "amplitude_deg": self.amplitude_deg, "phase_deg": self.phase_deg,
             "cycle_s": self.cycle_s}
        if self.axis == "wander":
            d.update({"tilt_rate_ratio": self.tilt_rate_ratio,
                      "tilt_amplitude_deg": self.tilt_amplitude_deg,
                      "tilt_phase_deg": self.tilt_phase_deg,
                      "tilt_cycle_s": (4.0 * self.tilt_amplitude_deg
                                       / (self.rate_deg_s * self.tilt_rate_ratio)
                                       if self.rate_deg_s * self.tilt_rate_ratio > 0 else None)})
        if deg_per_px:
            d["amplitude_px"] = self.amplitude_deg / float(deg_per_px)
            if self.axis == "wander":
                d["tilt_amplitude_px"] = self.tilt_amplitude_deg / float(deg_per_px)
        return d

    def describe(self, deg_per_px=None):
        px = f", {self.amplitude_deg / float(deg_per_px):.1f}px excursion" if deg_per_px else ""
        if self.axis == "wander":
            return (f"2D wander +/-{self.amplitude_deg:g} deg pan x "
                    f"+/-{self.tilt_amplitude_deg:g} deg tilt at {self.rate_deg_s:g} deg/s"
                    f"{px}, {self.cycle_s:.0f}s pan cycle "
                    f"(tilt x{self.tilt_rate_ratio:.4f}, path does not repeat)")
        return (f"{self.axis} +/-{self.amplitude_deg:g} deg at {self.rate_deg_s:g} deg/s"
                f"{px}, {self.cycle_s:.0f}s cycle")


CAMERA_AXES_BLENDER = "blender (-Z forward, +Y up)"
CAMERA_AXES_OPENCV = "opencv (+Z forward, +Y down)"


def transform_convention(frame, direction, camera_axes=None):
    """Header describing what an exported transform file holds.

    frame: the coordinate frame the matrices are expressed in (world, lvlh, body).
    direction: what the matrix maps, e.g. camera_to_world or world_to_camera.
    camera_axes: the camera basis, for files that carry a camera pose.

    Every exporter writes one of these, so a file says which convention it uses
    instead of leaving the reader to infer it from the file name.
    """
    conv = {
        "frame": frame,
        "direction": direction,
        "units": "blender_units",
        "blender_unit_in_meters": SCENE_UNIT_IN_METERS,
    }
    if camera_axes:
        conv["camera_axes"] = camera_axes
    return conv


def matrix_world_to_opencv(matrix_world):
    """Blender camera matrix_world (camera->world) -> OpenCV/COLMAP world->camera (R, t).

    OpenCV/COLMAP convention: X_cam = R @ X_world + t, with +Z forward, +Y down,
    +X right. Single source of truth for GT-pose export.
    Returns (R [3x3] np.ndarray, t [3] np.ndarray).
    """
    import numpy as np
    T_c2w = np.array(matrix_world, dtype=float)
    R_w2b = T_c2w[0:3, 0:3].T          # world -> Blender-camera rotation
    C_w = T_c2w[0:3, 3]                # camera center in world
    t_w2b = -R_w2b @ C_w
    return R_B2CV @ R_w2b, R_B2CV @ t_w2b


def matrix_world_to_nerf(matrix_world):
    """Blender camera ``matrix_world`` -> NeRF/3DGS camera->world 4x4.

    The nerf-synthetic convention is the Blender camera->world matrix itself
    (-Z forward, +Y up); NeRF/3DGS loaders apply the OpenCV flip on read.
    """
    import numpy as np
    return np.array(matrix_world, dtype=float).copy()


def lvlh_frame(cfg, rso_obj=None, t=None):
    """LVLH->world rotation (3x3) for a run config at time t.

    t defaults to the current frame's time on the animation timebase. When the Earth
    object is in the scene its direction is compared against the modeled nadir and a
    mismatch is reported, which is how a scene built from a different orbit than the
    config would show up; the returned basis always comes from
    orbit_utils.lvlh_to_eci_matrix so that placement and export share one frame.
    """
    orbit_radius_km = cfg.get("orbit_radius_km")
    if orbit_radius_km is None:
        print("[LVLH] Missing orbit_radius_km; cannot compute LVLH frame.")
        return None
    orbit_radius_km = float(orbit_radius_km)
    omega = calculate_angular_velocity(orbit_radius_km)
    if t is None:
        scene = bpy.context.scene
        t = frame_time_seconds(cfg, scene.frame_current - scene.frame_start)
    R_w_lvlh = lvlh_to_eci_matrix(orbit_radius_km, omega, float(t),
                                  float(cfg.get("orbit_inclination", 0.0)))

    earth = bpy.data.objects.get("Earth") or bpy.data.objects.get("EARTH")
    if earth is not None and rso_obj is not None:
        to_earth = np.array(earth.matrix_world.to_translation(), dtype=float) - np.array(rso_obj.location, dtype=float)
        n = np.linalg.norm(to_earth)
        if n > 0.0:
            cos_err = float(np.clip(np.dot(R_w_lvlh[:, 2], to_earth / n), -1.0, 1.0))
            err_deg = float(np.degrees(np.arccos(cos_err)))
            if err_deg > 1.0:
                print(f"[LVLH] WARNING: modeled nadir is {err_deg:.3f} deg off the Earth "
                      f"object at t={float(t):.3f}s; scene and orbit config disagree.")
    return R_w_lvlh


def hilmi_rig(cfg):
    """Single source of truth for the stationary HIL-MI camera rig.

    Returns a list of ``{"name", "slug", "pos_m"}``, one per camera, where
    ``pos_m`` is the LVLH offset from the RSO centre in meters and ``slug``
    names the camera's output folders (``hilmi_<slug>_images`` and so on).
    LVLH axes are X = V-bar (along-track), Y = H-bar (cross-track),
    Z = R-bar (nadir).

    The four in-plane cameras are controlled by ``hilmi_cameras.vbar_offset_m``
    and ``hilmi_cameras.hbar_offset_m``. Setting ``hilmi_cameras.rbar_offset_m``
    adds the nadir/zenith pair, which gives the rig out-of-plane baseline, and
    ``hilmi_cameras.extra`` appends explicit entries of the same shape for
    arbitrary viewpoints.
    """
    hc = (cfg or {}).get("hilmi_cameras", {}) or {}
    vbar = float(hc.get("vbar_offset_m", 5.5))
    hbar = float(hc.get("hbar_offset_m", 4.5))
    rig = [
        {"name": "HILMI_C1", "slug": "vbar_fwd", "pos_m": (vbar, 0.0, 0.0)},
        {"name": "HILMI_C2", "slug": "vbar_aft", "pos_m": (-vbar, 0.0, 0.0)},
        {"name": "HILMI_C3", "slug": "hbar_pos", "pos_m": (0.0, hbar, 0.0)},
        {"name": "HILMI_C4", "slug": "hbar_neg", "pos_m": (0.0, -hbar, 0.0)},
    ]
    rbar = hc.get("rbar_offset_m")
    if rbar is not None and float(rbar) != 0.0:
        rbar = float(rbar)
        rig += [
            {"name": "HILMI_C5", "slug": "rbar_nadir", "pos_m": (0.0, 0.0, rbar)},
            {"name": "HILMI_C6", "slug": "rbar_zenith", "pos_m": (0.0, 0.0, -rbar)},
        ]
    for i, extra in enumerate(hc.get("extra", []) or []):
        if not isinstance(extra, dict) or "pos_m" not in extra or len(extra["pos_m"]) != 3:
            raise ValueError(f"hilmi_cameras.extra[{i}] needs a 3-element pos_m (LVLH meters); got {extra!r}")
        pos = extra["pos_m"]
        rig.append({
            "name": str(extra.get("name", f"HILMI_X{i + 1}")),
            "slug": str(extra.get("slug", f"extra{i + 1}")),
            "pos_m": (float(pos[0]), float(pos[1]), float(pos[2])),
        })
    names = [c["name"] for c in rig]
    slugs = [c["slug"] for c in rig]
    if len(set(names)) != len(names) or len(set(slugs)) != len(slugs):
        raise ValueError(f"hilmi_cameras rig has duplicate names or slugs: {names} / {slugs}")
    for c in rig:
        x, y, z = c["pos_m"]
        # Camera up in LVLH. Anti-nadir (-Z) keeps the RSO stationary in the image for
        # in-plane cameras; cameras on the R-bar axis look along Z, so they use +X.
        c["up_lvlh"] = (1.0, 0.0, 0.0) if abs(x) < 1e-9 and abs(y) < 1e-9 else (0.0, 0.0, -1.0)
    return rig


def hilmi_folders(cfg, kind):
    """Output folder names for every rig camera, e.g. kind="images" -> hilmi_<slug>_images."""
    return [f"hilmi_{c['slug']}_{kind}" for c in hilmi_rig(cfg)]


def rso_bbox_radius_m(rso_obj):
    """Bounding radius of the RSO object's own bound_box in meters (0 if unavailable)."""
    try:
        bbox_world = np.array([rso_obj.matrix_world @ mathutils.Vector(corner) for corner in rso_obj.bound_box])
        bbox_center = np.mean(bbox_world, axis=0)
        return float(np.max(np.linalg.norm(bbox_world - bbox_center, axis=1))) * SCENE_UNIT_IN_METERS
    except Exception:
        return 0.0


def hilmi_lvlh_offsets_bu(cfg, rso_obj):
    """LVLH offset of every rig camera in BU, each non-zero axis pushed outward by the RSO
    bounding radius so the camera starts outside the RSO. Used by both the scene setup and
    the per-frame animation so the two agree."""
    radius_m = rso_bbox_radius_m(rso_obj) if rso_obj is not None else 0.0
    out = {}
    for c in hilmi_rig(cfg):
        adj = [0.0 if abs(v) < 1e-9 else float(np.sign(v)) * (radius_m + abs(v)) for v in c["pos_m"]]
        out[c["name"]] = np.array([meters_to_BU(v) for v in adj], dtype=float)
    return out


def hilmi_camera_names(cfg=None):
    """Names of the HIL-MI cameras: from the rig when a config is given, otherwise the
    cameras present in the scene in natural order."""
    if cfg is not None:
        return [c["name"] for c in hilmi_rig(cfg)]
    def _key(n):
        return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", n)]
    return sorted((o.name for o in bpy.data.objects if o.name.startswith("HILMI_") and o.type == "CAMERA"), key=_key)


def create_hilmi_cameras(cfg, rso_name=None):
    """
    Create the stationary HIL-MI cameras around the RSO using LVLH positions.
    """
    rso_obj = bpy.data.objects.get(rso_name) if rso_name else None
    if rso_obj is None:
        rso_obj = bpy.data.objects.get("RSO") or bpy.context.active_object
    if rso_obj is None:
        print("[HILMI] ERROR: No RSO object found.")
        return

    R_w_lvlh = lvlh_frame(cfg, rso_obj)
    if R_w_lvlh is None:
        print("[HILMI] ERROR: Could not compute LVLH frame.")
        return

    offsets_bu = hilmi_lvlh_offsets_bu(cfg, rso_obj)
    up_lvlh = {c["name"]: np.array(c["up_lvlh"], dtype=float) for c in hilmi_rig(cfg)}

    rso_loc = np.array(rso_obj.location, dtype=float)
    # Use chaser camera as a template if available
    template_cam = bpy.data.objects.get(cfg.get("chaser_name", "Chaser Cam"))
    template_data = template_cam.data if template_cam and template_cam.type == "CAMERA" else None

    for name, p_lvlh_bu in offsets_bu.items():
        p_world = rso_loc + (R_w_lvlh @ p_lvlh_bu)

        # Create or replace camera
        cam_obj = bpy.data.objects.get(name)
        if cam_obj is None:
            cam_data = bpy.data.cameras.new(name)
            cam_obj = bpy.data.objects.new(name, cam_data)
            bpy.context.collection.objects.link(cam_obj)
        else:
            cam_data = cam_obj.data

        # Copy intrinsics/clip from template if available
        if template_data is not None:
            cam_data.lens = template_data.lens
            cam_data.sensor_width = template_data.sensor_width
            try:
                cam_data.sensor_height = template_data.sensor_height
            except Exception:
                pass
            cam_data.clip_start = template_data.clip_start
            cam_data.clip_end = template_data.clip_end

        cam_obj.location = Vector(p_world.tolist())

        # Orient toward RSO with the camera's LVLH up vector expressed in world axes
        look_at(cam_obj, rso_obj.location, up_axis_world=Vector((R_w_lvlh @ up_lvlh[name]).tolist()))

        # Print final pose
        rot_q = cam_obj.rotation_quaternion
        print(f"[HILMI] {name} pos={cam_obj.location} rot_quat={rot_q}")


def export_hilmi_cameras_lvlh(cfg, rso_name=None, vision_convention=True):
    """
    Export HIL-MI camera poses in LVLH coordinates to JSON.
    """
    rso_obj = bpy.data.objects.get(rso_name) if rso_name else None
    if rso_obj is None:
        rso_obj = bpy.data.objects.get("RSO") or bpy.context.active_object
    if rso_obj is None:
        print("[HILMI] ERROR: No RSO object found for export.")
        return

    R_w_lvlh = lvlh_frame(cfg, rso_obj)
    if R_w_lvlh is None:
        print("[HILMI] ERROR: Could not compute LVLH frame for export.")
        return

    # Build T_W_LVLH (4x4) with origin at RSO
    T_w_lvlh = np.eye(4, dtype=float)
    T_w_lvlh[0:3, 0:3] = R_w_lvlh
    T_w_lvlh[0:3, 3] = np.array(rso_obj.location, dtype=float)

    R_b2cv = R_B2CV

    # Intrinsics (from scene camera if any)
    scene = bpy.context.scene
    cam_ref = scene.camera
    intr = {}
    if cam_ref and cam_ref.type == "CAMERA":
        _i = blender_camera_intrinsics(cam_ref, scene)
        intr = {
            "lens_mm": _i["lens_mm"],
            "sensor_width_mm": _i["sensor_width_mm"],
            "sensor_height_mm": _i["sensor_height_mm"],
            "w": _i["w"],
            "h": _i["h"],
            "fx": _i["fl_x"],
            "fy": _i["fl_y"],
            "cx": _i["cx"],
            "cy": _i["cy"],
        }

    cameras = []
    max_recon_err = 0.0
    expected_bu = hilmi_lvlh_offsets_bu(cfg, rso_obj)
    for name in (c["name"] for c in hilmi_rig(cfg)):
        cam_obj = bpy.data.objects.get(name)
        if cam_obj is None:
            print(f"[HILMI] WARNING: Camera '{name}' not found; skipping.")
            continue
        T_w_c = np.array(cam_obj.matrix_world, dtype=float)
        T_lvlh_c = np.linalg.inv(T_w_lvlh) @ T_w_c
        R_lvlh_c = T_lvlh_c[0:3, 0:3]
        t_lvlh_c = T_lvlh_c[0:3, 3]

        T_lvlh_c_export = T_lvlh_c.copy()
        if vision_convention:
            # Export the camera basis as CV (+Z forward); the check below stays in the
            # Blender basis, since comparing a flipped matrix against matrix_world would
            # report the flip itself as an error of 2.
            T_lvlh_c_export[0:3, 0:3] = R_lvlh_c @ R_b2cv

        cameras.append({
            "name": name,
            "T_LVLH_C": [float(x) for x in T_lvlh_c_export.reshape(-1).tolist()],
            "R_LVLH_C": T_lvlh_c_export[0:3, 0:3].tolist(),
            "t_LVLH_C": t_lvlh_c.tolist(),
        })

        # Diagnostics: distance + determinant
        dist = float(np.linalg.norm(t_lvlh_c))
        det = float(np.linalg.det(T_lvlh_c_export[0:3, 0:3]))
        print(f"[HILMI] {name} dist_LVLH={dist:.3f} det(R)={det:.6f}")

        # Validation (1): reconstruct world transform
        T_w_c_recon = T_w_lvlh @ T_lvlh_c
        recon_err = float(np.max(np.abs(T_w_c_recon - T_w_c)))
        max_recon_err = max(max_recon_err, recon_err)
        print(f"[HILMI] {name} recon_max_abs_diff={recon_err:.6e}")

        # Validation (2): camera pointing at RSO
        # Camera forward in world: -Z axis of camera transformed to world
        cam_forward_world = -(T_w_c[0:3, 0:3] @ np.array([0.0, 0.0, 1.0]))
        cam_forward_world /= (np.linalg.norm(cam_forward_world) + 1e-12)
        to_rso = (np.array(rso_obj.location, dtype=float) - T_w_c[0:3, 3])
        to_rso /= (np.linalg.norm(to_rso) + 1e-12)
        dot = float(np.clip(np.dot(cam_forward_world, to_rso), -1.0, 1.0))
        ang_deg = float(np.degrees(np.arccos(dot)))
        print(f"[HILMI] {name} aim_error_deg={ang_deg:.4f}")

        # Validation (3): LVLH distances + axis alignment, compared in meters
        p_lvlh_m = BU_to_meters((np.linalg.inv(T_w_lvlh) @ np.array([T_w_c[0, 3], T_w_c[1, 3], T_w_c[2, 3], 1.0]))[0:3])
        expected_m = BU_to_meters(expected_bu[name])
        print(f"[HILMI] {name} lvlh_norm_m={float(np.linalg.norm(p_lvlh_m)):.3f} "
              f"expected_m={float(np.linalg.norm(expected_m)):.3f} "
              f"axis_err_m={float(np.linalg.norm(p_lvlh_m - expected_m)):.4f}")

    payload = {
        "coordinate_system": "LVLH",
        "vision_convention": bool(vision_convention),
        "convention": transform_convention(
            "lvlh", "camera_to_lvlh",
            CAMERA_AXES_OPENCV if vision_convention else CAMERA_AXES_BLENDER),
        "intrinsics": intr,
        "cameras": cameras
    }

    out_path = bpy.path.abspath("//hilmi_cameras_lvlh.json")
    try:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"[HILMI] Exported LVLH camera poses to {out_path}")
    except Exception as e:
        print(f"[HILMI] ERROR: Failed to write {out_path}: {e}")

    if cameras:
        print(f"[HILMI] Max recon error across cameras: {max_recon_err:.6e}")

def export_hilmi_frame_pose(rso_obj, frame, vision_convention=True, cfg=None):
    """
    Compute per-frame camera-to-RSO-body transforms for all HILMI cameras.

    In tumble mode, the RSO body rotates each frame while cameras stay fixed
    in LVLH. This returns T_body_C (body-frame transform of each camera)
    which changes every frame.

    Args:
        rso_obj: The RSO Blender object (tumbling target)
        frame: Current frame number
        vision_convention: If True, apply Blender-to-CV convention

    Returns:
        dict: {cam_name: {"R_body_C": 3x3 list, "t_body_C": 3-list, "q_body_C": 4-list}}
        or None if cameras not found
    """
    R_b2cv = R_B2CV

    # RSO body world transform at this frame (decompose to strip scale)
    bpy.context.scene.frame_set(frame)
    bpy.context.view_layer.update()
    loc_b, rot_b, _scl_b = rso_obj.matrix_world.decompose()
    R_body_w = np.array(rot_b.to_matrix(), dtype=float)  # pure rotation
    t_body_w = np.array(loc_b, dtype=float)

    poses = {}
    for name in hilmi_camera_names(cfg):
        cam_obj = bpy.data.objects.get(name)
        if cam_obj is None:
            continue
        T_w_c = np.array(cam_obj.matrix_world, dtype=float)
        R_w_c = T_w_c[0:3, 0:3]
        t_w_c = T_w_c[0:3, 3]
        # Camera in body frame: R_body_w^T @ (cam_world - body_world)
        R_body_c = R_body_w.T @ R_w_c
        t_body_c = R_body_w.T @ (t_w_c - t_body_w)

        if vision_convention:
            R_body_c = R_body_c @ R_b2cv

        # Also provide quaternion (w, x, y, z) for convenience
        from mathutils import Matrix
        R_mat = Matrix([R_body_c[0].tolist(), R_body_c[1].tolist(), R_body_c[2].tolist()])
        q = R_mat.to_quaternion()

        poses[name] = {
            "R_body_C": R_body_c.tolist(),
            "t_body_C": t_body_c.tolist(),
            "q_body_C": [float(q.w), float(q.x), float(q.y), float(q.z)],
        }

    return poses


# ======================
# CAMERA PARAMETER CALCULATIONS
# ======================

def blender_camera_intrinsics(cam_object, scene=None):
    """Canonical Blender-camera -> pinhole intrinsics. Single source of truth.

    Use this everywhere intrinsics/K are needed (chaser, HILMI, turntable, exports)
    instead of re-deriving fx/fy/cx/cy inline.

    Conventions:
      * Focal length follows Blender's sensor_fit + pixel aspect. With square pixels
        (the default) the per-axis focal lengths in pixels are equal. The fit
        dimension uses sensor_width (HORIZONTAL fit) or sensor_height (VERTICAL fit).
      * Principal point uses the OpenCV / pixel-center convention (W-1)/2, not
        Blender's W/2 (which lands on a pixel boundary, 0.5px off).
      * Lens shift (shift_x/shift_y) is folded into the principal point.

    Returns a dict: fl_x, fl_y, camera_angle_x, camera_angle_y, cx, cy, w, h,
    lens_mm, sensor_width_mm, sensor_height_mm, sensor_fit, K (3x3 np.ndarray).
    """
    scene = scene if scene is not None else bpy.context.scene
    cam_data = cam_object.data
    rp = scene.render.resolution_percentage / 100.0
    W = int(round(scene.render.resolution_x * rp))
    H = int(round(scene.render.resolution_y * rp))
    pa_x = scene.render.pixel_aspect_x or 1.0
    pa_y = scene.render.pixel_aspect_y or 1.0
    lens = float(cam_data.lens)
    sw = float(cam_data.sensor_width)
    sh = float(getattr(cam_data, 'sensor_height', sw))
    fit = getattr(cam_data, 'sensor_fit', 'AUTO')
    if fit == 'AUTO':
        fit = 'HORIZONTAL' if (W * pa_x >= H * pa_y) else 'VERTICAL'
    pixel_aspect = pa_y / pa_x
    if fit == 'HORIZONTAL':
        sensor_size, view_fac = sw, W
    else:
        sensor_size, view_fac = sh, pixel_aspect * H
    pixel_size_mm = sensor_size / lens / view_fac
    fx = 1.0 / pixel_size_mm
    fy = pixel_aspect / pixel_size_mm
    shift_x = float(getattr(cam_data, 'shift_x', 0.0))
    shift_y = float(getattr(cam_data, 'shift_y', 0.0))
    cx = (W - 1) * 0.5 - shift_x * view_fac
    cy = (H - 1) * 0.5 + shift_y * view_fac / pixel_aspect
    camera_angle_x = 2.0 * np.arctan(W / (2.0 * fx))
    camera_angle_y = 2.0 * np.arctan(H / (2.0 * fy))
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=float)
    return {
        'fl_x': float(fx), 'fl_y': float(fy),
        'camera_angle_x': float(camera_angle_x), 'camera_angle_y': float(camera_angle_y),
        'cx': float(cx), 'cy': float(cy), 'w': int(W), 'h': int(H),
        'lens_mm': lens, 'sensor_width_mm': sw, 'sensor_height_mm': sh,
        'sensor_fit': fit, 'K': K,
    }


def calculate_camera_parameters(cam_object):
    """Back-compat wrapper around :func:`blender_camera_intrinsics`."""
    return blender_camera_intrinsics(cam_object)

def analytic_pixel_fraction_from_radius(target_radius_m: float,
                                        focal_length_mm: float,
                                        sensor_width_mm: float,
                                        image_width_px: int,
                                        image_height_px: int,
                                        distance_m: float) -> float:
    """
    Compute the fraction of image pixels covered by a circular target using pinhole projection.
    """
    if distance_m <= 0 or sensor_width_mm <= 0 or image_width_px <= 0 or image_height_px <= 0:
        return 0.0
    f_px = focal_length_mm * image_width_px / sensor_width_mm
    r_px = (target_radius_m * f_px) / distance_m
    pixel_area = math.pi * r_px * r_px
    return float(np.clip(pixel_area / (image_width_px * image_height_px), 0.0, 1.0))
