"""Rendering helpers for DTE: sun-direction injection, render settings, and
standalone Earth/Moon/satellite lighting-test renders."""

import os
import bpy
import numpy as np
import math
import mathutils
from skyfield.api import load

from utils import (
    km_to_BU, to_scene_units_km, MU, 
    MEAN_SUN_DISTANCE_KM, BASE_SOLAR_ENERGY
)
from config_loader import run_config
from utils import compute_total_frames

from import_objects import setup_sun_light
from utils import clear_sunlight, load_ephemeris

def set_object_sun_dir_vector(obj_name, sun_vector):
    """Push a static sun direction into an object's shader (preview/one-off).

    Ensures the SunDirectionVector node exists and is linked to the OSL input.
    Don't call in animation loops; use update_hapke_sun_direction(...) for
    per-frame updates.

    obj_name: Blender object name. sun_vector: 3-element sun direction.
    """
    obj = bpy.data.objects.get(obj_name)
    if not obj or not obj.data.materials:
        print(f"[Error] {obj_name} material not found.")
        return
    mat = obj.data.materials[0]
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links

    # Ensure SunDirectionVector node exists
    vector_node = nodes.get("SunDirectionVector")
    if not vector_node:
        vector_node = nodes.new("ShaderNodeCombineXYZ")
        vector_node.name = "SunDirectionVector"
        vector_node.label = "SunDirection"
        vector_node.location = (-200, -200)

    # Clear any real keyframes on the vector node inputs. Only call keyframe_delete
    # when an fcurve actually exists, else Blender reports "No AnimData to delete"
    # every call (sun_dir is set directly, never keyframed, so usually there are none).
    _act = mat.node_tree.animation_data.action if mat.node_tree.animation_data else None
    if _act:
        _base = vector_node.path_from_id()
        for i in range(3):
            _dp = f'{_base}.inputs[{i}].default_value'
            if any(fc.data_path == _dp for fc in _act.fcurves):
                try:
                    vector_node.inputs[i].keyframe_delete(data_path="default_value")
                except Exception:
                    pass

    # Set the correct sun direction values
    vector_node.inputs[0].default_value = sun_vector[0]
    vector_node.inputs[1].default_value = sun_vector[1]
    vector_node.inputs[2].default_value = sun_vector[2]

    # link to OSL shader input if present
    script_node = next((n for n in nodes if n.type == 'SCRIPT' and "sun_dir" in n.inputs), None)
    if script_node:
        if not script_node.inputs["sun_dir"].is_linked:
            links.new(vector_node.outputs[0], script_node.inputs["sun_dir"])
        try:
            script_node.update()
        except Exception:
            pass

def set_object_sun_irradiance(obj_name, sun_distance_km):
    """Set the sun_irradiance input of an object's OSL shaders for a Sun at
    sun_distance_km: pi * (1 AU / d)^2, the inverse square the Sun lamp follows (pi is
    the shaders' 1 AU value, at which emission equals I/F)."""
    obj = bpy.data.objects.get(obj_name)
    if not obj or not obj.data.materials or obj.data.materials[0] is None:
        return
    mat = obj.data.materials[0]
    if not mat.use_nodes:
        return
    irradiance = math.pi * (MEAN_SUN_DISTANCE_KM / float(sun_distance_km)) ** 2
    for node in mat.node_tree.nodes:
        if node.type == "SCRIPT" and "sun_irradiance" in node.inputs:
            node.inputs["sun_irradiance"].default_value = irradiance


def render_moon_closeup(output_path, frame_number=0, distance_km=5500.0, resolution=(640, 640), isolate_moon=False):
    """Render a Moon closeup with ephemeris-driven sun direction and camera.

    output_path: directory for the PNG. distance_km: camera distance from the
    Moon. isolate_moon: hide everything except the Moon (and SunLight).
    """
    cam_distance_scene = km_to_BU(distance_km)

    # Load ephemeris data
    ts = load.timescale()
    t = ts.utc(2025, 2, 8, 8, 46, 3)
    earth, sun, moon = load_ephemeris()

    # Moon position from ephemeris
    moon_km = (moon.at(t) - earth.at(t)).position.km
    moon_scene = to_scene_units_km(moon_km)

    # Place the Moon object at the ephemeris location (scene units)
    moon_obj = bpy.data.objects.get("Moon")
    if moon_obj:
        moon_obj.location = mathutils.Vector(moon_scene)
    else:
        print("[Warn] Moon object not found; rendering may be empty.")

    # Sun direction vector from Moon to Sun
    sun_dir = (sun.at(t) - moon.at(t)).position.km
    sun_dir = sun_dir / np.linalg.norm(sun_dir)

    # Set sun direction for Moon shader
    set_object_sun_dir_vector("Moon", sun_dir.tolist())

    # fresh SunLight oriented by ephemeris
    clear_sunlight()
    sun_light = setup_sun_light()
    # Cycles sun shines along its -Z, so -Z points from the Sun toward the Moon
    quat = mathutils.Vector((-sun_dir).tolist()).to_track_quat('-Z', 'Y')
    sun_light.rotation_mode = 'QUATERNION'
    sun_light.rotation_quaternion = quat
    # inverse-square falloff vs Sun-Earth distance
    sun_dist_km = np.linalg.norm((sun.at(t) - earth.at(t)).position.km)
    sun_light.data.energy = BASE_SOLAR_ENERGY * (MEAN_SUN_DISTANCE_KM / sun_dist_km) ** 2

    # camera on the Sun side for a frontlit Moon
    cam_pos = mathutils.Vector(moon_scene) + mathutils.Vector(sun_dir) * cam_distance_scene
    direction = mathutils.Vector(moon_scene) - cam_pos
    cam_rot = direction.to_track_quat('-Z', 'Y')

    # Create or replace camera for this render
    cam_name = "MoonRenderCam"
    existing = bpy.data.objects.get(cam_name)
    if existing:
        bpy.data.objects.remove(existing, do_unlink=True)

    cam_data = bpy.data.cameras.new(cam_name)
    cam_obj = bpy.data.objects.new(cam_name, cam_data)
    bpy.context.collection.objects.link(cam_obj)
    cam_obj.location = cam_pos
    cam_obj.rotation_mode = 'QUATERNION'
    cam_obj.rotation_quaternion = cam_rot
    bpy.context.scene.camera = cam_obj

    # deep-space camera
    cam_obj.data.lens = 50  # mm
    cam_obj.data.clip_start = 0.001  # small start to avoid culling
    cam_obj.data.clip_end = max(1e5, (cam_obj.location - (moon_obj.location if moon_obj else mathutils.Vector((0,0,0)))).length * 2.0)

    # isolate the Moon (keep SunLight) for a clean render
    if isolate_moon:
        for obj in bpy.data.objects:
            obj.hide_render = (obj.name not in {"Moon", "SunLight"})

    # Configure render output settings
    os.makedirs(output_path, exist_ok=True)
    scene = bpy.context.scene
    scene.frame_set(frame_number)
    scene.render.image_settings.file_format = 'PNG'
    scene.render.resolution_x, scene.render.resolution_y = resolution
    scene.render.resolution_percentage = 100
    scene.render.filepath = os.path.join(output_path, f"moon_frame_{frame_number:03d}.png")

    bpy.context.view_layer.update()
    if moon_obj:
        dist_bu = (bpy.context.scene.camera.location - moon_obj.location).length
        print(f"[MoonCloseup] Cam→Moon distance: {dist_bu:.2f} BU  clip_end={bpy.context.scene.camera.data.clip_end:.1f} BU")
    bpy.ops.render.render(write_still=True)
    print(f"[Render] Saved Moon frame to {scene.render.filepath}")


def cam_dir_with_phase(sun_dir_np, phase_deg, roll_deg=0.0):
    """Camera pointing direction for a given Sun direction, phase, and roll.

    sun_dir_np: unit Earth->Sun vector. phase_deg: angle away from -sun_dir
    (0 = full, 180 = new). roll_deg: azimuth around the Sun vector.
    Returns a unit world-space direction.
    """
    import math
    s = mathutils.Vector(sun_dir_np).normalized()
    tmp = mathutils.Vector((0, 0, 1)) if abs(s.dot(mathutils.Vector((0, 0, 1)))) < 0.9 else mathutils.Vector((0, 1, 0))
    u = s.cross(tmp).normalized()
    v = s.cross(u).normalized()
    phase = math.radians(phase_deg)
    roll = math.radians(roll_deg)
    d = (-s) * math.cos(phase) + (math.cos(roll) * u + math.sin(roll) * v) * math.sin(phase)
    return d.normalized()

def render_earth_lighting_test(output_path, frame_number=0, distance_km=8000.0, resolution=(640, 640), debug_albedo_override: int = None, phase_deg: float = None, roll_deg: float = 0.0):
    """Render an Earth lighting test with ephemeris sun direction and camera.

    distance_km: camera distance from Earth. phase_deg/roll_deg: optional
    camera-placement preset (see cam_dir_with_phase); default is the sunlit side.
    debug_albedo_override: temporarily force the OSL 'debug_albedo' input.
    """
    cam_distance = km_to_BU(distance_km)

    # Load ephemeris and compute sun direction for this test
    ts = load.timescale()
    cfg = run_config()
    start_time = cfg["start_time"]
    orbit_radius_km = float(cfg["orbit_radius_km"])
    orbit_inclination = float(cfg["orbit_inclination"])
    total_frames, seconds_total = compute_total_frames(
        orbit_radius_km=orbit_radius_km,
        orbit_multiplier=int(cfg.get('orbit_multiplier', 1)),
        inspection_orbit=cfg.get('inspection_orbit', 'COPLANAR'),
        vbar_long_span=bool(cfg.get('vbar_long_span', True)),
        frames=int(cfg.get('frames', -1)),
        framerate=float(cfg.get('framerate', 1)),
    )

    t = ts.utc(*map(int, start_time.split(" ")[0].split("-")),
               *map(float, start_time.split(" ")[1].split(":")))
    earth, sun, _ = load_ephemeris()
    sun_vec_km = (sun.at(t) - earth.at(t)).position.km

    # RSO ECI position at this time
    omega = np.sqrt(MU / orbit_radius_km**3)
    theta = omega * (frame_number * 2 * np.pi / total_frames)
    rso_eci_km = np.array([
        orbit_radius_km * np.cos(theta),
        orbit_radius_km * np.sin(theta) * np.cos(orbit_inclination),
        orbit_radius_km * np.sin(theta) * np.sin(orbit_inclination)
    ])
    sun_dir = (sun_vec_km - rso_eci_km) / np.linalg.norm(sun_vec_km - rso_eci_km)

    # fresh SunLight for this test
    clear_sunlight()
    sun_light = setup_sun_light()

    # strip any animation data so it doesn't fight the static pose
    if sun_light.animation_data:
        sun_light.animation_data_clear()
    if sun_light.data.animation_data:
        sun_light.data.animation_data_clear()

    quat = mathutils.Vector((-sun_dir).tolist()).to_track_quat('-Z', 'Y')
    sun_light.rotation_mode = 'QUATERNION'
    sun_light.rotation_quaternion = quat
    sun_dist_km = np.linalg.norm(sun_vec_km)
    energy = BASE_SOLAR_ENERGY * (MEAN_SUN_DISTANCE_KM / sun_dist_km) ** 2
    sun_light.data.energy = energy

    earth_obj = bpy.data.objects.get("Earth")
    if not earth_obj:
        print("[Error] Earth object not found.")
        return

    # camera placement: optional phase/roll preset, else on the sunlit side
    if phase_deg is None:
        cam_loc = mathutils.Vector(earth_obj.location) + mathutils.Vector(sun_dir) * cam_distance
        cam_dir = mathutils.Vector(earth_obj.location) - cam_loc
        cam_rot = cam_dir.to_track_quat('-Z', 'Y')
    else:
        cam_dir_vec = cam_dir_with_phase(sun_dir, phase_deg, roll_deg)
        cam_loc = mathutils.Vector(earth_obj.location) - cam_dir_vec * cam_distance
        cam_rot = (mathutils.Vector(earth_obj.location) - cam_loc).to_track_quat('-Z', 'Y')

    # Create Camera
    cam_name = "EarthLightingTestCam"
    if cam_name in bpy.data.objects:
        bpy.data.objects.remove(bpy.data.objects[cam_name], do_unlink=True)
    cam_data = bpy.data.cameras.new(cam_name)
    cam_obj = bpy.data.objects.new(cam_name, cam_data)
    bpy.context.collection.objects.link(cam_obj)
    cam_obj.location = cam_loc
    cam_obj.rotation_mode = 'QUATERNION'
    cam_obj.rotation_quaternion = cam_rot
    bpy.context.scene.camera = cam_obj

    # deep-space camera
    cam_obj.data.lens = 35  # mm, wide angle
    cam_obj.data.clip_start = km_to_BU(0.0001)  # 10 cm
    cam_obj.data.clip_end = km_to_BU(1_000_000)  # 1 million km

    # static push of sun_dir into Earth, clouds, and Atmo shaders
    set_object_sun_dir_vector("Earth", sun_dir.tolist())
    set_object_sun_dir_vector("clouds", sun_dir.tolist())
    set_object_sun_dir_vector("Atmo", sun_dir.tolist())

    # optional one-off: force the OSL 'debug_albedo' input if present
    debug_set = False
    debug_node = None
    if debug_albedo_override is not None:
        if earth_obj.data.materials:
            mat = earth_obj.data.materials[0]
            if mat.use_nodes:
                nodes = mat.node_tree.nodes
                script_node = next((n for n in nodes if n.type == 'SCRIPT'), None)
                if script_node and 'debug_albedo' in [i.name for i in script_node.inputs]:
                    try:
                        script_node.inputs['debug_albedo'].default_value = debug_albedo_override
                        debug_set = True
                        debug_node = script_node
                    except Exception:
                        pass

    # one-line log of Earth/Clouds SunDirectionVector values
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
        try:
            return (vec.inputs[0].default_value, vec.inputs[1].default_value, vec.inputs[2].default_value)
        except Exception:
            return None

    earth_sv = _sunvec_for('Earth')
    clouds_sv = _sunvec_for('clouds')
    print(f"[SunDir] Earth: {earth_sv} | Clouds: {clouds_sv}")

    if debug_set:
        print(f"[DebugOverride] Applied debug_albedo_override={debug_albedo_override} to Earth OSL")
    elif debug_albedo_override is not None:
        print(f"[DebugOverride] Requested debug_albedo_override={debug_albedo_override} but Earth OSL input not present")
    else:
        print("[DebugOverride] Not using debug override")

    # Configure Render
    os.makedirs(output_path, exist_ok=True)
    scene = bpy.context.scene
    scene.frame_set(frame_number)
    scene.render.image_settings.file_format = 'PNG'
    scene.render.resolution_x, scene.render.resolution_y = resolution
    scene.render.resolution_percentage = 100
    scene.render.filepath = os.path.join(output_path, f"earth_lighting_test_{frame_number:03d}.png")

    bpy.context.view_layer.update()
    bpy.ops.render.render(write_still=True)
    # restore debug_albedo to 0 if we touched it
    if debug_set and debug_node is not None:
        try:
            debug_node.inputs['debug_albedo'].default_value = 0
        except Exception:
            pass
    print(f"[Render] Saved Earth test frame to {scene.render.filepath}")

def set_black_render_background(fill_light_fraction=None):
    """Black Cycles world as seen by the camera; remove all lights except SunLight.

    ``fill_light_fraction`` (config key of the same name, default 0) adds uniform
    ambient lighting from the world equal to that fraction of the Sun's irradiance,
    so the side of the RSO facing away from the Sun is not black. The camera still
    sees a black sky: the world emits only for non-camera rays.
    """
    scene = bpy.context.scene
    if fill_light_fraction is None:
        try:
            fill_light_fraction = float(run_config().get("fill_light_fraction", 0.0) or 0.0)
        except Exception:
            fill_light_fraction = 0.0

    if not scene.world:
        scene.world = bpy.data.worlds.new("World")

    scene.world.use_nodes = True
    tree = scene.world.node_tree
    links = tree.links

    for node in tree.nodes:
        tree.nodes.remove(node)

    black = tree.nodes.new(type="ShaderNodeBackground")
    black.inputs[0].default_value = (0, 0, 0, 1)
    black.location = (0, 0)

    world_output = tree.nodes.new(type="ShaderNodeOutputWorld")
    world_output.location = (600, 0)

    if fill_light_fraction > 0.0:
        fill = tree.nodes.new(type="ShaderNodeBackground")
        fill.inputs[0].default_value = (1, 1, 1, 1)
        fill.inputs[1].default_value = float(fill_light_fraction) * BASE_SOLAR_ENERGY / math.pi
        fill.location = (0, -200)
        light_path = tree.nodes.new(type="ShaderNodeLightPath")
        light_path.location = (0, 200)
        mix = tree.nodes.new(type="ShaderNodeMixShader")
        mix.location = (300, 0)
        links.new(light_path.outputs["Is Camera Ray"], mix.inputs[0])
        links.new(fill.outputs[0], mix.inputs[1])
        links.new(black.outputs[0], mix.inputs[2])
        links.new(mix.outputs[0], world_output.inputs[0])
        print(f"[World] fill light at {fill_light_fraction:g} of solar irradiance, black sky for camera rays")
    else:
        links.new(black.outputs[0], world_output.inputs[0])

    # Remove all lights except SunLight
    for obj in list(bpy.data.objects):
        if obj.type == 'LIGHT' and obj.name != "SunLight":
            bpy.data.objects.remove(obj, do_unlink=True)
            print(f"Removed extra light: {obj.name}")
 

def get_satellite_object(preferred_name: str | None = None):
    """Find the satellite object, or None.

    Tries preferred_name, then 'RSO'/'Cassini'/'Sentinel-6', then a
    case-insensitive substring match.
    """
    candidates = []
    if preferred_name:
        candidates.append(preferred_name)
    candidates.extend(["RSO", "Cassini", "Sentinel-6"])

    # exact matches first
    for name in candidates:
        obj = bpy.data.objects.get(name)
        if obj:
            return obj

    # case-insensitive substring fallback
    lower_candidates = [c.lower() for c in candidates]
    for obj in bpy.data.objects:
        on = obj.name.lower()
        for cand in lower_candidates:
            if cand in on:
                return obj

    return None

def render_satellite_lighting_variants(
    sat_name: str = "RSO",
    earth_name: str = "Earth",
    cam_name: str = "LightingCam",
    output_dir: str = "//renders/lighting_variants",
    conditions: tuple[str, ...] = ("frontlit", "sidelit", "toplit", "rimlit"),
    cam_distance_m: float = 50.0,
    earth_distance_km: float = 20000.0,
    earth_yaw_deg: float = 20.0,
    resolution_x: int = 640,
    resolution_y: int = 640,
    isolate: bool = False
) -> None:
    """Render the satellite at the origin under several lighting conditions.

    Earth land sits in the background; emits one PNG per condition (640x640 by
    default). Static sun_dir push via set_object_sun_dir_vector; restores
    camera, Earth, SunLight, and render settings on exit.
    """
    import os
    import bpy
    from mathutils import Vector
    from import_objects import setup_sun_light
    from utils import km_to_BU, meters_to_BU, MEAN_SUN_DISTANCE_KM, BASE_SOLAR_ENERGY

    scene = bpy.context.scene

    # Ensure output dir
    os.makedirs(bpy.path.abspath(output_dir), exist_ok=True)

    # Cache render settings
    orig_engine = scene.render.engine
    orig_res_x = scene.render.resolution_x
    orig_res_y = scene.render.resolution_y
    orig_res_percent = scene.render.resolution_percentage
    orig_filepath = scene.render.filepath
    orig_image_format = scene.render.image_settings.file_format

    # Prepare objects
    sat_obj = bpy.data.objects.get(sat_name)
    earth_obj = bpy.data.objects.get(earth_name)

    # Create or fetch camera
    created_cam = False
    cam_obj = bpy.data.objects.get(cam_name)
    if cam_obj is None:
        cam_data = bpy.data.cameras.new(cam_name)
        cam_obj = bpy.data.objects.new(cam_name, cam_data)
        bpy.context.collection.objects.link(cam_obj)
        created_cam = True

    # Ensure SunLight exists and clear animation data
    sun = setup_sun_light()
    try:
        sun.animation_data_clear()
    except Exception:
        pass
    try:
        sun.data.animation_data_clear()
    except Exception:
        pass

    # cache transforms (objects may be missing; handle gracefully)
    earth_loc = earth_obj.location.copy() if earth_obj else None
    try:
        earth_rot = earth_obj.rotation_quaternion.copy()
    except Exception:
        earth_rot = earth_obj.rotation_euler.to_quaternion().copy() if earth_obj else None

    cam_loc = cam_obj.location.copy()
    try:
        cam_rot = cam_obj.rotation_quaternion.copy()
    except Exception:
        cam_rot = cam_obj.rotation_euler.to_quaternion().copy()

    # Cache camera clip values
    cam_clip_start = getattr(cam_obj.data, 'clip_start', None)
    cam_clip_end = getattr(cam_obj.data, 'clip_end', None)

    sun_rot = sun.rotation_quaternion.copy()
    sun_energy = sun.data.energy

    # Satellite object and transform cache (so we can rotate temporarily)
    sat_obj = get_satellite_object(sat_name)
    sat_orig_matrix = sat_obj.matrix_world.copy() if sat_obj else None

    # Cache hide_render flags if we will toggle isolation
    hide_flags = {obj.name: obj.hide_render for obj in bpy.data.objects}

    # Cache original scene camera to restore later
    orig_scene_camera = scene.camera

    # Set render engine and resolution for the shots
    scene.render.engine = 'CYCLES'
    scene.render.resolution_x = resolution_x
    scene.render.resolution_y = resolution_y
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    # Convert distances
    cam_dist_bu = meters_to_BU(cam_distance_m)
    earth_dist_bu = km_to_BU(earth_distance_km)

    # Work in try/finally to restore state
    try:
        # Camera setup: place on +Y axis looking at origin
        cam_obj.location = Vector((0.0, cam_dist_bu, 0.0))
        cam_obj.rotation_mode = 'QUATERNION'
        cam_obj.rotation_quaternion = (Vector((0, 0, 0)) - cam_obj.location).to_track_quat('-Z', 'Y')
        # Deep-space clip settings
        cam_obj.data.clip_start = 0.001
        cam_obj.data.clip_end = max(1e5, cam_obj.location.length * 10.0)
        # Make this the active camera for rendering
        scene.camera = cam_obj

        # Position Earth behind satellite along camera forward
        fwd = (Vector((0, 0, 0)) - cam_obj.location).normalized()
        if earth_obj:
            # Earth behind the satellite along camera forward
            earth_obj.location = Vector((0, 0, 0)) + fwd * earth_dist_bu
            earth_obj.hide_render = False
            earth_obj.hide_viewport = False
            # yaw around local Z, no pitch/roll
            earth_obj.rotation_mode = 'QUATERNION'
            yaw_rad = (earth_yaw_deg / 180.0) * 3.141592653589793
            earth_obj.rotation_quaternion = mathutils.Quaternion((0, 0, 1), yaw_rad)
            print(f"[LightingVariants] Earth set to {tuple(earth_obj.location)}; cam {tuple(cam_obj.location)}; fwd {tuple(fwd)}")

        # Optional isolation
        if isolate:
            for obj in bpy.data.objects:
                obj.hide_render = (obj.name not in {sat_name, earth_name, 'SunLight'})

        # Precompute vectors
        right = fwd.cross(Vector((0, 0, 1))).normalized()

        for cond in conditions:
            if cond == 'frontlit':
                sun_dir_world = -fwd
            elif cond == 'sidelit':
                sun_dir_world = right
            elif cond == 'toplit':
                sun_dir_world = Vector((0, 0, 1))
            elif cond == 'rimlit':
                sun_dir_world = fwd
            elif cond == 'softfront':
                # Sun 35 degrees off the camera axis
                sun_dir_world = -cam_dir_with_phase(fwd, 145.0, 0.0)
            elif cond == 'softside':
                # Sun 65 degrees off the camera axis, azimuth 70
                sun_dir_world = -cam_dir_with_phase(fwd, 115.0, 70.0)
            elif cond == 'softrim':
                # Sun 85 degrees off the camera axis, azimuth 45
                sun_dir_world = -cam_dir_with_phase(fwd, 95.0, 45.0)
            else:
                print(f"[LightingVariants] Unknown condition '{cond}', skipping")
                continue

            # sun_dir_world points toward the Sun; the lamp shines along its -Z
            sun.rotation_mode = 'QUATERNION'
            sun.rotation_quaternion = (-sun_dir_world).to_track_quat('-Z', 'Y')

            # nominal inverse-square energy (constant here)
            try:
                sun.data.energy = BASE_SOLAR_ENERGY * (MEAN_SUN_DISTANCE_KM / MEAN_SUN_DISTANCE_KM) ** 2
            except Exception:
                pass

            # push Hapke sun_dir to Earth and clouds
            try:
                set_object_sun_dir_vector(earth_name, list(sun_dir_world))
                clouds = bpy.data.objects.get("clouds")
                if clouds:
                    set_object_sun_dir_vector("clouds", list(sun_dir_world))
            except Exception as e:
                print(f"[LightingVariants] sun_dir push warning: {e}")

            # 'softfront' preview: spin the satellite 50 deg about world Z for a better angle
            if cond == 'softfront' and sat_obj is not None:
                try:
                    import math
                    angle = math.radians(50.0)
                    rot_mat = mathutils.Matrix.Rotation(angle, 4, 'Z')
                    # premultiply matrix_world to rotate in world space
                    sat_obj.matrix_world = rot_mat @ sat_obj.matrix_world
                except Exception as e:
                    print(f"[LightingVariants] failed to rotate satellite for 'softfront': {e}")

            # Render
            scene.render.filepath = os.path.join(bpy.path.abspath(output_dir), f"{cond}.png")
            bpy.context.view_layer.update()
            bpy.ops.render.render(write_still=True)
            print(f"[Lighting] {cond}: cam_dist={cam_obj.location.length:.3f} BU, earth_loc={tuple(earth_obj.location) if earth_obj else None})")

    finally:
        # restore Earth
        if earth_obj and earth_loc is not None:
            try:
                earth_obj.location = earth_loc
            except Exception:
                pass
            try:
                if earth_rot is not None:
                    earth_obj.rotation_quaternion = earth_rot
            except Exception:
                pass

        # Restore camera
        try:
            cam_obj.location = cam_loc
            cam_obj.rotation_mode = 'QUATERNION'
            cam_obj.rotation_quaternion = cam_rot
            if cam_clip_start is not None:
                cam_obj.data.clip_start = cam_clip_start
            if cam_clip_end is not None:
                cam_obj.data.clip_end = cam_clip_end
        except Exception:
            pass

        # remove the camera if we created it
        if created_cam:
            try:
                scene.camera = orig_scene_camera
                bpy.data.objects.remove(cam_obj, do_unlink=True)
            except Exception:
                pass
        else:
            scene.camera = orig_scene_camera

        # Restore Sun
        try:
            sun.rotation_mode = 'QUATERNION'
            sun.rotation_quaternion = sun_rot
            sun.data.energy = sun_energy
        except Exception:
            pass

        # restore satellite transform if we changed it
        try:
            if sat_obj is not None and sat_orig_matrix is not None:
                sat_obj.matrix_world = sat_orig_matrix
        except Exception:
            pass

        # Restore hide_render flags
        try:
            for name, flag in hide_flags.items():
                obj = bpy.data.objects.get(name)
                if obj is not None:
                    obj.hide_render = flag
        except Exception:
            pass

        # Restore render settings
        scene.render.engine = orig_engine
        scene.render.resolution_x = orig_res_x
        scene.render.resolution_y = orig_res_y
        scene.render.resolution_percentage = orig_res_percent
        scene.render.filepath = orig_filepath
        scene.render.image_settings.file_format = orig_image_format

    print("Render background set to solid black for Cycles and all extra lights removed.")


def render_softlit_variants(
    sat_name: str = "RSO",
    earth_name: str = "Earth",
    cam_name: str = "LightingCam",
    output_dir: str = "//renders/lighting_variants",
    conditions: tuple[str, ...] = ("softfront", "softside", "softrim"),
    cam_distance_m: float = 50.0,
    earth_distance_km: float = 20000.0,
    earth_yaw_deg: float = 20.0,
    resolution_x: int = 640,
    resolution_y: int = 640,
    isolate: bool = False
) -> None:
    """render_satellite_lighting_variants with soft presets (mostly lit, gentle
    shadows instead of a hard day/night split)."""
    return render_satellite_lighting_variants(
        sat_name=sat_name,
        earth_name=earth_name,
        cam_name=cam_name,
        output_dir=output_dir,
        conditions=conditions,
        cam_distance_m=cam_distance_m,
        earth_distance_km=earth_distance_km,
        earth_yaw_deg=earth_yaw_deg,
        resolution_x=resolution_x,
        resolution_y=resolution_y,
        isolate=isolate,
    )

def configure_render_settings(force_cpu_for_osl=True, render_engine=None, compute_backend=None):
    """Configure Cycles render settings: device, format, sampling. Resolution is left as set
    by the camera setup from the run config.

    force_cpu_for_osl: pin to CPU since OSL shaders only run on CPU.
    """
    scene = bpy.context.scene

    engine = str(render_engine).upper() if render_engine else 'CYCLES'
    if engine not in ('CYCLES', 'BLENDER_EEVEE', 'BLENDER_EEVEE_NEXT'):
        engine = 'CYCLES'
    scene.render.engine = engine
    if engine == 'CYCLES':
        # OSL must be on for the Hapke .osl SCRIPT nodes to run
        try:
            scene.cycles.shading_system = True
        except Exception:
            pass

        cycles_prefs = bpy.context.preferences.addons['cycles'].preferences
        cycles_prefs.get_devices()  # refresh device list

        found_gpu = False
        for device in cycles_prefs.devices:
            if 'NVIDIA' in device.name:
                device.use = True
                found_gpu = True
                print(f"Enabled GPU: {device.name}")

        # OSL is CPU-only
        if force_cpu_for_osl:
            scene.cycles.device = 'CPU'
            print("[INFO] Using CPU because OSL shader is active.")
        else:
            scene.cycles.device = 'GPU' if found_gpu else 'CPU'

        try:
            if compute_backend:
                cycles_prefs.compute_device_type = compute_backend
            else:
                cycles_prefs.compute_device_type = 'OPTIX' if 'OPTIX' in cycles_prefs.compute_device_type else 'CUDA'
            print(f"Using {cycles_prefs.compute_device_type} for rendering.")
        except Exception as e:
            print(f"[Error] Failed to set compute device type: {e}")

    # exact 640x640
    scene.render.resolution_percentage = 100

    # PNG, 8-bit RGB
    scene.render.image_settings.file_format = 'PNG'  
    scene.render.image_settings.color_depth = '8'    # 8-bit
    scene.render.image_settings.color_mode = 'RGB'   # RGB only

    # solid black background
    scene.render.film_transparent = False  

    # sampling & denoising
    if engine == 'CYCLES':
        cycles = scene.cycles
        cycles.samples = 128  # denoiser compensates; ~identical to 256
        cycles.use_adaptive_sampling = True  # early-stop converged pixels
        cycles.adaptive_threshold = 0.01  # lower = stricter
        cycles.use_denoising = True
        denoisers = {item.identifier for item in cycles.bl_rna.properties['denoiser'].enum_items}
        if compute_backend and compute_backend.upper() == 'OPTIX' and 'OPTIX' in denoisers:
            cycles.denoiser = 'OPTIX'
        else:
            if compute_backend and compute_backend.upper() == 'OPTIX':
                print("[Render] OptiX denoiser not available on this node; using OpenImageDenoise")
            cycles.denoiser = 'OPENIMAGEDENOISE'

        # keep the scene resident on the device between frames (skip the per-frame re-upload).
        # The property is on scene.render: Cycles' own settings have no such property, so
        # setting it on scene.cycles was silently ignored and every frame re-uploaded the whole
        # scene (~6 of ~11.5 s per frame with the Earth on, RTX 3090; pixels unchanged).
        scene.render.use_persistent_data = True

        # light paths tuned for space scenes (no glass/water/volumes)
        cycles.max_bounces = 6
        cycles.diffuse_bounces = 3
        cycles.glossy_bounces = 4  # specular satellite panels
        cycles.transmission_bounces = 2
        cycles.volume_bounces = 0

        cycles.use_soft_shadows = True

        if bpy.context.scene.cycles.device == 'GPU':
            bpy.context.scene.cycles.use_auto_tile = True
            bpy.context.scene.cycles.tile_size = 256  # larger tiles for H200 80GB VRAM

        print(f"Render settings configured: Cycles, 640x640 resolution, using {'GPU' if found_gpu else 'CPU'}.")
    else:
        print(f"Render settings configured: {engine}, 640x640 resolution.")
