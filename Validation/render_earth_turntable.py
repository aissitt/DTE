#!/usr/bin/env python3
"""Coarse visual check of the Earth: a spin video and an orbit video.

spin:  camera and Sun fixed at a 90 degree phase, Earth (its clouds and Atmo
       children turn with it) turns once, so every longitude crosses day,
       terminator and night.
orbit: Earth and Sun fixed, camera circles Earth in the plane holding the Sun
       and the pole, so the video passes full, half and new phase and both poles.

A gray diffuse probe sphere lit only by the Sun lamp sits beside Earth. The
Earth, cloud and atmosphere shaders are driven by their sun_dir input and the
probe by the lamp (aimed as animation_core aims it), so the probe's lit side
must match Earth's.

    blender -b Scene/programmatic_setup.blend -P Validation/render_earth_turntable.py -- \
        --project_root <repo> --output_dir <dir> --mode spin
"""
import os
import sys
import math
import argparse

import numpy as np
import bpy
import mathutils

script_dir = os.path.dirname(os.path.abspath(__file__))
scene_dir = os.path.join(os.path.dirname(script_dir), "Scene")
if scene_dir not in sys.path:
    sys.path.insert(0, scene_dir)


def parse_args():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--project_root", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--mode", choices=["spin", "orbit"], required=True)
    p.add_argument("--frames", type=int, default=120)
    p.add_argument("--width", type=int, default=1600)
    p.add_argument("--height", type=int, default=900)
    p.add_argument("--distance_km", type=float, default=60000.0)
    p.add_argument("--phase_deg", type=float, default=90.0)
    p.add_argument("--elevation_deg", type=float, default=20.0)
    p.add_argument("--start_time", default="2025-02-08 08:46:03")
    p.add_argument("--hide_atmo", action="store_true")
    p.add_argument("--hide_clouds", action="store_true")
    p.add_argument("--no_probe", action="store_true")
    return p.parse_args(argv)


def earth_to_sun_dir(start_time):
    from skyfield.api import load
    from utils import load_ephemeris
    ts = load.timescale()
    ymd = list(map(int, start_time.split(" ")[0].split("-")))
    hms = list(map(float, start_time.split(" ")[1].split(":")))
    t = ts.utc(*ymd, *hms)
    earth, sun, _ = load_ephemeris()
    v = (sun.at(t) - earth.at(t)).position.km
    return v / np.linalg.norm(v), float(np.linalg.norm(v))


def unit(v):
    return v / np.linalg.norm(v)


def camera_rotation(d, right):
    up = np.cross(d, right)
    m = mathutils.Matrix((right, up, d)).transposed()
    return m.to_quaternion()


def make_probe(center, radius):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=96, ring_count=48, radius=radius,
                                         location=tuple(center))
    probe = bpy.context.active_object
    probe.name = "SunProbe"
    bpy.ops.object.shade_smooth()
    mat = bpy.data.materials.new("SunProbeMat")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    for n in list(nodes):
        nodes.remove(n)
    bsdf = nodes.new("ShaderNodeBsdfDiffuse")
    bsdf.inputs["Color"].default_value = (0.5, 0.5, 0.5, 1.0)
    out = nodes.new("ShaderNodeOutputMaterial")
    mat.node_tree.links.new(bsdf.outputs[0], out.inputs[0])
    probe.data.materials.append(mat)
    return probe


def main():
    args = parse_args()
    out_dir = os.path.join(args.output_dir, args.mode)
    os.makedirs(out_dir, exist_ok=True)

    import scene_setup
    cfg = {
        "project_root": args.project_root,
        "use_brdf": True,
        "use_gpu": True,
        "compute_backend": "OPTIX",
        "render_engine": "CYCLES",
        "RSO_name": "Jason-1",
        "orbit_radius_km": 7090.0,
        "start_time": args.start_time,
        "orbit_inclination": 0.0,
    }
    if args.hide_atmo:
        cfg["hide_atmosphere"] = True
    if args.hide_clouds:
        cfg["hide_clouds"] = True
    scene_setup.main(cfg)

    from utils import km_to_BU, earth_rotation_quaternion, MEAN_SUN_DISTANCE_KM, BASE_SOLAR_ENERGY, clear_sunlight
    from import_objects import setup_sun_light
    from rendering_utils import set_object_sun_dir_vector, set_object_sun_irradiance

    earth = bpy.data.objects["Earth"]
    keep = {"Earth", "clouds", "Atmo"}
    for o in bpy.data.objects:
        if o.name not in keep and o.type != 'LIGHT':
            o.hide_render = True

    s, sun_dist_km = earth_to_sun_dir(args.start_time)
    clear_sunlight()
    lamp = setup_sun_light()
    if lamp.animation_data:
        lamp.animation_data_clear()
    if lamp.data.animation_data:
        lamp.data.animation_data_clear()
    lamp.rotation_mode = 'QUATERNION'
    lamp.rotation_quaternion = mathutils.Vector((-s).tolist()).to_track_quat('-Z', 'Y')
    lamp.data.energy = BASE_SOLAR_ENERGY * (MEAN_SUN_DISTANCE_KM / sun_dist_km) ** 2
    for name in ["Earth", "clouds", "Atmo"]:
        set_object_sun_dir_vector(name, s.tolist())
        set_object_sun_irradiance(name, sun_dist_km)

    q0 = mathutils.Quaternion(earth_rotation_quaternion(args.start_time))
    earth.animation_data_clear()
    earth.rotation_mode = 'QUATERNION'
    earth.rotation_quaternion = q0

    center = np.array(earth.location)
    r_bu = km_to_BU(6371.0)
    dist_bu = km_to_BU(args.distance_km)
    z = np.array([0.0, 0.0, 1.0])
    p = unit(z - z.dot(s) * s)
    orbit_normal = unit(np.cross(s, p))

    if args.mode == "spin":
        ph = math.radians(args.phase_deg)
        side = unit(np.cross(p, s))
        base = unit(math.cos(ph) * s + math.sin(ph) * side)
        el = math.radians(args.elevation_deg)
        d_fixed = unit(math.cos(el) * base + math.sin(el) * p)
        right_fixed = np.cross(s, d_fixed)
        right_fixed = unit(right_fixed) if np.linalg.norm(right_fixed) > 1e-6 else orbit_normal
        views = [(d_fixed, right_fixed)] * args.frames
    else:
        views = []
        for i in range(args.frames):
            th = 2.0 * math.pi * i / args.frames
            views.append((unit(math.cos(th) * s + math.sin(th) * p), orbit_normal))

    cam_data = bpy.data.cameras.new("TurntableCam")
    cam = bpy.data.objects.new("TurntableCam", cam_data)
    bpy.context.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    cam_data.sensor_fit = 'HORIZONTAL'
    cam_data.sensor_width = 36.0
    half_w = 2.15 * r_bu
    cam_data.lens = 18.0 * dist_bu / half_w
    cam_data.clip_start = km_to_BU(1.0)
    cam_data.clip_end = km_to_BU(1_000_000)

    probe = None
    if not args.no_probe:
        probe = make_probe(center, 0.3 * r_bu)

    scene = bpy.context.scene
    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.view_settings.view_transform = 'Standard'
    scene.view_settings.look = 'None'
    scene.view_settings.exposure = 0.0
    scene.render.use_persistent_data = True

    print(f"[Turntable] mode={args.mode} frames={args.frames} "
          f"sun={np.round(s, 4).tolist()} lens={cam_data.lens:.1f}mm dist={args.distance_km:.0f}km")
    for i, (d, right) in enumerate(views):
        if args.mode == "spin":
            earth.rotation_quaternion = q0 @ mathutils.Quaternion((0.0, 0.0, 1.0), 2.0 * math.pi * i / args.frames)
        cam.location = tuple(center + d * dist_bu)
        cam.rotation_mode = 'QUATERNION'
        cam.rotation_quaternion = camera_rotation(d, right)
        if probe is not None:
            probe.location = tuple(center + right * 1.75 * r_bu)
        scene.render.filepath = os.path.join(out_dir, f"frame_{i:04d}.png")
        bpy.context.view_layer.update()
        bpy.ops.render.render(write_still=True)
        print(f"[Turntable] {i + 1}/{args.frames}")


if __name__ == "__main__":
    main()
