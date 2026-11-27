#!/usr/bin/env python3
"""Earth look-development renders: EPIC-matched disks plus fixed far and low-orbit views.

    blender -b Scene/programmatic_setup.blend --python-exit-code 1 \
        -P Validation/render_earth_lookdev.py -- \
        --project_root <repo> --output_dir <dir> \
        [--params '{"Earth": {"land_gain": 0.7}, "all": {"aerosol_scale": 1.5}}'] \
        [--cloud_dir Validation/epic_cache/clouds] [--views epic,far,leo,moon,leo_pass]

--params sets OSL inputs by name on the Earth, clouds and Atmo script nodes ("all"
applies to every node that has the input); "hide" lists objects to leave out. EPIC frames go to <dir>/epic with the
names compare_metrics.py expects; the far and low-orbit views go to <dir>/views.
"""
import os
import sys
import json
import math
import argparse
from pathlib import Path

import numpy as np
import bpy
import mathutils

script_dir = os.path.dirname(os.path.abspath(__file__))
scene_dir = os.path.join(os.path.dirname(script_dir), "Scene")
for d in (scene_dir, script_dir):
    if d not in sys.path:
        sys.path.insert(0, d)

LOOK_TIME = "2024-02-18 08:16:46"
LEO_ALT_KM = 709.0


def parse_args():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--project_root", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--params", default="{}")
    p.add_argument("--cloud_dir", default=None)
    p.add_argument("--views", default="epic,far,leo")
    p.add_argument("--resolution", type=int, default=768)
    p.add_argument("--epic_limit", type=int, default=6)
    p.add_argument("--frames", type=int, default=240)
    return p.parse_args(argv)


def apply_params(params):
    for obj_name in ("Earth", "clouds", "Atmo"):
        obj = bpy.data.objects.get(obj_name)
        if not obj or not obj.data.materials:
            continue
        node = next((n for n in obj.data.materials[0].node_tree.nodes if n.type == 'SCRIPT'), None)
        if node is None:
            continue
        merged = dict(params.get("all", {}))
        merged.update(params.get(obj_name, {}))
        for k, v in merged.items():
            if k in node.inputs:
                node.inputs[k].default_value = v
                print(f"[Lookdev] {obj_name}.{k} = {v}")


def isolate_earth(hidden=()):
    keep = {"Earth", "clouds", "Atmo"} - set(hidden)
    for o in bpy.data.objects:
        if o.name not in keep and o.type != 'LIGHT':
            o.hide_render = True


def sun_vector_at(when):
    """Earth-to-Sun vector in km at a "YYYY-MM-DD HH:MM:SS" UTC time."""
    from utils import load_ephemeris, _skyfield_time
    t = _skyfield_time(when)
    earth, sun, _ = load_ephemeris()
    return (sun.at(t) - earth.at(t)).position.km


def sun_dir_at(when):
    v = sun_vector_at(when)
    return v / np.linalg.norm(v)


def unit(v):
    return v / np.linalg.norm(v)


def make_camera(name, lens_mm, sensor_mm=36.0):
    if name in bpy.data.objects:
        bpy.data.objects.remove(bpy.data.objects[name], do_unlink=True)
    data = bpy.data.cameras.new(name)
    cam = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(cam)
    data.lens = lens_mm
    data.sensor_width = sensor_mm
    data.sensor_fit = 'HORIZONTAL'
    data.clip_start = 0.001
    data.clip_end = 1.0e6
    return cam


def aim(cam, position, forward, up_hint):
    f = unit(forward)
    r = unit(np.cross(f, up_hint))
    u = np.cross(r, f)
    m = mathutils.Matrix((r, u, -f)).transposed()
    cam.location = tuple(position)
    cam.rotation_mode = 'QUATERNION'
    cam.rotation_quaternion = m.to_quaternion()


def render_to(path, res_x, res_y):
    scene = bpy.context.scene
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.filepath = path
    bpy.context.view_layer.update()
    bpy.ops.render.render(write_still=True)
    print(f"[Lookdev] wrote {path}")


def set_sun(s, names=("Earth", "clouds", "Atmo")):
    from rendering_utils import set_object_sun_dir_vector, set_object_sun_irradiance
    dist_km = float(np.linalg.norm(sun_vector_at(LOOK_TIME)))
    for name in names:
        set_object_sun_dir_vector(name, list(map(float, s)))
        set_object_sun_irradiance(name, dist_km)


def fixed_views(out_dir, res, kinds):
    from utils import km_to_BU, earth_rotation_quaternion
    earth = bpy.data.objects["Earth"]
    earth.rotation_mode = 'QUATERNION'
    earth.rotation_quaternion = earth_rotation_quaternion(LOOK_TIME)
    bpy.context.view_layer.update()
    c = np.array(earth.location)
    s = sun_dir_at(LOOK_TIME)
    set_sun(s)
    z = np.array([0.0, 0.0, 1.0])
    p = unit(z - z.dot(s) * s)
    q = unit(np.cross(s, p))
    re = km_to_BU(6378.137)

    if "far" in kinds:
        dist = km_to_BU(60000.0)
        cam = make_camera("LookdevFar", 18.0 * dist / (1.25 * re))
        bpy.context.scene.camera = cam
        for tag, phase in (("far_half", 90.0), ("far_crescent", 150.0)):
            ph = math.radians(phase)
            d = unit(math.cos(ph) * s + math.sin(ph) * q + 0.25 * p)
            aim(cam, c + d * dist, -d, p)
            render_to(os.path.join(out_dir, f"{tag}.png"), res, res)

    if "leo" in kinds:
        r_cam = km_to_BU(6378.137 + LEO_ALT_KM)
        dip = math.acos(re / r_cam)
        cam = make_camera("LookdevLEO", 24.0)
        bpy.context.scene.camera = cam

        def leo(tag, sza_deg, look_az_toward_sun, pitch_below_horizon_deg):
            sza = math.radians(sza_deg)
            u = unit(math.cos(sza) * s + math.sin(sza) * q)
            toward_sun_h = unit(s - s.dot(u) * u) if abs(s.dot(u)) < 0.999 else unit(np.cross(u, p))
            side_h = unit(np.cross(u, toward_sun_h))
            az = math.radians(look_az_toward_sun)
            h = math.cos(az) * toward_sun_h + math.sin(az) * side_h
            pitch = dip + math.radians(pitch_below_horizon_deg)
            f = math.cos(pitch) * h - math.sin(pitch) * u
            aim(cam, c + u * r_cam, f, u)
            render_to(os.path.join(out_dir, f"{tag}.png"), int(res * 4 / 3), res)

        leo("leo_day_horizon", 35.0, 180.0, -6.0)
        leo("leo_sunset_horizon", 92.0, 0.0, -6.0)
        leo("leo_oblique_ground", 30.0, 90.0, 25.0)
        leo("leo_glint", 25.0, 0.0, 30.0)


def leo_pass(out_dir, res, frames):
    """Forward-looking low-orbit pass from night through sunrise into day.

    The camera rides a circular orbit at LEO_ALT_KM in the plane holding the Sun,
    from solar zenith 115 to 30 degrees, looking along its velocity with the horizon
    in the upper part of the frame. The Earth turns at its sidereal rate over the
    real elapsed time of that arc.
    """
    from utils import km_to_BU, earth_rotation_quaternion
    earth = bpy.data.objects["Earth"]
    earth.rotation_mode = 'QUATERNION'
    s = sun_dir_at(LOOK_TIME)
    set_sun(s)
    z = np.array([0.0, 0.0, 1.0])
    p = unit(z - z.dot(s) * s)
    q = unit(np.cross(s, p))
    re = km_to_BU(6378.137)
    r_cam = km_to_BU(6378.137 + LEO_ALT_KM)
    dip = math.acos(re / r_cam)
    period_s = 2.0 * math.pi * math.sqrt((6378.137 + LEO_ALT_KM) ** 3 / 398600.4418)
    th0, th1 = math.radians(115.0), math.radians(30.0)
    cam = make_camera("LookdevPass", 24.0)
    bpy.context.scene.camera = cam
    pass_dir = os.path.join(out_dir, "leo_pass")
    os.makedirs(pass_dir, exist_ok=True)
    for i in range(frames):
        th = th0 + (th1 - th0) * i / max(frames - 1, 1)
        t = (th0 - th) / (2.0 * math.pi) * period_s
        earth.rotation_quaternion = earth_rotation_quaternion(LOOK_TIME, t)
        bpy.context.view_layer.update()
        c = np.array(earth.location)
        u = math.cos(th) * s + math.sin(th) * q
        vel = unit(math.sin(th) * s - math.cos(th) * q)
        pitch = dip + math.radians(6.0)
        f = math.cos(pitch) * vel - math.sin(pitch) * u
        aim(cam, c + u * r_cam, f, u)
        render_to(os.path.join(pass_dir, f"frame_{i:04d}.png"), int(res * 16 / 9), res)


def moon_view(out_dir, res):
    from utils import km_to_BU, _skyfield_time
    from moon_orientation import body_to_scene_quaternion
    moon = bpy.data.objects.get("Moon")
    if moon is None:
        return
    moon.hide_render = False
    for name in ("Earth", "clouds", "Atmo"):
        o = bpy.data.objects.get(name)
        if o:
            o.hide_render = True
    s = sun_dir_at(LOOK_TIME)
    moon.rotation_mode = 'QUATERNION'
    moon.rotation_quaternion = body_to_scene_quaternion(_skyfield_time(LOOK_TIME))
    set_sun(s, ("Moon",))
    c = np.array(moon.matrix_world.translation)
    z = np.array([0.0, 0.0, 1.0])
    p = unit(z - z.dot(s) * s)
    q = unit(np.cross(s, p))
    dist = km_to_BU(10000.0)
    cam = make_camera("LookdevMoon", 18.0 * dist / (1.3 * km_to_BU(1737.4)))
    bpy.context.scene.camera = cam
    ph = math.radians(50.0)
    d = unit(math.cos(ph) * s + math.sin(ph) * q)
    aim(cam, c + d * dist, -d, p)
    render_to(os.path.join(out_dir, "moon_phase50.png"), res, res)
    moon.hide_render = True
    for name in ("Earth", "clouds", "Atmo"):
        o = bpy.data.objects.get(name)
        if o:
            o.hide_render = False


def main():
    args = parse_args()
    root = Path(args.project_root)
    out = Path(args.output_dir)
    (out / "epic").mkdir(parents=True, exist_ok=True)
    (out / "views").mkdir(parents=True, exist_ok=True)
    params = json.loads(args.params)
    kinds = set(args.views.split(","))

    from render_epic_match import init_scene, render_epic_matched
    init_scene(str(root))
    apply_params(params)
    hidden = params.get("hide", [])
    isolate_earth(hidden)
    scene = bpy.context.scene
    scene.display_settings.display_device = 'sRGB'
    scene.view_settings.view_transform = 'Standard'
    scene.view_settings.look = 'None'
    scene.view_settings.exposure = 0.0
    scene.render.use_persistent_data = True

    if "epic" in kinds:
        cloud_dir = args.cloud_dir
        if cloud_dir and not Path(cloud_dir).is_absolute():
            cloud_dir = str(root / cloud_dir)
        with open(root / "Validation/epic_cache/metadata.json") as f:
            records = json.load(f)[:args.epic_limit]
        for rec in records:
            render_epic_matched(rec, str(out / "epic"), resolution=args.resolution,
                                ablation="lookdev", cloud_dir=cloud_dir, hide_atmo="Atmo" in hidden)
        isolate_earth(hidden)

    if kinds & {"far", "leo"}:
        fixed_views(str(out / "views"), args.resolution, kinds)
    if "moon" in kinds:
        moon_view(str(out / "views"), args.resolution)
    if "leo_pass" in kinds:
        leo_pass(str(out / "views"), args.resolution, args.frames)
    with open(out / "params.json", "w") as f:
        json.dump(params, f, indent=2)


if __name__ == "__main__":
    main()
