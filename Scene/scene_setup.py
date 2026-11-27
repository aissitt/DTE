import sys
import bpy

import os
import json
from pathlib import Path

script_dir = os.path.dirname(bpy.data.filepath)
if script_dir not in sys.path:
    sys.path.append(script_dir)

from config_loader import load_run_config, parse_cli_overrides
from utils import clear_scene
from rendering_utils import configure_render_settings, set_black_render_background
from camera_utils import setup_chaser_camera, create_hilmi_cameras, export_hilmi_cameras_lvlh
from import_objects import (
    import_and_rescale_satellite, import_earth_relative_to_rso, setup_moon_relative_to_rso,
    soften_satellite_materials, set_texture_fallback_color, setup_star_dome_in_scene,
    apply_spacecraft_materials,
    setup_sun_light,
)
from shaders import (
    setup_realistic_earth_shader, setup_earth_principled_shader,
    setup_cloud_shader, setup_cloud_principled_shader, setup_atmosphere_shader,
)

# ============================
# UNIT SCALE: 1 BU = 10,000 m
# ============================

# defaults live in config.json / CLI; main() sets these at runtime, None until then
CHASER_OFFSET_M = None
CAMERA_NAME = None

# =========================
# RENDER SETTINGS
# =========================

def _apply_camera_preset(merged):
    """If merged has 'camera_preset', load it from configs/cameras.json and apply the
    sensor (resolution + lens/sensor) to the chaser camera. Lets any mode pick a cam,
    mirroring CAD/Sat_Dimensions.json for sensors."""
    name = merged.get("camera_preset")
    if not name:
        return
    import math as _math
    root = merged.get("project_root")
    path = Path(root) / "configs" / "cameras.json" if root else None
    try:
        preset = json.loads(path.read_text()).get(name, {}) if path else {}
    except Exception as e:
        print(f"[Camera] could not load preset '{name}': {e}")
        return
    if not preset:
        print(f"[Camera] preset '{name}' not found")
        return
    cam = bpy.data.objects.get(merged.get("chaser_name", "Chaser Cam"))
    if cam is None:
        return
    scene = bpy.context.scene
    rx = int(preset.get("resolution_x", scene.render.resolution_x))
    ry = int(preset.get("resolution_y", scene.render.resolution_y))
    scene.render.resolution_x = rx
    scene.render.resolution_y = ry
    scene.render.resolution_percentage = 100
    d = cam.data
    d.sensor_fit = "HORIZONTAL"
    focal = preset.get("focal_length_mm")
    pitch = preset.get("pixel_pitch_um")
    if focal and pitch:
        d.lens = float(focal); d.sensor_width = rx * float(pitch) / 1000.0
    elif preset.get("lens_mm") and preset.get("sensor_width_mm"):
        d.lens = float(preset["lens_mm"]); d.sensor_width = float(preset["sensor_width_mm"])
    elif focal and preset.get("ffov_across_deg"):
        d.lens = float(focal)
        d.sensor_width = 2.0 * float(focal) * _math.tan(_math.radians(float(preset["ffov_across_deg"])) / 2.0)
    print(f"[Camera] preset '{name}': {rx}x{ry}, lens {d.lens:.2f}mm, sensor {d.sensor_width:.2f}mm")


def main(cfg: dict = None):
    """Main function to set up the scene.

    If cfg is None, reads command-line args and/or falls back to config.json in the repo root.
    """
    global CHASER_OFFSET_M, CAMERA_NAME

    cli_cfg = parse_cli_overrides('Scene setup')
    project_root = cli_cfg.get('project_root')
    if not project_root and cli_cfg.get('blend_file'):
        project_root = str(Path(cli_cfg['blend_file']).resolve().parent)
    if not project_root:
        try:
            if bpy.data.filepath:
                project_root = bpy.path.abspath('//')
        except Exception:
            project_root = None
    merged = load_run_config(cfg=cfg, cli_cfg=cli_cfg, project_root=project_root,
                             config_path=cli_cfg.get('config'))

    # Now run the original setup using merged config
    clear_scene()

    orbit_radius_km = float(merged.get('orbit_radius_km'))
    start_time = merged.get('start_time')
    orbit_inclination = float(merged.get('orbit_inclination'))
    RSO_name = merged.get('RSO_name')

    CHASER_OFFSET_M = float(merged.get('delta_x', 20))
    CAMERA_NAME = merged.get('chaser_name', 'Chaser Cam')

    # pass the active run's labeling.dte so segmented-vs-textured honors this config
    _lbl = merged.get("labeling", {}) if isinstance(merged.get("labeling"), dict) else {}
    _lbl_dte = _lbl.get("dte", _lbl) if isinstance(_lbl, dict) else {}
    rso_root = import_and_rescale_satellite(RSO_name, location=(0, 0, 0), label_cfg=_lbl_dte)
    if rso_root and bool(merged.get("debug_texture_fallback", False)):
        set_texture_fallback_color(rso_root, color=(0.0, 1.0, 0.0, 1.0))
    if rso_root and bool(merged.get("spacecraft_materials", True)):
        apply_spacecraft_materials(rso_root, RSO_name)
    if bool(merged.get("disable_reflective_sat_materials", False)):
        soften_satellite_materials(rso_root)
    # skip the close-inspection accuracy report for SDA/ephemeris mode: the target sits at
    # km range there (the report would spuriously flag "target too large") and the camera is
    # reconfigured by the sensor preset right below
    _is_sda = str(merged.get("inspection_orbit", "")).upper() == "EPHEMERIS_CSV"
    setup_chaser_camera(RSO_name, validate=not _is_sda, cfg=merged)
    # apply a camera preset from configs/cameras.json if one is selected (any mode)
    _apply_camera_preset(merged)
    # Dual-camera setup: when render_config.dual_camera_setup is True, also
    # import a chaser CAD mesh and create the RSO V-bar camera. The actual
    # per-frame positioning + render pass is handled in animation_core.
    if bool(merged.get("dual_camera_setup", False)):
        try:
            from dual_camera import setup_chaser_mesh, setup_rso_cam
            _proj = merged.get("project_root") or str(Path(__file__).resolve().parents[1])
            setup_chaser_mesh(merged, _proj)
            setup_rso_cam(merged)
        except Exception as _e:
            print(f"[dual_camera] WARNING: setup failed: {_e}")
    if merged.get("hilmi_cameras", {}).get("enable", False):
        print("[HILMI] Creating stationary HIL-MI cameras...")
        create_hilmi_cameras(merged, rso_name=RSO_name)
        # Force depsgraph update so matrix_world is current before export
        bpy.context.view_layer.update()
        if merged.get("hilmi_cameras", {}).get("export", False):
            vc = bool(merged.get("hilmi_cameras", {}).get("vision_convention", True))
            print(f"[HILMI] Exporting LVLH poses (vision_convention={vc})...")
            export_hilmi_cameras_lvlh(merged, rso_name=RSO_name, vision_convention=vc)
    # Earth-disable gate: object-centric / black-space renders (e.g. the TURNTABLE
    # mode for GT-pose splat fits) skip Earth, Moon, clouds and atmosphere entirely,
    # leaving only the RSO + Sun against set_black_render_background() below.
    enable_earth = bool(merged.get("enable_earth", True))
    if enable_earth:
        import_earth_relative_to_rso(orbit_radius_km, start_time, orbit_inclination)
    else:
        print("[Earth] enable_earth=false -> black-space scene (no Earth/Moon/clouds/atmo)")
    use_brdf = bool(merged.get("use_brdf", True))
    if enable_earth:
        if use_brdf:
            setup_realistic_earth_shader()
            setup_cloud_shader()
            setup_atmosphere_shader()
        else:
            setup_earth_principled_shader()
            setup_cloud_principled_shader()
        # builds the Moon and its shader (once; it was rebuilt here a second time)
        setup_moon_relative_to_rso(orbit_radius_km, start_time, orbit_inclination, use_brdf=use_brdf)
        # Render switches: hide_atmosphere and hide_clouds. The principled fallback
        # has no atmosphere model.
        hide_atmo = not use_brdf or bool(merged.get("hide_atmosphere", False))
        for name, hide in (("Atmo", hide_atmo), ("clouds", bool(merged.get("hide_clouds", False)))):
            obj = bpy.data.objects.get(name)
            if obj is not None and hide:
                obj.hide_render = True
                obj.hide_viewport = True
                print(f"[{name}] hidden from render")
        # no clouds drawn, so no cloud shadows: the ground shader reads the cloud map on
        # its own, so cut that link and feed it an empty map
        earth_obj = bpy.data.objects.get("Earth")
        if use_brdf and bool(merged.get("hide_clouds", False)) and earth_obj and earth_obj.data.materials:
            nt = earth_obj.data.materials[0].node_tree
            script = next((n for n in nt.nodes if n.type == "SCRIPT" and "cloud_shadow_map" in n.inputs), None)
            if script is not None:
                for link in list(script.inputs["cloud_shadow_map"].links):
                    nt.links.remove(link)
                script.inputs["cloud_shadow_map"].default_value = (0.0, 0.0, 0.0, 1.0)
    if bool(merged.get("enable_stars", False)):
        _star_cfg = merged.get("stars") if isinstance(merged.get("stars"), dict) else {}
        try:
            _cam_for_stars = bpy.data.objects.get(merged.get("chaser_name", "Chaser Cam"))
            setup_star_dome_in_scene(
                mag_limit=float(_star_cfg.get("mag_limit", 6.0)),
                radius_km=float(_star_cfg.get("radius_km", 1_000_000)),
                proto_radius=float(_star_cfg.get("proto_radius", 0.02)),
                emission_strength=float(_star_cfg.get("emission_strength", 115.0)),
                modulate_by_distance=bool(_star_cfg.get("modulate_by_distance", False)),
                bins=int(_star_cfg.get("bins", 6)),
                include_magnitude=bool(_star_cfg.get("include_magnitude", False)),
                max_emission_multiplier=float(_star_cfg.get("max_emission_multiplier", 10.0)),
                brightness_mode=str(_star_cfg.get("brightness_mode", "magnitude")),
                catalog_out_path=_star_cfg.get("catalog_out_path"),
                mag_ref=float(_star_cfg.get("mag_ref", 0.0)),
                emission_at_ref=float(_star_cfg.get("emission_at_ref", 12.0)),
                mag_quant=float(_star_cfg.get("mag_quant", 0.1)),
                psf_target_px=float(_star_cfg.get("psf_target_px", 1.5)),
                camera=_cam_for_stars,
            )
        except Exception as _e:
            print(f"[Stars] WARNING: failed to set up star dome: {_e}")
    # Ensure a SunLight exists for immediate renders; animation may retarget it later.
    try:
        setup_sun_light()
    except Exception:
        pass
    use_gpu = bool(merged.get("use_gpu", True))
    backend = str(merged.get("compute_backend", "") or "").upper()
    # OSL can run on GPU only with OptiX; otherwise keep CPU fallback for BRDF.
    force_cpu_for_osl = (not use_gpu) or (bool(use_brdf) and backend != "OPTIX")
    configure_render_settings(
        force_cpu_for_osl=force_cpu_for_osl,
        render_engine=merged.get("render_engine", "CYCLES"),
        compute_backend=merged.get("compute_backend"),
    )
    set_black_render_background()
    


if __name__ == "__main__":
    # main() parses the CLI itself, including --config and --project_root
    main()
