"""The DTE run-config schema: one description of every user-facing key.

Each property carries its JSON Schema type and range plus DTE annotations that the CLI
and any generated front-end read:

    default              the value a run gets from the shipped repo config (or, for keys
                         the repo config does not set, from the code)
    x-dte-code-default   the value the pipeline code falls back to when the key is absent
                         from the merged config; only written where it differs from default
    x-dte-units          physical units
    x-dte-group          the section a form or panel shows the key under
    x-dte-advanced       hidden behind an "advanced" toggle
    x-dte-show-if        {key: value or [values]}: only relevant when the condition holds
    x-dte-choices-from   glob patterns, relative to the repo root, that list valid values

The schema is structural. Cross-field rules (a tumble with zero rates, a backend that
drops OSL to the CPU) live in dte.lint, where they can give a useful message.
"""

import json
import math

GROUPS = [
    "Target", "Orbit", "Inspection pattern", "Attitude", "Timing", "Camera",
    "Monitoring cameras", "Scene and lighting", "Render", "Labels and exports",
    "Output", "Turntable", "Ephemeris (SDA)", "Multi-orbit", "Paths", "Coverage and scoring",
]

_MISSING = object()
GOLDEN = (1.0 + math.sqrt(5.0)) / 2.0
INSPECTION = ["COPLANAR", "VBAR", "NMC", "CORKSCREW"]


def _p(type_, default=_MISSING, title=None, desc=None, units=None, group=None, advanced=False,
       show_if=None, code=_MISSING, **extra):
    out = {"type": type_}
    if title:
        out["title"] = title
    if desc:
        out["description"] = desc
    if default is not _MISSING:
        out["default"] = default
    if code is not _MISSING and code != default:
        out["x-dte-code-default"] = code
    if units:
        out["x-dte-units"] = units
    if group:
        out["x-dte-group"] = group
    if advanced:
        out["x-dte-advanced"] = True
    if show_if:
        out["x-dte-show-if"] = show_if
    out.update(extra)
    return out


def _obj(props, **kw):
    return _p("object", properties=props, additionalProperties=True, **kw)


def _attitude(mode, key, title, units, desc=None):
    return key, _p("number", 0.0, title, desc, units, "Attitude", show_if={"rso_attitude_mode": mode})


CAMERA = _obj({
    "lens_mm": _p("number", 50.0, "Focal length", units="mm", exclusiveMinimum=0),
    "sensor_width_mm": _p("number", 36.0, "Sensor width", "The sensor is square; the vertical field of view "
                          "follows from the aspect ratio of the resolution.", "mm", exclusiveMinimum=0),
    "clip_start_m": _p("number", 0.1, "Near clip", units="m", exclusiveMinimum=0, **{"x-dte-advanced": True}),
    "clip_end_km": _p("number", 100000, "Far clip", "Must reach past the far limb of the Earth or the Earth "
                      "disk is cut off.", "km", exclusiveMinimum=0, **{"x-dte-advanced": True}),
    "resolution_x": _p("integer", 640, "Width", units="px", minimum=16),
    "resolution_y": _p("integer", 640, "Height", "Defaults to the width when absent.", "px", minimum=16),
    "pointing_error": {"$ref": "#/$defs/pointing_error"},
}, title="Chaser camera", group="Camera")

POINTING_ERROR = _obj({
    "enabled": _p("boolean", False, "Enable pointing error"),
    "rate_deg_s": _p("number", 0.002, "Wave rate", units="deg/s", minimum=0),
    "amplitude_deg": _p("number", 0.05, "Amplitude", units="deg", minimum=0),
    "axis": _p("string", "pan", "Axis", enum=["pan", "tilt", "both", "wander"]),
    "phase_deg": _p("number", 0.0, "Phase", units="deg"),
    "tilt_amplitude_deg": _p(["number", "null"], None, "Tilt amplitude (wander)",
                             "Defaults to the pan amplitude.", "deg"),
    "tilt_phase_deg": _p("number", 0.0, "Tilt phase (wander)", units="deg"),
    "tilt_rate_ratio": _p("number", GOLDEN, "Tilt rate ratio (wander)",
                          "Irrational by default so the two waves never resynchronize."),
}, title="Chaser pointing error", group="Camera", advanced=True,
    desc="Read from the run config first, then from the camera block.")

HILMI = _obj({
    "enable": _p("boolean", True, "Place monitoring cameras", code=False),
    "render": _p("boolean", True, "Render monitoring cameras"),
    "export": _p("boolean", True, "Export monitoring-camera poses", code=False),
    "vision_convention": _p("boolean", True, "OpenCV axes in the pose export"),
    "vbar_offset_m": _p(["number", "null"], None, "V-bar offset", "Distance beyond the RSO's bounding sphere "
                        "along +/-V-bar (cameras C1, C2). Empty sizes it to the RSO: the standoff at which the bounding sphere fills 90% of the field of view (5.5 and 4.5 m for satellites outside the catalog).", "m", minimum=0),
    "hbar_offset_m": _p(["number", "null"], None, "H-bar offset", "Distance beyond the bounding sphere along "
                        "+/-H-bar (cameras C3, C4). Empty sizes it to the RSO: the standoff at which the bounding sphere fills 90% of the field of view (5.5 and 4.5 m for satellites outside the catalog).", "m", minimum=0),
    "rbar_offset_m": _p(["number", "null"], None, "R-bar offset", "Non-zero adds a nadir and a zenith camera "
                        "(C5, C6).", "m"),
    "extra": _p("array", [], "Extra cameras", items=_obj({
        "name": _p("string"), "slug": _p("string"),
        "pos_m": _p("array", items={"type": "number"}, minItems=3, maxItems=3,
                    description="LVLH offset from the RSO centre (X V-bar, Y H-bar, Z R-bar nadir)."),
    }, required=["pos_m"]), **{"x-dte-advanced": True}),
}, title="Monitoring cameras (HIL-MI rig)", group="Monitoring cameras",
    desc="Fixed in LVLH around the RSO.")

LABELING_DTE = _obj({
    "enable": _p("boolean", True, "Render labels with the scene"),
    "use_segmented_glb": _p("boolean", True, "Use the segmented CAD model"),
    "segmented_cad_dir": _p("string", "CAD/segmented", "Segmented CAD folder", **{"x-dte-advanced": True}),
    "segmented_glb": _p("string", "", "Segmented GLB override", **{"x-dte-advanced": True}),
    "labels_json": _p("string", "auto", "Label map", "\"auto\" picks labeling_tools/class_keys/"
                      "labels_<RSO>.json.", **{"x-dte-advanced": True}),
    "render_masks": _p("boolean", True, "Component masks", code=False),
    "mask_output_dirname": _p("string", "chaser_masks", **{"x-dte-advanced": True}),
    "suppress_non_rso": _p("boolean", True, "Hide Earth, Moon and stars in the mask pass",
                           **{"x-dte-advanced": True}),
    "export_coco": _p("boolean", True, "COCO annotations", code=False),
    "export_yolo_grouped": _p("boolean", True, "Grouped YOLO labels", code=False),
    "whole_object_label": _p("object", {}, "Whole-object label", **{"x-dte-advanced": True}),
}, title="Scene labels")

PROPERTIES = {
    "configs": _obj({k: _p("string") for k in ("orbit", "scoring", "labeling", "render")},
                    title="Sub-configs", desc="Relative paths resolve against the repo root, also in "
                    "an overlay.", group="Paths", advanced=True),

    "RSO_name": _p("string", "Jason-1", "Target satellite", "CAD model name. Masks and labels need "
                   "CAD/segmented/sat_components_<name>.glb and a label map.", group="Target", code="Jason-1",
                   **{"x-dte-choices-from": ["CAD/segmented/sat_components_*.glb", "CAD/raw/*.glb", "CAD/*.glb"]}),
    "chaser_name": _p("string", "Chaser Cam", "Chaser camera object", group="Target", advanced=True),

    "orbit_radius_km": _p("number", 7090.0, "Orbit radius", "Distance from the Earth's centre, not "
                          "altitude. GEO is 42164 km.", "km", "Orbit", code=6371.0 + 718.0, minimum=6471),
    "orbit_inclination": _p("number", 0.0, "Inclination", "Radians, unlike every other angle in the "
                            "config.", "rad", "Orbit", minimum=-math.pi, maximum=math.pi),
    "start_time": _p("string", "2025-02-08 08:46:03", "Start time (UTC)", group="Orbit",
                     pattern=r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}(\.\d+)?$"),
    "orbit_multiplier": _p("integer", 1, "Orbital periods", "Ignored for V-bar with the long span on.",
                           group="Orbit", minimum=1),

    "inspection_orbit": _p("string", "NMC", "Inspection pattern", "Clohessy-Wiltshire relative orbit. "
                           "TURNTABLE and EPHEMERIS_CSV switch to other render paths with their own keys.",
                           group="Inspection pattern", code="COPLANAR",
                           enum=INSPECTION + ["TURNTABLE", "EPHEMERIS_CSV"]),
    "delta_x": _p("number", 64.8, "Trajectory size", "Along-track offset that scales the trajectory. NMC "
                  "semi-axes are delta_x/2 along-track and delta_x/4 radial, so the closest approach is "
                  "about delta_x/4.", "m", "Inspection pattern", code=20, exclusiveMinimum=0),
    "z0": _p("number", 0, "Initial radial offset", "Chaser's starting offset toward the Earth (LVLH +Z). The "
             "along-track velocity is adjusted so it adds no drift.", "m", group="Inspection pattern",
             advanced=True),
    "vbar_long_span": _p("boolean", True, "V-bar over two periods", group="Inspection pattern",
                         advanced=True, show_if={"inspection_orbit": "VBAR"}),

    "rso_attitude_mode": _p("string", "lvlh", "Target attitude", "lvlh: nadir-pointing. yaw_only: lvlh "
                            "plus a yaw about nadir. tumble: constant body-rate tumble. spin: inertial "
                            "spin about body Z. Case-insensitive.", group="Attitude",
                            enum=["lvlh", "yaw_only", "tumble", "spin"]),
    "rso_cam_fixed": _p("boolean", True, "Lock target to LVLH", "When true the target is held fixed in "
                        "LVLH and the attitude mode is ignored.", group="Attitude", code=False),
    **dict([
        _attitude("spin", "rso_spin_angle_deg", "Initial spin angle", "deg"),
        _attitude("spin", "rso_spin_rate_deg_min", "Spin rate", "deg/min"),
        _attitude("yaw_only", "rso_yaw_angle_deg", "Initial yaw", "deg"),
        _attitude("yaw_only", "rso_yaw_rate_deg_min", "Yaw rate", "deg/min"),
        _attitude("tumble", "rso_tumble_rate_x_deg_min", "Tumble rate about body X", "deg/min"),
        _attitude("tumble", "rso_tumble_rate_y_deg_min", "Tumble rate about body Y", "deg/min"),
        _attitude("tumble", "rso_tumble_rate_z_deg_min", "Tumble rate about body Z", "deg/min"),
    ]),

    "rso_array_mode": _p("string", "auto", "Array attitude mode", "For satellites whose catalog entry has "
                         "AttitudeModesDeg (ICESat): auto picks airplane or sailboat from the solar beta angle at "
                         "the first frame.", group="Attitude", advanced=True, enum=["auto", "airplane", "sailboat"]),

    "framerate": _p("number", 0.2, "Frame rate", "Frames per second of simulated time.", "1/s", "Timing",
                    code=1, exclusiveMinimum=0),
    "frames": _p("integer", -1, "Frame count", "-1 derives it from the frame rate and the duration.",
                 group="Timing", minimum=-1),
    "filter_eclipse": _p("boolean", True, "Skip umbra frames", group="Timing", code=False),

    "camera": {"$ref": "#/$defs/camera"},
    "pointing_error": {"$ref": "#/$defs/pointing_error"},
    "hilmi_cameras": {"$ref": "#/$defs/hilmi_cameras"},

    "enable_earth": _p("boolean", True, "Earth", group="Scene and lighting"),
    "hide_clouds": _p("boolean", False, "Hide clouds", "Also removes cloud shadows.",
                      group="Scene and lighting", advanced=True),
    "hide_atmosphere": _p("boolean", False, "Hide atmosphere", group="Scene and lighting", advanced=True),
    "use_brdf": _p("boolean", True, "Physics-grounded regime", "On: OSL Earth, cloud, atmosphere and "
                   "Moon shaders. Off: the heuristic regime.", group="Scene and lighting", code=False),
    "fill_light_fraction": _p("number", 0.0, "Fill light", "World emission seen by non-camera rays, as a "
                              "fraction of the Sun.", group="Scene and lighting", advanced=True, minimum=0),
    "view_exposure_stops": _p("number", 0.0, "Exposure", units="stops", group="Scene and lighting",
                              advanced=True),
    "spacecraft_materials": _p("boolean", True, "Measured spacecraft materials", group="Scene and lighting",
                               advanced=True),
    "disable_reflective_sat_materials": _p("boolean", False, "Disable reflective spacecraft materials",
                                           group="Scene and lighting", advanced=True),
    "satellite_scale_mode": _p("string", "per_axis", "Scale CAD to catalog size", "A ScaleMode in "
                               "CAD/Sat_Dimensions.json overrides this per satellite.",
                               group="Scene and lighting", advanced=True, enum=["per_axis", "uniform"]),
    "enable_stars": _p("boolean", False, "Star field", group="Scene and lighting", advanced=True),
    "stars": _p("object", {}, "Star field settings", group="Scene and lighting", advanced=True,
                additionalProperties=True, properties={
                    "catalog": _p("string", "", enum=["", "hipparcos", "gaia"]),
                    "mag_limit": _p("number", 7.0, units="mag"),
                }),

    "render_engine": _p("string", "CYCLES", "Engine", "Anything else falls back to CYCLES.", group="Render",
                        enum=["CYCLES", "BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"]),
    "use_gpu": _p("boolean", True, "GPU", group="Render"),
    "compute_backend": _p("string", "OPTIX", "GPU backend", "The OSL shaders run on the GPU only with "
                          "OPTIX; any other value renders the physics-grounded regime on the CPU.",
                          group="Render", code="", enum=["OPTIX", "CUDA", "HIP", "METAL", "ONEAPI", ""]),
    "save_frames": _p("boolean", True, "Save frames", group="Render", code=False),
    "render_chaser": _p("boolean", True, "Render the chaser camera", group="Render"),
    "render_depth": _p("boolean", True, "Depth maps", group="Render", code=False),

    "labeling": _obj({"dte": LABELING_DTE}, title="Labeling", group="Labels and exports",
                     desc="labeling.dte drives labels rendered with the scene. The other labeling keys "
                     "belong to labeling_tools/run_labeling.py (satellite-only views)."),
    "export_chaser_transforms": _p("boolean", True, "Chaser poses", group="Labels and exports", code=False),
    "export_object_transforms": _p("boolean", True, "RSO poses", group="Labels and exports", code=False),
    "export_transforms_frames": _p("array", ["camera", "world", "lvlh"], "Pose frames", "camera: transforms_nerf/opencv. world, lvlh: object poses. body: camera poses in the RSO body frame.",
                                   group="Labels and exports", code=["camera"], uniqueItems=True,
                                   items={"type": "string", "enum": ["camera", "world", "lvlh", "body"]}),
    "transforms_style": _p("string", "both", "Pose convention", group="Labels and exports", code="nerf",
                           enum=["nerf", "opencv", "both"]),
    "intrinsics_only": _p("boolean", False, "Write intrinsics only", group="Labels and exports",
                          advanced=True),
    "megapose_export": _p("boolean", False, "MegaPose export", group="Labels and exports", advanced=True),

    "output_path": _p("string", "", "Output folder", "Relative paths resolve against the repo root; empty "
                      "means Scene/Datasets. The environment variable CLI_OUTPUT_PATH overrides it.",
                      group="Output"),
    "plot_orbit": _p("boolean", True, "Orbit plot", group="Output", code=False),
    "save_orbit_summary": _p("boolean", True, "Orbit summary", group="Output", advanced=True, code=False),
    "video_fps": _p("integer", 30, "Preview video frame rate", group="Output", advanced=True, minimum=1),

    "turntable": _p("object", {}, "Turntable", group="Turntable", show_if={"inspection_orbit": "TURNTABLE"},
                    additionalProperties=True, properties={
                        "distances_m": _p("array", [8.0, 14.0], "Shell radii", units="m",
                                          items={"type": "number", "exclusiveMinimum": 0}),
                        "n_per_shell": _p("integer", 125, "Views per shell", minimum=1),
                    }),

    **{k: dict(v, **{"x-dte-group": "Ephemeris (SDA)", "x-dte-show-if": {"inspection_orbit": "EPHEMERIS_CSV"}})
       for k, v in {
        "ephemeris_csv": _p("string", title="Mission CSV", description="Chaser and target states per row."),
        "camera_preset": _p("string", title="Sensor preset", description="An entry of configs/cameras.json.",
                            **{"x-dte-choices-from": ["configs/cameras.json:keys"]}),
        "sda_sensor": _p("object", title="Inline sensor", additionalProperties=True,
                         description="Same keys as a preset; used when camera_preset is absent."),
        "chaser_camera_mode": _p("string", "look_at", "Chaser pointing", enum=["look_at", "quaternion"]),
        "chaser_boresight_axis": _p("string", "+Z", "Boresight axis (quaternion mode)",
                                    enum=["+X", "-X", "+Y", "-Y", "+Z", "-Z"]),
        "target_size_m": _p("number", title="Target size", description="Required when the RSO is not in "
                            "CAD/Sat_Dimensions.json.", exclusiveMinimum=0, **{"x-dte-units": "m"}),
        "target_albedo": _p("number", 0.2, "Target albedo", minimum=0, maximum=1, **{"x-dte-advanced": True}),
        "frame_step": _p("integer", 1, "Use every Nth CSV row", minimum=1),
        "sensor_noise": _p("boolean", True, "Sensor noise"),
        "emit_clean": _p("boolean", False, "Also write noise-free frames"),
        "write_detector": _p("boolean", True, "Detector frames"),
        "write_preview": _p("boolean", True, "Preview frames"),
        "write_linear8": _p("boolean", True, "8-bit linear frames"),
        "render_masks": _p("boolean", False, "Masks"),
        "whole_object_bbox": _p("boolean", False, "Whole-object boxes"),
        "cycles_samples": _p("integer", title="Cycles samples", minimum=1, **{"x-dte-advanced": True}),
        "use_denoising": _p("boolean", False, "Denoise", **{"x-dte-advanced": True}),
        "firefly_clamp_indirect": _p("number", 10.0, "Indirect clamp", minimum=0, **{"x-dte-advanced": True}),
        "streak": _p("object", title="Streaks", additionalProperties=True, **{"x-dte-advanced": True}),
       }.items()},

    "mode": _p("string", "single", "Run mode", group="Multi-orbit", advanced=True, enum=["single", "multi"]),
    "multi_orbit_radius_km": _p("array", [718], "Altitudes", "Altitudes above the surface, not radii.",
                                "km", "Multi-orbit", advanced=True, show_if={"mode": "multi"},
                                code=[718, 35786], items={"anyOf": [
                                    {"type": "number"},
                                    {"type": "object", "properties": {"radius_km": {"type": "number"}},
                                     "required": ["radius_km"]}]}),
    "orbit_types": _p("array", ["VBAR", "COPLANAR", "NMC", "CORKSCREW"], "Patterns", group="Multi-orbit",
                      advanced=True, show_if={"mode": "multi"}, items={"type": "string", "enum": INSPECTION}),
    "distances": _p("array", [20, 35, 50], "Trajectory sizes", units="m", group="Multi-orbit", advanced=True,
                    show_if={"mode": "multi"}, items={"type": "number", "exclusiveMinimum": 0}),

    "ephemeris_file": _p("string", "Skyfield/de430t.bsp", "JPL ephemeris", group="Paths", advanced=True),
    "cad_dir": _p("string", "CAD", "CAD folder", group="Paths", advanced=True),
    "results_root": _p("string", "3dgs_runs", group="Paths", advanced=True),

    **{k: _p(t, d, group="Coverage and scoring", advanced=True, code=c) for k, t, d, c in [
        ("compute_octree_coverage", "boolean", False, False), ("plot_octree_coverage", "boolean", False, False),
        ("plot_ellipsoid_coverage", "boolean", False, True), ("coverage", "object", {}, {}),
        ("scoring", "object", {}, {}), ("plot_templates", "object", {}, {})]},
}

PASSTHROUGH = sorted("""
rso_array_mode_used solar_beta_deg
project_root save_frames no_save_frames render_chaser no_render_chaser frame_chunk_start frame_chunk_end
resume rso_cam_masks_only dual_camera_setup chaser_cad debug_texture_fallback RSO satellite output_dir
output_linear output_bit_depth detector_stretch_pct linear8_vref preview_stretch export_yolo
target_cross_section_m2 sun_energy megapose_include_depth megapose_output_dir megapose_label
megapose_bbox_mode megapose_glb megapose_textures_dir megapose_depth_format megapose_preview_frames
""".split())


def build():
    """The schema as a JSON-serialisable dict (draft 2020-12)."""
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://github.com/aissitt/DTE/dte.schema.json",
        "title": "DTE run config",
        "description": "Merged run config: repo config.json and its sub-configs, then an overlay, then "
                       "command-line flags. Unknown keys are allowed and passed through.",
        "type": "object",
        "additionalProperties": True,
        "x-dte-groups": GROUPS,
        "x-dte-passthrough": PASSTHROUGH,
        "$defs": {"camera": CAMERA, "pointing_error": POINTING_ERROR, "hilmi_cameras": HILMI},
        "properties": PROPERTIES,
    }


def known_keys():
    return set(PROPERTIES) | set(PASSTHROUGH)


def resolve(schema, prop):
    """A property with its $ref followed."""
    ref = prop.get("$ref", "")
    if ref.startswith("#/$defs/"):
        return schema["$defs"][ref.split("/")[-1]]
    return prop


def dumps():
    return json.dumps(build(), indent=2)
