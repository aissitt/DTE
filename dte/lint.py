"""Checks on a merged run config: schema errors, then the cross-field and asset rules that
catch configs which would render the wrong thing without failing.

Each finding is (level, rule, message) with level ERROR (the run would fail or is
certainly wrong), WARN (the run would likely not do what the config suggests) or INFO.
"""

import difflib
import math
import os
from pathlib import Path

from . import assets as model_paths, geometry, schema
from .config import REPO

FILL = 0.9
CLIP = 1.25


def _f(level, rule, msg):
    return {"level": level, "rule": rule, "message": msg}


def structural(cfg, sch):
    try:
        import jsonschema
    except ImportError:
        return [_f("INFO", "schema", "jsonschema is not installed; structural checks skipped")]
    c = dict(cfg)
    if isinstance(c.get("rso_attitude_mode"), str):
        c["rso_attitude_mode"] = c["rso_attitude_mode"].lower().strip()
    out = []
    for e in sorted(jsonschema.Draft202012Validator(sch).iter_errors(c), key=lambda e: list(e.path)):
        where = ".".join(map(str, e.path)) or "<root>"
        out.append(_f("ERROR", "schema", f"{where}: {e.message}"))
    return out


def unknown_keys(cfg, sch):
    known = schema.known_keys()
    out = []
    for key in cfg:
        if key in known:
            continue
        near = difflib.get_close_matches(key, sorted(known), n=1, cutoff=0.75)
        hint = f"; did you mean '{near[0]}'?" if near else ""
        out.append(_f("WARN" if near else "INFO", "unknown_key",
                      f"'{key}' is not a known DTE key and will be ignored by the pipeline{hint}"))
    for block in ("camera", "hilmi_cameras"):
        sub = cfg.get(block)
        props = schema.resolve(sch, sch["properties"][block]).get("properties", {})
        if isinstance(sub, dict):
            for key in sub:
                if key not in props:
                    near = difflib.get_close_matches(key, sorted(props), n=1, cutoff=0.75)
                    if near:
                        out.append(_f("WARN", "unknown_key", f"'{block}.{key}' is not read; did you mean "
                                      f"'{block}.{near[0]}'?"))
    return out


def attitude(cfg):
    out = []
    mode = str(cfg.get("rso_attitude_mode", "lvlh")).lower().strip()
    if cfg.get("rso_cam_fixed") and mode != "lvlh":
        out.append(_f("WARN", "cam_fixed_overrides_attitude", f"rso_cam_fixed is true, so rso_attitude_mode "
                      f"'{mode}' is ignored and the target stays fixed in LVLH. The shipped orbit config sets "
                      f"rso_cam_fixed true; set it false in the overlay."))
        return out
    rates = {"tumble": ["rso_tumble_rate_x_deg_min", "rso_tumble_rate_y_deg_min", "rso_tumble_rate_z_deg_min"],
             "yaw_only": ["rso_yaw_rate_deg_min"], "spin": ["rso_spin_rate_deg_min", "rso_spin_angle_deg"]}
    if mode in rates and all(float(cfg.get(k, 0) or 0) == 0 for k in rates[mode]):
        out.append(_f("WARN", "static_attitude", f"rso_attitude_mode is '{mode}' but "
                      f"{', '.join(rates[mode])} {'is' if len(rates[mode]) == 1 else 'are all'} zero, so the "
                      f"target does not rotate."))
    return out


def render_device(cfg):
    if not cfg.get("use_brdf"):
        return []
    backend = str(cfg.get("compute_backend", "") or "").upper()
    if cfg.get("use_gpu", True) and backend == "OPTIX":
        return []
    why = "use_gpu is false" if not cfg.get("use_gpu", True) else f"compute_backend is '{backend or 'unset'}'"
    return [_f("WARN", "osl_on_cpu", f"{why}, so the physics-grounded shaders render on the CPU: many times "
               f"slower, and Cycles' CPU OSL texture lookups are wrong near the poles and at grazing views "
               f"(no ocean glint at sunset). Physics-grounded datasets should render with OPTIX.")]


def orbit(cfg):
    out = []
    r = cfg.get("orbit_radius_km")
    if isinstance(r, (int, float)) and r < 6371:
        out.append(_f("ERROR", "radius_is_altitude", f"orbit_radius_km {r} is inside the Earth; it is the "
                      f"distance from the centre, so use {6371 + r:g} for a {r:g} km altitude."))
    inc = cfg.get("orbit_inclination")
    if isinstance(inc, (int, float)) and abs(inc) > math.pi:
        out.append(_f("ERROR", "inclination_degrees", f"orbit_inclination {inc} is outside +/-pi; it is in "
                      f"radians ({math.radians(inc):.4f} rad = {inc} deg)."))
    cam = cfg.get("camera") or {}
    clip = float(cam.get("clip_end_km", 20000))
    if isinstance(r, (int, float)) and r > 6371 and cfg.get("enable_earth", True):
        limb = geometry.earth_limb_km(cfg)
        if clip < 1.05 * limb:
            out.append(_f("WARN", "earth_clipped", f"camera.clip_end_km {clip:g} is short of the Earth's limb "
                          f"at {limb:.0f} km, so the Earth disk is cut off. Use 100000."))
    return out


def assets(cfg, repo=REPO):
    out = []
    name = str(cfg.get("RSO_name", ""))
    lab = ((cfg.get("labeling") or {}).get("dte") or {})
    seg, raw = model_paths.segmented_model(cfg, repo), model_paths.raw_model(cfg, repo)
    if seg is None and raw is None:
        have, _ = model_paths.available(repo, cfg.get("cad_dir", "CAD"))
        near = difflib.get_close_matches(name, have, n=1, cutoff=0.6)
        out.append(_f("ERROR", "rso_missing", f"no CAD model for RSO_name '{name}': no segmented "
                      f"sat_components_{name}.glb and no raw model in CAD/raw or CAD"
                      + (f"; did you mean '{near[0]}'?" if near else "")))
        return out
    if seg is None and lab.get("use_segmented_glb", True):
        out.append(_f("WARN" if lab.get("enable", False) else "INFO", "unsegmented",
                      f"no segmented model for '{name}', so the raw model {raw} is used: it lacks the reviewed "
                      f"materials" + (", and the masks will have no components." if lab.get("enable") else ".")))
    if lab.get("enable", False):
        lj = lab.get("labels_json", "auto")
        lpath = Path(repo) / "labeling_tools" / "class_keys" / f"labels_{name}.json" if lj in ("", "auto") \
            else Path(repo) / lj
        if not lpath.exists():
            out.append(_f("WARN", "label_map_missing", f"labels are on but the label map {lpath} is missing."))
    if geometry.satellite_entry(name, repo) is None:
        if cfg.get("inspection_orbit") == "EPHEMERIS_CSV" and not cfg.get("target_size_m"):
            out.append(_f("ERROR", "size_unknown", f"'{name}' is not in CAD/Sat_Dimensions.json and "
                          f"target_size_m is not set; ephemeris mode stops on this."))
        else:
            out.append(_f("WARN", "size_unknown", f"'{name}' is not in CAD/Sat_Dimensions.json, so the model "
                          f"keeps its GLB size and framing checks are skipped."))
    eph = Path(repo) / cfg.get("ephemeris_file", "Skyfield/de430t.bsp")
    if not eph.exists():
        out.append(_f("ERROR", "ephemeris_missing", f"{eph} is missing; run "
                      f"'blender -b -P Scene/download_ephemeris.py'."))
    if cfg.get("inspection_orbit") == "EPHEMERIS_CSV":
        csv = cfg.get("ephemeris_csv")
        if not csv:
            out.append(_f("ERROR", "csv_missing", "inspection_orbit is EPHEMERIS_CSV but ephemeris_csv is not set."))
        elif not Path(csv).expanduser().exists():
            out.append(_f("ERROR", "csv_missing", f"ephemeris_csv {csv} does not exist (a relative path "
                          f"resolves against the directory Blender starts in; use an absolute path)."))
    return out


def framing(cfg, repo=REPO):
    """Chaser and rig framing from the catalog bounding sphere (inspection patterns only)."""
    if cfg.get("inspection_orbit") not in schema.INSPECTION:
        return []
    radius = geometry.bounding_radius_m(cfg.get("RSO_name", ""), repo)
    if not radius:
        return []
    out = []
    cam = cfg.get("camera") or {}
    hfov, vfov = geometry.field_of_view_deg(cam)
    half = math.radians(min(hfov, vfov)) / 2
    need = radius / math.sin(FILL * half)

    def overflow(dist):
        """Angular radius of the bounding sphere over the half field of view."""
        return math.asin(min(1.0, radius / dist)) / half

    t = geometry.timing(cfg)
    rng = (geometry.chaser_lvlh_m(cfg, geometry.times_s(t)) ** 2).sum(1) ** 0.5
    near = float(rng.min())
    dx = math.ceil(float(cfg.get("delta_x", 20)) * need / near)
    fix = f"the {radius:.1f} m bounding sphere fills {FILL:.0%} of the frame at {need:.1f} m (delta_x about {dx})"
    if cfg.get("render_chaser", True):
        if near <= radius:
            out.append(_f("WARN", "chaser_inside", f"the chaser comes within {near:.1f} m of the RSO centre, "
                          f"inside its bounding sphere, so it can pass through the model; {fix}."))
        elif overflow(near) > CLIP:
            out.append(_f("WARN", "chaser_clips", f"at closest approach ({near:.1f} m) the RSO is cut off by the "
                          f"frame edge in most orientations; {fix}."))
        elif overflow(near) > 1.0:
            out.append(_f("INFO", "chaser_tight", f"at closest approach ({near:.1f} m) the bounding sphere just "
                          f"overflows the frame, so the RSO can touch the edge in some orientations; {fix}."))
    hc = cfg.get("hilmi_cameras") or {}
    if hc.get("enable") and hc.get("render", True):
        rig = [(c["slug"], geometry.hilmi_distance_m(c["pos_m"], radius)) for c in geometry.hilmi_rig(cfg)]
        for level, rule, lo, hi, what in (("WARN", "hilmi_clips", CLIP, 99, "cut off by the frame edge"),
                                          ("INFO", "hilmi_tight", 1.0, CLIP, "can touch the frame edge")):
            tight = [f"{slug} {d:.1f} m" for slug, d in rig if lo < overflow(d) <= hi]
            if tight:
                out.append(_f(level, rule, f"the RSO is {what} in monitoring cameras {', '.join(tight)}; an "
                              f"offset of {need - radius:.1f} m beyond the bounding sphere fills {FILL:.0%}."))
    return out


def output(merged):
    cfg = merged.config
    out = []
    if merged.env_output_path:
        out.append(_f("WARN", "env_output_path", f"CLI_OUTPUT_PATH is set in the environment "
                      f"({merged.env_output_path}) and overrides output_path."))
    p = Path(merged.env_output_path or cfg.get("output_path", ""))
    probe = p
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    if not os.access(probe, os.W_OK):
        out.append(_f("ERROR", "output_unwritable", f"output path {p} cannot be created ({probe} is not "
                      f"writable)."))
    for label, rel, path in merged.missing_subconfigs:
        out.append(_f("WARN", "subconfig_missing", f"{label} names '{rel}', which does not exist at {path}; "
                      f"it is skipped silently. Relative sub-config paths resolve against the repo root, "
                      f"also in an overlay."))
    return out


def run(merged, repo=REPO):
    sch = schema.build()
    cfg = merged.config
    findings = structural(cfg, sch) + unknown_keys(cfg, sch)
    findings += orbit(cfg) + attitude(cfg) + render_device(cfg) + assets(cfg, repo) + output(merged)
    explained = {"inclination_degrees": "orbit_inclination:", "radius_is_altitude": "orbit_radius_km:"}
    for rule, prefix in explained.items():
        if any(f["rule"] == rule for f in findings):
            findings = [f for f in findings if not (f["rule"] == "schema" and f["message"].startswith(prefix))]
    if not any(f["level"] == "ERROR" and f["rule"] in ("schema", "radius_is_altitude", "rso_missing")
               for f in findings):
        findings += framing(cfg, repo)
    order = {"ERROR": 0, "WARN": 1, "INFO": 2}
    return sorted(findings, key=lambda f: order[f["level"]])
