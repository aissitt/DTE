"""The run configuration: one loader, one merged dict, shared by every module.

config.json names four sub-configs under "configs" (orbit, scoring, labeling, render).
This module reads them in that order, overlays command-line and caller overrides, fills
in defaults and keeps the result in RUN_CONFIG. Entry points call load_run_config once;
modules that need a setting later call run_config(), which returns the same dict, so a
per-task config reaches them instead of the repo defaults they would otherwise have
frozen at import.

Precedence, lowest first: DEFAULTS, the repo config.json and its sub-configs, then a
config named with --config and its sub-configs, then CLI overrides, then the caller's
dict. The repo config is always the base layer, so a task config can be a partial
overlay that names only what it changes. The merge is deep: a nested block in an upper
layer ("camera": {"lens_mm": 85}) changes only the keys it names and keeps the rest.
Lists and other values replace.

A caller's dict that already carries "project_root" is taken as an already merged run
config and adopted as-is, which is how run.py hands one merge to every module instead
of each of them repeating it.
"""

import json
import math
import os
from pathlib import Path

from orbit_utils import EARTH_RADIUS_KM

SUB_CONFIG_KEYS = ("orbit", "scoring", "labeling", "render")

DEFAULTS = {
    "RSO_name": "Jason-1",
    "chaser_name": "Chaser Cam",
    "orbit_radius_km": EARTH_RADIUS_KM + 718.0,
    "orbit_inclination": 0.0,
    "orbit_multiplier": 1,
    "inspection_orbit": "COPLANAR",
    "rso_attitude_mode": "lvlh",
    "delta_x": 20,
    "z0": 0,
    "start_time": "2025-02-08 08:46:03",
    "framerate": 1,
    "frames": -1,
    "mode": "single",
    "multi_orbit_radius_km": [718, 35786],
    "vbar_long_span": True,
    "satellite_scale_mode": "per_axis",
    "save_frames": False,
    "render_chaser": True,
    "plot_orbit": False,
    "plot_ellipsoid_coverage": True,
    "save_orbit_summary": False,
    "export_chaser_transforms": False,
    "export_object_transforms": False,
    "megapose_export": False,
    "megapose_include_depth": False,
    "megapose_preview_frames": 0,
    "intrinsics_only": False,
}

RUN_CONFIG = {}

ATTITUDE_MODES = ("lvlh", "yaw_only", "tumble", "spin")


def deep_update(base, upper):
    """Merge upper into base in place: nested dicts merge key by key, anything else replaces."""
    for key, val in upper.items():
        if isinstance(val, dict) and isinstance(base.get(key), dict):
            base[key] = deep_update(dict(base[key]), val)
        else:
            base[key] = val
    return base


HILMI_FILL = 0.9


def catalog_radius_m(name, root):
    """Half the diagonal of a satellite's CAD/Sat_Dimensions.json box (name or alias, case and
    punctuation ignored), or None when it is not in the catalog."""
    canon = lambda s: "".join(ch for ch in str(s).lower() if ch.isalnum())
    try:
        dims = json.loads((Path(root) / "CAD" / "Sat_Dimensions.json").read_text())
    except Exception:
        return None
    for e in dims if isinstance(dims, list) else dims.get("satellites", []):
        if canon(name) in {canon(e.get("Satellite", ""))} | {canon(a) for a in e.get("Aliases", []) or []}:
            return 0.5 * math.sqrt(sum((float(e[k]) / 100.0) ** 2 for k in ("Depth_cm", "Length_cm", "Height_cm")))
    return None


def standoff_m(cfg, root):
    """Range at which the RSO's bounding sphere fills HILMI_FILL of the camera's half field of
    view (the narrower axis), rounded up to 0.1 m; None for an RSO outside the catalog."""
    radius = catalog_radius_m(cfg.get("RSO_name", ""), root)
    if not radius:
        return None
    cam = cfg.get("camera") if isinstance(cfg.get("camera"), dict) else {}
    lens, sw = float(cam.get("lens_mm", 50.0)), float(cam.get("sensor_width_mm", 36.0))
    rx = int(cam.get("resolution_x", 640))
    ry = int(cam.get("resolution_y", rx))
    half = math.atan(0.5 * sw * min(rx, ry) / max(rx, ry) / lens)
    return math.ceil(10.0 * radius / math.sin(HILMI_FILL * half)) / 10.0


def fill_derived(cfg, root):
    """Monitoring-camera offsets that a config leaves out (or sets to "auto") are sized to the
    RSO: the standoff d, so each camera sits d beyond the bounding sphere, as in the curated
    dataset. RSOs outside the catalog keep the rig's fixed defaults. Returns the keys filled."""
    hc = cfg.get("hilmi_cameras")
    if not isinstance(hc, dict):
        return []
    missing = [k for k in ("vbar_offset_m", "hbar_offset_m") if hc.get(k) in (None, "auto")]
    if not missing:
        return []
    hc = dict(hc)
    d = standoff_m(cfg, root)
    for k in missing:
        if d is None:
            hc.pop(k, None)
        else:
            hc[k] = d
    cfg["hilmi_cameras"] = hc
    return missing if d is not None else []


def check_run_config(cfg):
    """Reject values the pipeline would otherwise misread silently."""
    mode = cfg.get("rso_attitude_mode")
    if mode is not None and str(mode).lower().strip() not in ATTITUDE_MODES:
        raise ValueError(f"rso_attitude_mode {mode!r} is not one of {', '.join(ATTITUDE_MODES)}")


def parse_cli_overrides(description="DTE", argv=None):
    """Config overrides from the command line, for scripts run directly under Blender.

    Reads the arguments after Blender's "--" (or after the script name when run with
    plain Python) and returns only the keys that were given, so they overlay a config
    without clobbering it. run.py has its own, fuller parser.
    """
    import argparse
    import sys
    argv = list(sys.argv if argv is None else argv)
    if '--' in argv:
        cli_args = argv[argv.index('--') + 1:]
    else:
        cli_args = []
        for i, a in enumerate(argv):
            if a.endswith('.py'):
                cli_args = argv[i + 1:]
                break
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--config', help='Path to a config.json to overlay on the repo config')
    parser.add_argument('--project_root', help='Path to the project root containing config.json')
    parser.add_argument('--blend_file', help='Path to the .blend file (headless runs)')
    parser.add_argument('--RSO_name', help='Target satellite name')
    parser.add_argument('--chaser_name', help='Chaser camera object name')
    parser.add_argument('--orbit_radius_km', type=float, help='Orbit radius in km')
    parser.add_argument('--orbit_inclination', type=float, help='Orbit inclination in radians')
    parser.add_argument('--start_time', help='Start time (UTC), "YYYY-MM-DD HH:MM:SS"')
    parser.add_argument('--delta_x', type=float, help='Inspection distance in meters')
    parser.add_argument('--output_path', help='Output path for renders')
    parser.add_argument('--mode', choices=['single', 'multi'], help='single or multi orbit run')
    parser.add_argument('--multi_orbit_radius_km', help='JSON list of altitudes for multi mode, e.g. "[718,35786]"')
    try:
        parsed, _ = parser.parse_known_args(cli_args)
    except SystemExit:
        return {}
    out = {k: v for k, v in vars(parsed).items() if v is not None}
    if isinstance(out.get('multi_orbit_radius_km'), str):
        try:
            out['multi_orbit_radius_km'] = json.loads(out['multi_orbit_radius_km'])
        except Exception:
            pass
    return out


def find_repo_root(start=None):
    """Nearest ancestor of start (default: this file) that holds config.json."""
    p = Path(start or Path(__file__).resolve().parent)
    if p.is_file():
        p = p.parent
    for parent in [p] + list(p.parents):
        if (parent / "config.json").exists():
            return parent
    return p


def load_json(path):
    """Parse a JSON file, or return {} if it is missing or unreadable."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:
        if path and Path(path).exists():
            print(f"[config] WARNING: could not read {path}: {exc}")
        return {}


def resolve_path(value, base_dir):
    """Resolve a config path value against base_dir; None when empty."""
    if not value:
        return None
    p = Path(value)
    if not p.is_absolute():
        p = (Path(base_dir) / p).resolve()
    return p


def load_file_config(config_path, repo_root):
    """config.json plus the sub-configs it names, merged in SUB_CONFIG_KEYS order."""
    base = load_json(config_path) if config_path else {}
    merged = dict(base)
    cfg_block = base.get("configs", {}) if isinstance(base, dict) else {}
    for key in SUB_CONFIG_KEYS:
        sub_path = resolve_path(cfg_block.get(key), repo_root)
        if sub_path and sub_path.exists():
            deep_update(merged, load_json(sub_path))
            print(f"[config] {key}: {sub_path}")
    return merged


def load_run_config(cfg=None, cli_cfg=None, project_root=None, config_path=None):
    """Build the run config and publish it as RUN_CONFIG.

    cfg: a caller's overrides, highest precedence. When it carries "project_root" it is
        taken as an already merged run config and the files are not read again.
    cli_cfg: parsed command-line overrides.
    project_root / config_path: where to look for config.json; both are derived from
        each other, and from this file's location, when only one or neither is given.
    """
    if isinstance(cfg, dict) and cfg.get("project_root"):
        merged = dict(cfg)
        root = Path(merged["project_root"])
    else:
        config_path = Path(config_path).expanduser().resolve() if config_path else None
        # a project_root that does not itself hold config.json (the .blend directory,
        # say) is a starting point for the upward search, not the answer
        root = find_repo_root(project_root or (config_path.parent if config_path else None))
        repo_config = root / "config.json"
        merged = load_file_config(repo_config, root)
        if config_path and config_path != repo_config:
            deep_update(merged, load_file_config(config_path, root))
        deep_update(merged, cli_cfg or {})
        deep_update(merged, cfg or {})
        merged["project_root"] = str(root)

    for key, value in DEFAULTS.items():
        merged.setdefault(key, value)

    output_path = merged.get("output_path")
    if not output_path:
        merged["output_path"] = str((root / "Scene" / "Datasets").resolve())
    elif isinstance(output_path, str) and not os.path.isabs(output_path):
        merged["output_path"] = str((root / output_path).resolve())

    fill_derived(merged, root)
    check_run_config(merged)
    RUN_CONFIG.clear()
    RUN_CONFIG.update(merged)
    return RUN_CONFIG


def run_config():
    """The config this process is running, loading the repo default on first use."""
    if not RUN_CONFIG:
        load_run_config()
    return RUN_CONFIG
