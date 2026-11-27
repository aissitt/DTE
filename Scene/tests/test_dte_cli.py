"""Check the dte command against the pipeline it describes.

Runs without Blender:

    python3 Scene/tests/test_dte_cli.py

- dte.config.merge gives the same dict as config_loader.load_run_config for the repo
  config, an overlay and every curated sweep config;
- the schema's code defaults agree with config_loader.DEFAULTS;
- every schema default validates against its own property;
- every shipped sweep config passes the check with no errors;
- the prototype overlay trips the rules it was written to show;
- dte preview predicts the frame count of curated scenarios that exist on disk;
- config_loader merges nested blocks key by key and rejects unknown attitude modes;
- z0 = 0 reproduces the original trajectories and z0 shifts the start radially without drift;
- monitoring-camera offsets left out of a config are sized to the RSO;
- the repo default config frames its RSO;
- a preview config (dte scene, dte still, the Blender add-on) reproduces its source config apart from the
  preview switches.
"""

import contextlib
import glob
import io
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

from dte import lint, preview, schema  # noqa: E402
from dte.config import merge, scene_import  # noqa: E402

EXAMPLE_OVERLAY = os.path.join(REPO, "Scene", "tests", "data", "example_overlay.json")
FAILS = []


def check(cond, msg):
    if not cond:
        FAILS.append(msg)
        print("FAIL", msg)


def same_as_loader():
    loader = scene_import("config_loader")
    cases = [None, EXAMPLE_OVERLAY]
    cases += sorted(glob.glob(os.path.join(REPO, "configs/sweep_curated*/*/config.json")))
    for c in cases:
        with contextlib.redirect_stdout(io.StringIO()):
            want = dict(loader.load_run_config(config_path=c, project_root=REPO))
        got = merge(c).config
        check(got == want, f"merge differs from config_loader for {c}: "
              f"{sorted(k for k in set(got) | set(want) if got.get(k) != want.get(k))}")
    return len(cases)


def code_defaults():
    loader = scene_import("config_loader")
    props = schema.build()["properties"]
    n = 0
    for k, v in loader.DEFAULTS.items():
        if k not in props:
            continue
        p = props[k]
        have = p.get("x-dte-code-default", p.get("default"))
        if k == "orbit_radius_km":
            check(abs(have - v) < 1e-9, f"{k}: schema code default {have} vs config_loader {v}")
        else:
            check(have == v, f"{k}: schema code default {have!r} vs config_loader {v!r}")
        n += 1
    return n


def defaults_validate():
    import jsonschema
    sch = schema.build()
    n = 0
    for k, p in sch["properties"].items():
        p = schema.resolve(sch, p)
        if "default" in p:
            errs = list(jsonschema.Draft202012Validator({**sch, "properties": {k: p}}).iter_errors({k: p["default"]}))
            check(not errs, f"default of {k} fails its own schema: {[e.message for e in errs]}")
            n += 1
    return n


def sweeps_pass():
    n = 0
    for c in sorted(glob.glob(os.path.join(REPO, "configs/sweep*/*/config.json"))):
        errs = [f for f in lint.run(merge(c)) if f["level"] == "ERROR" and f["rule"] != "output_unwritable"]
        check(not errs, f"{c}: {[e['message'] for e in errs]}")
        n += 1
    return n


def overlay_rules():
    rules = {f["rule"] for f in lint.run(merge(EXAMPLE_OVERLAY))}
    for want in ("cam_fixed_overrides_attitude",):
        check(want in rules, f"example overlay should trip {want}; got {sorted(rules)}")


def frame_counts():
    n = 0
    for c in sorted(glob.glob(os.path.join(REPO, "configs/sweep_curated*/*/config.json"))):
        s = preview.summarize(merge(c).config)
        d = os.path.join(s["folder"], "chaser_images")
        if os.path.isdir(d):
            check(len(os.listdir(d)) == s["frames_rendered"],
                  f"{c}: preview says {s['frames_rendered']} frames, {d} has {len(os.listdir(d))}")
            n += 1
    return n


def loader_rules():
    loader = scene_import("config_loader")
    with contextlib.redirect_stdout(io.StringIO()):
        base = dict(loader.load_run_config(project_root=REPO))
        got = dict(loader.load_run_config(cfg={"camera": {"lens_mm": 85.0}}, project_root=REPO))
    want = dict(base["camera"], lens_mm=85.0)
    check(got["camera"] == want, f"partial camera overlay should keep the other camera keys: {got['camera']}")
    for mode, ok in (("TUMBLE", True), ("yaw_only", True), ("tumbel", False)):
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                loader.load_run_config(cfg={"rso_attitude_mode": mode}, project_root=REPO)
            raised = False
        except ValueError:
            raised = True
        check(raised != ok, f"rso_attitude_mode {mode!r}: {'rejected' if raised else 'accepted'}")
    with contextlib.redirect_stdout(io.StringIO()):
        loader.load_run_config(project_root=REPO)


def z0_and_rig():
    import numpy as np
    orbit = scene_import("orbit_utils")
    loader = scene_import("config_loader")
    omega = orbit.calculate_angular_velocity(7090.0)
    period = 2 * np.pi / omega
    t = np.array([0.0, period, 2 * period])
    legacy = {"COPLANAR": (-50.0, 0, 0, 0, 0, 0), "VBAR": (-25.0, 0, 0, -omega * 50.0 / (6 * np.pi), 0, 0),
              "NMC": (-25.0, 0, 0, 0, 0, omega * 50.0 / 4),
              "CORKSCREW": (-50.0, 0, 0, 0, 50.0 * omega * np.sin(np.pi / 4), -50.0 * omega * np.sin(np.pi / 4))}
    for pattern, ic in legacy.items():
        a = np.array(orbit.generate_orbits(pattern, t, omega, 50.0, 0.0), dtype=float)
        check(np.allclose(a, np.array(orbit.CW(t, *ic, omega), dtype=float), atol=1e-9),
              f"{pattern}: z0 = 0 must reproduce the original trajectory")
        b = np.array(orbit.generate_orbits(pattern, t, omega, 50.0, 3.0), dtype=float)
        check(abs(b[2][0] - 3.0) < 1e-9, f"{pattern}: z0 = 3 m should start 3 m radial")
        check(abs((b[0][1] - b[0][0]) - (a[0][1] - a[0][0])) < 1e-6, f"{pattern}: z0 must not add along-track drift")
    with contextlib.redirect_stdout(io.StringIO()):
        auto = dict(loader.load_run_config(project_root=REPO))["hilmi_cameras"]
        fixed = dict(loader.load_run_config(cfg={"hilmi_cameras": {"vbar_offset_m": 7.0}}, project_root=REPO))["hilmi_cameras"]
        unknown = dict(loader.load_run_config(cfg={"RSO_name": "CloudSatA"}, project_root=REPO))["hilmi_cameras"]
        loader.load_run_config(project_root=REPO)
    check(auto.get("vbar_offset_m") == 16.2 and auto.get("hbar_offset_m") == 16.2,
          f"Jason-1 rig offsets should be sized to its 16.2 m standoff: {auto}")
    check(fixed.get("vbar_offset_m") == 7.0 and fixed.get("hbar_offset_m") == 16.2, f"explicit offset not kept: {fixed}")
    check("vbar_offset_m" not in unknown, f"an RSO outside the catalog should keep the rig defaults: {unknown}")


def attitude_rule():
    import json as _json
    att = scene_import("attitude_modes")
    loader = scene_import("config_loader")
    entries = {e["Satellite"]: e for e in _json.load(open(os.path.join(REPO, "CAD", "Sat_Dimensions.json")))}
    ice = entries["ICESatB"]
    for start, want in (("2025-02-08 08:46:03", "airplane"), ("2025-05-08 08:46:03", "airplane"),
                        ("2025-08-08 08:46:03", "airplane")):
        with contextlib.redirect_stdout(io.StringIO()):
            cfg = dict(loader.load_run_config(cfg={"RSO_name": "ICESatB", "start_time": start}, project_root=REPO))
            loader.load_run_config(project_root=REPO)
        rot, mode, beta = att.body_rotation_deg(ice, cfg, REPO)
        check(mode == want and abs(beta) < float(ice["SailboatAboveBetaDeg"]),
              f"ICESat at {start}: beta {beta}, mode {mode}, expected {want}")
    hot = {"inspection_orbit": "NMC", "orbit_radius_km": 7090.0, "orbit_inclination": 1.5,
           "start_time": "2025-06-21 12:00:00"}
    rot, mode, beta = att.body_rotation_deg(ice, hot, REPO)
    check(abs(beta) > 32 and mode == "sailboat", f"high-beta orbit should be sailboat: beta {beta}, mode {mode}")
    check(att.body_rotation_deg(ice, {"rso_array_mode": "sailboat"}, REPO)[0] == tuple(ice["AttitudeModesDeg"]["sailboat"]),
          "rso_array_mode override not honored")
    ice2 = entries["ICESat-2"]
    for start, want, rot_want in (("2025-02-08 08:46:03", "airplane_negative_beta", (0.0, 0.0, 180.0)),
                                  ("2025-05-08 08:46:03", "airplane", (0.0, 0.0, 0.0))):
        with contextlib.redirect_stdout(io.StringIO()):
            cfg = dict(loader.load_run_config(cfg={"RSO_name": "ICESat-2", "start_time": start}, project_root=REPO))
            loader.load_run_config(project_root=REPO)
        rot, mode, beta = att.body_rotation_deg(ice2, cfg, REPO)
        check(mode == want and rot == rot_want, f"ICESat-2 at {start}: beta {beta}, mode {mode}, rotation {rot}")
    try:
        att.body_rotation_deg(ice2, hot, REPO)
        check(False, "ICESat-2 at high beta should raise: its sailboat orientation is not modelled")
    except ValueError:
        pass
    s6 = entries["Sentinel-6"]
    check(att.body_rotation_deg(s6, {}, REPO)[0] == tuple(float(x) for x in s6["BodyRotationDeg"]),
          "a fixed BodyRotationDeg must be kept")


def repo_default_frames():
    bad = [f for f in lint.run(merge(None)) if f["rule"] in ("chaser_inside", "chaser_clips", "hilmi_clips")]
    check(not bad, f"repo default config: {[f['message'] for f in bad]}")


def form_builds():
    import json as _json
    from dte import form
    html = form.render()
    data = form.page_data()
    check("/*DTE_DATA*/" not in html and '"schema"' in html, "dte form did not embed its data")
    check(not any(k in data["base"] for k in form.MACHINE_KEYS), "dte form embeds machine-specific paths")
    check(set(data["segmented"]) <= set(data["cad"]), "segmented models missing from the CAD choices")
    check(all(e in data["cad"] for e in [data["example"]["RSO_name"]]), "example RSO is not a CAD model")
    _json.dumps(data)


def preview_configs():
    import copy
    import tempfile
    from dte import launch
    cases = sorted(glob.glob(os.path.join(REPO, "configs/sweep_curated*/*/config.json")))
    with tempfile.TemporaryDirectory() as tmp:
        for i, c in enumerate(cases):
            path, _ = launch.preview_config(c, os.path.join(tmp, str(i)), {})
            got = merge(str(path)).config
            want = copy.deepcopy(merge(c).config)
            got.pop("configs", None)
            want.pop("configs", None)
            want.update(launch.PREVIEW_OFF)
            lbl = want["labeling"]["dte"] if isinstance(want["labeling"].get("dte"), dict) else want["labeling"]
            lbl["enable"] = False
            lbl["render_masks"] = False
            check(got == want, f"preview config differs from {c}: "
                  f"{sorted(k for k in set(got) | set(want) if got.get(k) != want.get(k))}")
    return len(cases)


def main():
    print(f"merge vs config_loader: {same_as_loader()} configs")
    print(f"code defaults vs config_loader.DEFAULTS: {code_defaults()} keys")
    print(f"schema defaults self-validate: {defaults_validate()} keys")
    print(f"sweep configs without errors: {sweeps_pass()} configs")
    overlay_rules()
    loader_rules()
    z0_and_rig()
    attitude_rule()
    repo_default_frames()
    form_builds()
    print(f"preview configs reproduce their source: {preview_configs()} configs")
    print(f"preview frame count vs rendered: {frame_counts()} scenarios on disk")
    print("ALL PASSED" if not FAILS else f"{len(FAILS)} FAILED")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
