"""The Blender command for a config, an sbatch script around it, starter overlays, and
environment checks."""

import importlib.util
import json
import os
import shlex
import shutil
import subprocess
from pathlib import Path

from .config import REPO

SBATCH = """#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH --partition={partition}
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={mem}
#SBATCH --time={time}
#SBATCH --output={log_dir}/%x_%j.out
#SBATCH --error={log_dir}/%x_%j.err
set -euo pipefail
mkdir -p {log_dir}
export LD_LIBRARY_PATH="{blender_dir}/lib_x11${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
sleep {settle}
md5sum {repo}/Scene/*.py {repo}/Shaders/*.osl {config}
{command}
"""

STARTERS = {
    "inspection": {
        "RSO_name": "Jason-1", "inspection_orbit": "NMC", "delta_x": 64.8, "orbit_radius_km": 7090.0,
        "start_time": "2025-02-08 08:46:03", "rso_attitude_mode": "tumble", "rso_cam_fixed": False,
        "rso_tumble_rate_x_deg_min": 6.0, "rso_tumble_rate_y_deg_min": 4.0, "rso_tumble_rate_z_deg_min": 2.0,
        "framerate": 0.1, "output_path": "outputs",
        "hilmi_cameras": {"enable": True, "render": True, "export": True, "vision_convention": True,
                          "vbar_offset_m": 16.2, "hbar_offset_m": 16.2},
    },
    "turntable": {
        "RSO_name": "Jason-1", "inspection_orbit": "TURNTABLE", "output_path": "outputs",
        "turntable": {"distances_m": [20.0, 30.0], "n_per_shell": 125},
    },
    "ephemeris": {
        "RSO_name": "Jason-1", "inspection_orbit": "EPHEMERIS_CSV", "ephemeris_csv": "mission.csv",
        "camera_preset": "inspection_default", "output_path": "outputs",
    },
}


OPTIONAL_BLENDER_MODULES = {"OpenEXR": "only labeling_tools/probe_exr_depth.py"}


def find_blender(cfg=None):
    """$BLENDER, then blender on PATH, then ~/blender/blender."""
    for c in (os.environ.get("BLENDER"), shutil.which("blender"), str(Path.home() / "blender" / "blender")):
        if c and Path(c).exists():
            return c
    return None


def blender_command(config, blender=None, extra=()):
    blender = blender or find_blender() or "blender"
    cmd = [blender, "-b", str(REPO / "Scene" / "programmatic_setup.blend"), "--python-exit-code", "1",
           "-P", str(REPO / "Scene" / "run.py"), "--", "--project_root", str(REPO),
           "--config", str(Path(config).resolve()), *extra, "--run"]
    return cmd


PREVIEW_PATTERNS = ("COPLANAR", "VBAR", "NMC", "CORKSCREW")
PREVIEW_OFF = {"plot_orbit": False, "export_chaser_transforms": False, "export_object_transforms": False,
               "save_orbit_summary": False, "resume": False, "megapose_export": False, "intrinsics_only": False,
               "mode": "single"}


def _deep_set(cfg, dotted, value):
    node = cfg
    parts = dotted.split(".")
    for p in parts[:-1]:
        if not isinstance(node.get(p), dict):
            node[p] = {}
        node = node[p]
    node[parts[-1]] = value


def preview_config(config, out_dir, overrides):
    """A self-contained overlay for a preview run: the merged config of `config` with `overrides`
    (dotted keys) applied, written to out_dir. Raises ValueError for patterns previews do not cover."""
    from .config import merge
    m = merge(config, derived=False)
    cfg = {k: v for k, v in m.config.items() if k not in ("configs", "project_root")}
    pattern = str(cfg.get("inspection_orbit", "")).upper()
    if pattern not in PREVIEW_PATTERNS:
        raise ValueError(f"previews cover the {', '.join(PREVIEW_PATTERNS)} patterns, not {pattern}")
    for k, v in {**PREVIEW_OFF, **overrides}.items():
        _deep_set(cfg, k, v)
    lbl = cfg.get("labeling")
    if isinstance(lbl, dict):
        target = lbl["dte"] if isinstance(lbl.get("dte"), dict) else lbl
        target["enable"] = False
        target["render_masks"] = False
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "preview_config.json"
    path.write_text(json.dumps(cfg, indent=2) + "\n")
    return path, cfg


def scene_command(config, out_blend, frames=None, blender=None):
    """Blender command that builds the scene for `config` (keyframed, nothing rendered) and saves it
    to out_blend with absolute paths, so it opens or appends from any folder."""
    out_blend = Path(out_blend).resolve()
    over = {"save_frames": False, "output_path": str(out_blend.parent / "outputs")}
    if frames:
        over["frame_chunk_end"] = int(frames)
    path, _ = preview_config(config, out_blend.parent, over)
    save = ("import bpy\ntry:\n    bpy.ops.file.make_paths_absolute()\nexcept Exception as e:\n"
            "    print('[dte] make_paths_absolute:', e)\n"
            f"bpy.ops.wm.save_as_mainfile(filepath={str(out_blend)!r}, copy=True)\nprint('[dte] saved', {str(out_blend)!r})")
    cmd = blender_command(path, blender)
    i = cmd.index("--")
    return cmd[:i] + ["--python-expr", save] + cmd[i:]


def still_command(config, frame, out_dir, scale=0.5, monitoring=False, blender=None):
    """Blender command that renders one chaser frame of `config` at `scale` of its resolution into
    out_dir, which is emptied first. Returns (command, expected image glob pattern)."""
    import shutil as _sh
    out_dir = Path(out_dir).resolve()
    if out_dir.exists():
        _sh.rmtree(out_dir)
    from .config import merge
    cam = merge(config, derived=False).config.get("camera") or {}
    rx = int(cam.get("resolution_x", 640))
    ry = int(cam.get("resolution_y", rx))
    over = {"save_frames": True, "render_chaser": True, "output_path": str(out_dir / "outputs"),
            "frame_chunk_start": int(frame), "frame_chunk_end": int(frame) + 1,
            "camera.resolution_x": max(16, round(rx * scale)), "camera.resolution_y": max(16, round(ry * scale)),
            "hilmi_cameras.render": bool(monitoring), "render_depth": False}
    path, _ = preview_config(config, out_dir, over)
    return blender_command(path, blender), f"frame_{int(frame):05}.png"


def find_still(out_dir, name):
    hits = sorted(Path(out_dir).rglob(name))
    chaser = [h for h in hits if "hilmi" not in str(h).lower() and "mask" not in str(h).lower()]
    return (chaser or hits or [None])[0], hits


def blender_env(blender):
    """Environment for a Blender subprocess: its bundled X11 libraries on the library path and no
    CLI_OUTPUT_PATH, which would redirect a preview into a real dataset folder."""
    env = dict(os.environ)
    env.pop("CLI_OUTPUT_PATH", None)
    x11 = Path(blender).resolve().parent / "lib_x11"
    if x11.is_dir():
        env["LD_LIBRARY_PATH"] = f"{x11}:{env['LD_LIBRARY_PATH']}" if env.get("LD_LIBRARY_PATH") else str(x11)
    return env


def sbatch_script(config, partition, time, mem="8G", cpus=8, log_dir=None, job_name=None, extra=(), settle=120):
    blender = find_blender() or "blender"
    log_dir = log_dir or str(Path.cwd() / "logs")
    cmd = " ".join(shlex.quote(c) for c in blender_command(config, blender, extra))
    return SBATCH.format(job_name=job_name or f"dte_{Path(config).resolve().parent.name}", partition=partition,
                         cpus=cpus, mem=mem, time=time, log_dir=log_dir, blender_dir=str(Path(blender).parent),
                         repo=str(REPO), config=shlex.quote(str(Path(config).resolve())), command=cmd,
                         settle=int(settle))


def write_starter(kind, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "config.json"
    if path.exists():
        raise FileExistsError(f"{path} exists")
    cfg = dict(STARTERS[kind], output_path=str((folder / "outputs").resolve()))
    path.write_text(json.dumps(cfg, indent=2) + "\n")
    return path


def _run_blender(blender, args, timeout):
    """Run Blender with its bundled X11 libraries on the library path, as the sbatch files do,
    so it starts on headless nodes."""
    env = blender_env(blender)
    try:
        return subprocess.run([blender, *args], capture_output=True, text=True, timeout=timeout, env=env)
    except Exception as e:
        return subprocess.CompletedProcess([blender, *args], 1, "", str(e))


def _tail(r):
    text = (r.stderr or r.stdout or "").strip().splitlines()
    return text[-1][:200] if text else f"exit code {r.returncode}"


def doctor(cfg, check_blender_python=False):
    """Environment and asset checks; returns (ok, label, detail) rows."""
    rows = []
    b = find_blender()
    if b:
        r = _run_blender(b, ["--version"], 120)
        lines = [ln for ln in r.stdout.splitlines() if ln.startswith("Blender ")]
        if r.returncode == 0 and lines:
            rows.append((True, "Blender", f"{b} ({lines[0].strip()})"))
        else:
            rows.append((False, "Blender", f"{b} does not start: {_tail(r)}"))
    else:
        rows.append((False, "Blender", "not found; set $BLENDER or put blender on PATH"))
    if b and check_blender_python:
        mods = ["skyfield", "numpy", "matplotlib", "sklearn", "OpenEXR", "cv2", "pycocotools", "pandas"]
        code = "import importlib.util as u;print('DTE_MISSING:'+','.join(m for m in %r if u.find_spec(m) is None))" % mods
        r = _run_blender(b, ["-b", "--python-expr", code], 300)
        miss = next((ln.split(":", 1)[1] for ln in r.stdout.splitlines() if ln.startswith("DTE_MISSING:")), None)
        if miss is None:
            rows.append((False, "Blender Python packages", f"Blender did not run the check: {_tail(r)}"))
        else:
            missing = [m for m in miss.split(",") if m]
            need = [m for m in missing if m not in OPTIONAL_BLENDER_MODULES]
            opt = [m for m in missing if m in OPTIONAL_BLENDER_MODULES]
            detail = f"missing: {', '.join(need)}; run install_blender_packages.py -p {b}" if need else "all present"
            if opt:
                detail += "; optional, missing: " + ", ".join(f"{m} ({OPTIONAL_BLENDER_MODULES[m]})" for m in opt)
            rows.append((not need, "Blender Python packages", detail))
    for mod in ("numpy", "skyfield", "matplotlib", "jsonschema"):
        rows.append((importlib.util.find_spec(mod) is not None, f"Python: {mod}", "for the dte command"))
    eph = REPO / cfg.get("ephemeris_file", "Skyfield/de430t.bsp")
    rows.append((eph.exists(), "Ephemeris", str(eph)))
    tex = REPO / "Textures"
    need = ["topography_10k_linear.png", "earth_landocean_8K_gray.png"]
    miss = [n for n in need if not (tex / n).exists()]
    rows.append((not miss, "Earth textures", "missing: " + ", ".join(miss) if miss else str(tex)))
    gpu = shutil.which("nvidia-smi")
    if gpu:
        r = subprocess.run([gpu, "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True)
        names = ", ".join(sorted(set(r.stdout.split("\n")) - {""}))
        ok = r.returncode == 0 and bool(names)
        rows.append((ok, "NVIDIA GPU", names if ok else "none visible on this node (expected on a login node; "
                     "needed where the render runs)"))
    else:
        rows.append((False, "NVIDIA GPU", "nvidia-smi not found; physics-grounded renders need OptiX"))
    return rows
