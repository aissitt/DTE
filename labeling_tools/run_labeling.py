#!/usr/bin/env python3
"""
Headless labeling runner that reads DTE config.json and launches the
multi-path renderer using pre-sliced component .blend files.
"""

from __future__ import annotations

import shutil
import subprocess as sp
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Scene"))
from config_loader import find_repo_root, load_run_config  # noqa: E402


def _resolve_path(base: Path, value: str | None) -> Path | None:
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    p = Path(value)
    if p.is_absolute():
        return p
    return (base / p).resolve()


def _as_bool(v, default=False):
    if v is None:
        return default
    return bool(v)


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Run DTE labeling (optionally dry-run)")
    ap.add_argument("--dry-run", action="store_true", help="Resolve paths and print command, but do not run Blender")
    args = ap.parse_args()

    repo_root = find_repo_root(Path(__file__))
    cfg = load_run_config(project_root=repo_root)
    label_cfg = cfg.get("labeling", {})

    sat = cfg.get("RSO_name", "RSO")
    tools_root = (repo_root / "labeling_tools").resolve()

    blender_path = label_cfg.get("blender_path") or shutil.which("blender") or (
        r"C:\Program Files\Blender Foundation\Blender 4.3\blender.exe"
    )
    segmented_blend = label_cfg.get("segmented_blend") or (
        f"CAD/segmented_blend/sat_components_{sat}.blend"
    )
    labels_json = label_cfg.get("labels_json") or (
        f"labeling_tools/class_keys/labels_{sat}.json"
    )
    output_root = label_cfg.get("output_root", "labeling_tools/images")

    render_py = label_cfg.get(
        "render_script",
        "labeling_tools/render_multi_paths.py",
    )
    subproc_py = label_cfg.get(
        "subproc_script",
        "labeling_tools/render_multi_paths_subproc.py",
    )

    res = label_cfg.get("res") or [
        int(cfg.get("camera", {}).get("resolution_x", 640)),
        int(cfg.get("camera", {}).get("resolution_y", 640)),
    ]
    fps = int(cfg.get("framerate", 1))
    seconds = float(label_cfg.get("seconds", 4))
    engine = cfg.get("render_engine", "BLENDER_EEVEE_NEXT")
    az = float(label_cfg.get("az", 45.0))
    el = float(label_cfg.get("el", 20.0))
    dist = float(label_cfg.get("dist", 2.0))
    depth = label_cfg.get("depth", "none")
    paths = label_cfg.get("paths") or ["orbit(deg=360,el=20)"]

    persp = _as_bool(label_cfg.get("persp"), False)
    encode = _as_bool(label_cfg.get("encode"), False)
    skip_existing = _as_bool(label_cfg.get("skip_existing"), True)

    blender_path = str(_resolve_path(repo_root, blender_path) or blender_path)
    segmented_blend = str(_resolve_path(repo_root, segmented_blend) or segmented_blend)
    labels_json = str(_resolve_path(repo_root, labels_json) or labels_json)
    output_root = str(_resolve_path(repo_root, output_root) or output_root)
    render_py = str(_resolve_path(repo_root, render_py) or render_py)
    subproc_py = str(_resolve_path(repo_root, subproc_py) or subproc_py)

    if args.dry_run:
        print("[DRY-RUN] repo_root:", repo_root)
        print("[DRY-RUN] sat:", sat)
        print("[DRY-RUN] blender_path:", blender_path)
        print("[DRY-RUN] segmented_blend:", segmented_blend)
        print("[DRY-RUN] labels_json:", labels_json)
        print("[DRY-RUN] output_root:", output_root)
        print("[DRY-RUN] render_py:", render_py)
        print("[DRY-RUN] subproc_py:", subproc_py)
        print("[DRY-RUN] res:", res, "fps:", fps, "seconds:", seconds, "engine:", engine)
        print("[DRY-RUN] az/el/dist:", az, el, dist, "depth:", depth)
        print("[DRY-RUN] paths:", paths)
        print("[DRY-RUN] persp:", persp, "encode:", encode, "skip_existing:", skip_existing)
        return 0

    if not Path(segmented_blend).exists():
        print(f"[ERROR] Missing segmented .blend: {segmented_blend}")
        print("        Run the slicing step and save sat_components_<SAT>.blend.")
        return 2

    if not Path(render_py).exists():
        print(f"[ERROR] Missing render script: {render_py}")
        return 2

    if not Path(subproc_py).exists():
        print(f"[ERROR] Missing subproc runner: {subproc_py}")
        return 2

    label_arg = None
    if Path(labels_json).exists():
        label_arg = labels_json
    else:
        print(f"[WARN] labels.json not found: {labels_json} (masks will still render)")

    cmd = [
        "python",
        subproc_py,
        "--blender",
        blender_path,
        "--blend",
        segmented_blend,
        "--render_py",
        render_py,
        "--out",
        output_root,
        "--sat",
        sat,
        "--res",
        str(res[0]),
        str(res[1]),
        "--fps",
        str(fps),
        "--seconds",
        str(seconds),
        "--engine",
        engine,
        "--az",
        str(az),
        "--el",
        str(el),
        "--dist",
        str(dist),
        "--depth",
        str(depth),
        "--paths",
        *paths,
    ]
    if label_arg:
        cmd += ["--labels", label_arg]
    if persp:
        cmd += ["--persp"]
    if encode:
        cmd += ["--encode"]
    if skip_existing:
        cmd += ["--skip_existing"]

    print("[RUN]", " ".join(cmd))
    res = sp.run(cmd, cwd=str(tools_root))
    return int(res.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
