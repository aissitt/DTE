#!/usr/bin/env python3
"""Render multiple camera paths, one fresh Blender process per path.

Separate processes sidestep Eevee state/caching bleeding across paths.
"""

import argparse
import subprocess as sp
import re
from pathlib import Path


def parse_args():
    ap = argparse.ArgumentParser(description="Run multi-path renders via separate Blender processes")
    ap.add_argument("--blender", default="blender", help="Blender executable on PATH (default: blender)")
    ap.add_argument("--blend", required=True, help="Path to .blend file (sat_setup_components for this SAT)")
    ap.add_argument("--render_py", default="render_multi_paths.py",
                    help="Inside-Blender render script that supports --paths (default: render_multi_paths.py)")

    ap.add_argument("--out", default="images", help="Root output folder (each path gets its own subfolder)")
    ap.add_argument("--sat", default="", help="Satellite name for folder prefixes; if empty, inside script derives it")
    ap.add_argument("--labels", default="", help="labels.json to colorize masks (HEX->name)")

    ap.add_argument("--res", type=int, nargs=2, default=[640, 640], help="Resolution W H")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--engine", default="BLENDER_EEVEE_NEXT", help="BLENDER_EEVEE_NEXT / BLENDER_EEVEE / CYCLES")
    ap.add_argument("--persp", action="store_true", help="Use perspective camera (default: orthographic)")
    ap.add_argument("--encode", action="store_true", help="Also encode rgb.mp4 and mask_color.mp4 per path")
    ap.add_argument("--depth", default="none", choices=["none", "exr", "png16", "rgba"],
                    help="Depth output: none | exr | png16 | rgba (forwarded to render script)")

    ap.add_argument("--az", type=float, default=45.0, help="Default azimuth for paths that rely on it")
    ap.add_argument("--el", type=float, default=20.0, help="Default elevation for paths that rely on it")
    ap.add_argument("--dist", type=float, default=2.0, help="Default distance factor for paths that rely on it")

    ap.add_argument("--paths", nargs="+", required=True,
                    help='Path presets (each as a single token), e.g. "orbit(deg=360,el=15)"')

    ap.add_argument("--skip_existing", action="store_true",
                    help="Skip a path if its output mp4 already exists in the expected folder")

    return ap.parse_args()


def path_base(tok: str) -> str:
    """Extract preset name before '(' for prefix matching."""
    m = re.match(r"^([A-Za-z_]\w*)", tok.strip())
    return m.group(1) if m else tok.strip()


def run(cmd, cwd=None):
    print(">>", " ".join(str(x) for x in cmd))
    res = sp.run(cmd, cwd=cwd)
    if res.returncode != 0:
        raise RuntimeError("Command failed")


def find_output_folder(out_root: Path, sat: str, token: str) -> Path | None:
    base = path_base(token)
    cand = sorted(out_root.glob(f"{sat}_{base}*")) if sat else sorted(out_root.glob(f"*_{base}*"))
    return cand[0] if cand else None


def main():
    a = parse_args()

    blend = Path(a.blend).resolve()
    render_py = Path(a.render_py).resolve()
    out_root = Path(a.out).resolve()
    labels = Path(a.labels).resolve() if a.labels else None

    assert blend.exists(), f".blend not found: {blend}"
    assert render_py.exists(), f"Render script not found: {render_py}"
    out_root.mkdir(parents=True, exist_ok=True)
    if labels:
        assert labels.exists(), f"labels.json not found: {labels}"

    print(f"[SETUP] blend={blend}\n        render_py={render_py}\n        out_root={out_root}")

    for token in a.paths:
        if a.skip_existing and a.sat:
            path_dir = find_output_folder(out_root, a.sat, token)
            if path_dir:
                rgb_mp4 = path_dir / "rgb.mp4"
                mask_mp4 = path_dir / "mask_color.mp4"
                if rgb_mp4.exists() and mask_mp4.exists():
                    print(f"[SKIP] {token} -> {path_dir.name} (mp4s already exist)")
                    continue

        cmd = [
            a.blender, "-b", str(blend), "--python", str(render_py), "--",
            "--out", str(out_root),
            "--res", str(a.res[0]), str(a.res[1]),
            "--fps", str(a.fps), "--seconds", str(a.seconds),
            "--engine", a.engine,
            "--az", str(a.az), "--el", str(a.el), "--dist", str(a.dist),
            "--paths", token,
            "--depth", a.depth,
        ]
        if a.sat:
            cmd += ["--sat", a.sat]
        if labels:
            cmd += ["--labels", str(labels)]
        if a.persp:
            cmd += ["--persp"]
        if a.encode:
            cmd += ["--encode"]

        print(f"\n[PATH] {token}")
        run(cmd)

        path_dir = find_output_folder(out_root, a.sat, token)
        if path_dir:
            rgb_dir = path_dir / "rgb"
            msk_dir = path_dir / "mask_color"
            rgb_pngs = sorted(rgb_dir.glob("rgb_*.png"))
            msk_pngs = sorted(msk_dir.glob("mask_*.png"))
            print(f"[DONE] {path_dir.name}")
            print(f"       RGB frames:  {len(rgb_pngs)}  | mp4: {(path_dir/'rgb.mp4').exists()}")
            print(f"       MASK frames: {len(msk_pngs)}  | mp4: {(path_dir/'mask_color.mp4').exists()}")
        else:
            print("[WARN] Could not locate output folder (prefix match) for:", token)

    print("\nAll paths finished.")


if __name__ == "__main__":
    main()
