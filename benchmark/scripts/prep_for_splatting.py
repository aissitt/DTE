#!/usr/bin/env python3
"""Prepare HLoc outputs of the curated test scenes for 3DGS training.

Adapted from benchmark_rev2/scripts/prep_for_splatting.py. For each scene in
--manifest (absolute scene paths):
    1. promote the largest sub-model under sparse/0/models/N/ to sparse/0/;
    2. ensure <hloc_dir>/images exists (run.py copies the registered images there;
       otherwise symlink the raw chaser_images);
    3. run split_colmap.py (every-8th registered frame held out, sorted by name,
       the same rule as 3DGS --eval);
    4. list the HLoc dir in the trainable manifest when >= --min-registered images
       are registered.
"""

from __future__ import annotations

import argparse
import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path

BIN_FILES = ("cameras.bin", "images.bin", "points3D.bin", "frames.bin", "rigs.bin")
SCRIPTS = Path(__file__).resolve().parent


def count_registered(images_bin: Path) -> int:
    if not images_bin.is_file():
        return 0
    with images_bin.open("rb") as f:
        return struct.unpack("<Q", f.read(8))[0]


def promote_largest_submodel(sparse0: Path) -> tuple[str, int, int]:
    """If sparse/0/models/N/ has more registered images than sparse/0, promote it.

    Returns (action, old_n, new_n). action is one of 'kept', 'promoted',
    'promoted-from-empty', 'none'. Idempotent: a second call is a no-op
    because the promoted bins sit in sparse/0 and no larger sub-model exists.
    """
    models_root = sparse0 / "models"
    if not models_root.is_dir():
        return "none", count_registered(sparse0 / "images.bin"), count_registered(sparse0 / "images.bin")

    current_n = count_registered(sparse0 / "images.bin")
    best_dir, best_n = None, current_n
    for sub in sorted(models_root.iterdir()):
        if not sub.is_dir():
            continue
        n = count_registered(sub / "images.bin")
        if n > best_n:
            best_dir, best_n = sub, n

    if best_dir is None:
        return "kept", current_n, current_n

    backup = sparse0 / "backup_original"
    if not backup.exists():
        backup.mkdir()
        for f in BIN_FILES:
            src = sparse0 / f
            if src.is_file():
                shutil.copy2(src, backup / f)

    for f in BIN_FILES:
        src = best_dir / f
        dst = sparse0 / f
        if src.is_file():
            shutil.copy2(src, dst)
        elif dst.is_file():
            dst.unlink()

    stale_ply = sparse0 / "points3D.ply"
    if stale_ply.exists():
        stale_ply.unlink()

    action = "promoted" if current_n > 0 else "promoted-from-empty"
    return action, current_n, best_n


def prep_scene(scene_dir: Path, hloc_dir: Path, min_registered: int) -> tuple[bool, str]:
    sparse = hloc_dir / "sparse" / "0"
    if not (scene_dir / "chaser_images").is_dir():
        return False, "raw chaser_images missing"
    if not sparse.is_dir():
        return False, "no sparse/0"
    action, old_n, new_n = promote_largest_submodel(sparse)
    if action in ("promoted", "promoted-from-empty"):
        print(f"    [promote] {scene_dir.name}: sparse/0 {old_n} -> {new_n} (from sub-model)")
    images_bin = sparse / "images.bin"
    if not images_bin.is_file():
        return False, "no images.bin"
    img_link = hloc_dir / "images"
    if not img_link.exists():
        img_link.symlink_to(scene_dir / "chaser_images")
    n = count_registered(images_bin)
    if n < min_registered:
        return False, f"only {n} registered (< {min_registered})"
    split = subprocess.run([sys.executable, str(SCRIPTS / "split_colmap.py"), "--scene_dir", str(hloc_dir)],
                           capture_output=True, text=True)
    if split.returncode != 0:
        return False, f"split_colmap failed: {split.stderr.strip()[:100]}"
    return True, f"{n} registered"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--hloc-root", required=True)
    ap.add_argument("--out-manifest", required=True)
    ap.add_argument("--min-registered", type=int, default=50)
    args = ap.parse_args()

    scenes = [Path(l.strip()) for l in Path(args.manifest).read_text().splitlines() if l.strip()]
    trainable, excluded = [], []
    for sd in scenes:
        hd = Path(args.hloc_root) / sd.parent.parent.name / sd.name
        ok, reason = prep_scene(sd, hd, args.min_registered)
        print(f"  {'OK ' if ok else 'EXC'} {sd.parent.parent.name}/{sd.name}: {reason}")
        (trainable if ok else excluded).append((hd, reason))
    Path(args.out_manifest).write_text("".join(f"{hd}\n" for hd, _ in trainable))
    summary = {"min_registered": args.min_registered, "trainable": [str(h) for h, _ in trainable],
               "excluded": [{"hloc_dir": str(h), "reason": r} for h, r in excluded]}
    Path(args.out_manifest).with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(f"{len(trainable)} trainable, {len(excluded)} excluded -> {args.out_manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
