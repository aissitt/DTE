#!/usr/bin/env python3
"""Scan the curated dataset and write scene manifests for the benchmark phases.

Writes under DTE_BENCH_WORK/manifests/:
    scenes_<regime>_<split>.txt    complete scenes, one absolute path per line
    hloc_test.txt                  physical and heuristic test scenes (HLoc / 3DGS input)
    robustness.txt                 complete robustness scenes
    scene_index.csv                every scene found, with metadata and completeness
Only scenes with images, grouped labels for all five cameras and transforms_body.json
are listed. The script exits 1 unless the complete scenes are exactly the official split in
split/ (paths relative to DTE_DATA); --no-split-check skips that check, and --expect N
additionally requires exactly N complete main scenes.
"""

from __future__ import annotations

import argparse
import csv
import sys

from common import (CAMERAS, MANIFESTS, REGIMES, SPLITS, _data_root, camera_dirs, list_scene_dirs,
                    scene_complete, scene_meta, split_scenes)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--expect", type=int, default=None)
    ap.add_argument("--expect-robustness", type=int, default=None)
    ap.add_argument("--no-split-check", action="store_true")
    args = ap.parse_args()

    MANIFESTS.mkdir(parents=True, exist_ok=True)
    rows = []
    n_main = 0
    listed = {}
    for regime in REGIMES:
        for split in SPLITS:
            ok_dirs = []
            for d in list_scene_dirs(regime, split):
                ok, why = scene_complete(d)
                rows.append((d, regime, split, ok, why))
                if ok:
                    ok_dirs.append(d)
            listed[f"{regime}_{split}"] = ok_dirs
            (MANIFESTS / f"scenes_{regime}_{split}.txt").write_text("".join(f"{d}\n" for d in ok_dirs))
            n_main += len(ok_dirs)
            print(f"{regime}/{split}: {len(ok_dirs)} complete")
    hloc = []
    for regime in REGIMES:
        hloc += [l for l in (MANIFESTS / f"scenes_{regime}_test.txt").read_text().splitlines() if l.strip()]
    (MANIFESTS / "hloc_test.txt").write_text("".join(f"{l}\n" for l in hloc))
    print(f"hloc_test: {len(hloc)} scenes")
    rob = []
    for d in list_scene_dirs(robustness=True):
        ok, why = scene_complete(d)
        rows.append((d, "robustness", d.parent.name, ok, why))
        if ok:
            rob.append(d)
    (MANIFESTS / "robustness.txt").write_text("".join(f"{d}\n" for d in rob))
    listed["robustness"] = rob
    print(f"robustness: {len(rob)} complete")

    with open(MANIFESTS / "scene_index.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "group", "split", "complete", "reason", "rso", "orbit", "attitude", "dx_m",
                    "start_time", "regime_meta"] + [f"n_{c}" for c in CAMERAS])
        for d, group, split, ok, why in rows:
            try:
                m = scene_meta(d)
            except Exception:
                m = {k: "" for k in ("rso", "orbit", "attitude", "dx_m", "start_time", "regime")}
            counts = []
            for c in CAMERAS:
                img, _ = camera_dirs(d, c)
                counts.append(len(list(img.glob("*.png"))) if img.is_dir() else 0)
            w.writerow([d, group, split, int(ok), why, m["rso"], m["orbit"], m["attitude"], m["dx_m"],
                        m["start_time"], m["regime"]] + counts)
            if not ok:
                print(f"  incomplete: {d} ({why})")

    if not args.no_split_check:
        root = _data_root()
        bad = 0
        for name, dirs in listed.items():
            have = {str(d.relative_to(root)) for d in dirs}
            want = set(split_scenes(name))
            for x in sorted(want - have):
                print(f"[FAIL] {name}: official scene missing or incomplete: {x}", file=sys.stderr)
            for x in sorted(have - want):
                print(f"[FAIL] {name}: scene not in the official split: {x}", file=sys.stderr)
            bad += len(want ^ have)
        if bad:
            return 1
        print("complete scenes match the official split")
    if args.expect is not None and n_main != args.expect:
        print(f"[FAIL] expected {args.expect} complete main scenes, found {n_main}", file=sys.stderr)
        return 1
    if args.expect_robustness is not None and len(rob) != args.expect_robustness:
        print(f"[FAIL] expected {args.expect_robustness} robustness scenes, found {len(rob)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
