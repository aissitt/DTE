#!/usr/bin/env python3
"""Collect 3DGS held-out metrics (metrics.py results.json) into one CSV."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, help="trainable HLoc dirs, one per line")
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--iteration", default="ours_30000")
    args = ap.parse_args()

    rows = []
    for line in Path(args.manifest).read_text().splitlines():
        if not line.strip():
            continue
        hd = Path(line.strip())
        regime, scene = hd.parent.name, hd.name
        run = Path(args.runs_root) / regime / scene
        res = run / "results.json"
        n_test = len((hd / "sparse" / "0" / "test_images.txt").read_text().split()) if (hd / "sparse" / "0" / "test_images.txt").is_file() else ""
        if res.is_file():
            m = json.loads(res.read_text()).get(args.iteration, {})
            rows.append([regime, scene, m.get("PSNR", ""), m.get("SSIM", ""), m.get("LPIPS", ""), n_test, "ok"])
        else:
            rows.append([regime, scene, "", "", "", n_test, "missing"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["regime", "scene", "psnr", "ssim", "lpips", "n_test_views", "status"])
        w.writerows(rows)
    for r in rows:
        print(" ".join(map(str, r)))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
