#!/usr/bin/env python3
"""Performance retention of the physical-trained YOLO models.

Reads eval_yolo.py CSVs and writes one row per (task, axis, perturbation, viewpoint):
    retention = perturbed mAP@0.5 / baseline mAP@0.5
The baseline is the matched unperturbed scenario, Sentinel-6 NMC LVLH physical
(set physical_test, orbit NMC, attitude lvlh), pooled over cameras for viewpoint
"all" and restricted to the same viewpoint otherwise.

Axes:
    distance     robustness_dist1.5x, robustness_dist2x     (1x standoff baseline)
    solar_phase  robustness_t+3mo, robustness_t+6mo      (start-time shift)
    attitude     physical_test NMC tumble6dpm, tumble30dpm
    orbit        physical_test VBAR lvlh
    viewpoint    physical_test NMC lvlh hilmi vs chaser (baseline is the chaser)
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evals", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--baseline-set", default="physical_test")
    args = ap.parse_args()

    rows = []
    for p in args.evals:
        rows.extend(csv.DictReader(open(p)))
    for r in rows:
        r["task"] = f'{r["task"]}:{r.get("gt", "grouped")}'
    lut = {(r["model"], r["task"], r["set"], r["group_by"], r["group_value"]): r for r in rows}
    models = sorted({(r["model"], r["task"]) for r in rows})
    sets = sorted({r["set"] for r in rows})

    def get(model, task, set_, gb, gv):
        r = lut.get((model, task, set_, gb, gv))
        return (float(r["map50"]), float(r["map50_95"]), int(r["n_images"])) if r else None

    out = []
    for model, task in models:
        def base(vp):
            if vp == "all":
                return get(model, task, args.baseline_set, "orbit+attitude", "NMC+lvlh")
            return get(model, task, args.baseline_set, "orbit+attitude+viewpoint", f"NMC+lvlh+{vp}")

        cases = []
        for s in sets:
            if s.startswith("robustness_"):
                tag = s[len("robustness_"):]
                axis = "distance" if tag.startswith("dist") else "solar_phase"
                for vp in ("all", "chaser", "hilmi"):
                    pert = get(model, task, s, "all", "all") if vp == "all" else get(model, task, s, "viewpoint", vp)
                    cases.append((axis, tag, vp, base(vp), pert))
        for att in ("tumble6dpm", "tumble30dpm"):
            for vp in ("all", "chaser", "hilmi"):
                pert = (get(model, task, args.baseline_set, "orbit+attitude", f"NMC+{att}") if vp == "all" else
                        get(model, task, args.baseline_set, "orbit+attitude+viewpoint", f"NMC+{att}+{vp}"))
                cases.append(("attitude", att, vp, base(vp), pert))
        for vp in ("all", "chaser", "hilmi"):
            pert = (get(model, task, args.baseline_set, "orbit+attitude", "VBAR+lvlh") if vp == "all" else
                    get(model, task, args.baseline_set, "orbit+attitude+viewpoint", f"VBAR+lvlh+{vp}"))
            cases.append(("orbit", "VBAR", vp, base(vp), pert))
        cases.append(("viewpoint", "hilmi", "hilmi", base("chaser"), base("hilmi")))

        for axis, pert_name, vp, b, p in cases:
            if b is None or p is None:
                continue
            ret = p[0] / b[0] if b[0] > 0 else float("nan")
            out.append([model, task, axis, pert_name, vp, f"{b[0]:.4f}", f"{p[0]:.4f}", f"{ret:.4f}",
                        f"{p[1]:.4f}", b[2], p[2]])

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "task", "axis", "perturbation", "viewpoint", "baseline_map50", "perturbed_map50",
                    "retention", "perturbed_map50_95", "n_baseline_images", "n_perturbed_images"])
        w.writerows(out)
    for r in out:
        print(" ".join(map(str, r)))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
