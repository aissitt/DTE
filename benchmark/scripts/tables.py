#!/usr/bin/env python3
"""Print the reference-result tables from DTE_BENCH_WORK/results.

    yolo        mAP on the Sentinel-6 test frames, mean +- sample std over seeds
    hloc        fraction of chaser frames in the largest HLoc model, mean (min-max) over runs
    3dgs        PSNR from ground-truth poses, mean (max - min) over repeats, and from HLoc poses
    retention   chaser-camera retention of the physics-grounded-trained models over seeds
    peek        explanation stability S_map over seeds, S_rvc for distance, seed reference
"""

from __future__ import annotations

import argparse
import glob
import re

import pandas as pd

from common import RESULTS

REGIMES = ("physical", "heuristic")


def short(scene: str) -> str:
    return re.sub(r"_dx[\d.]+|_ecl|_brdf", "", scene.replace("Sentinel-6_LEO_", ""))


def pm(m, s, nd=3):
    return f"{m:.{nd}f} +- {s:.{nd}f}"


def numbered(pattern: str) -> list[str]:
    return sorted(glob.glob(str(RESULTS / pattern)), key=lambda f: int(re.findall(r"(\d+)\.csv$", f)[0]))


def yolo():
    t = pd.read_csv(RESULTS / "yolo_seed_table.csv")
    t = t[t["gt"] == "grouped"]
    print("YOLO26s, Sentinel-6 test frames, mean +- std over seeds")
    print(f"{'task':5s} {'trained on':10s} | {'heuristic test 0.5':>18s} {'0.5:0.95':>16s} | {'physical test 0.5':>18s} {'0.5:0.95':>16s}")
    for task in ("det", "seg"):
        for r in REGIMES:
            cells = []
            for s in ("heuristic_test", "physical_test"):
                x = t[(t["task"] == task) & (t["regime"] == r) & (t["set"] == s)].iloc[0]
                cells += [pm(x["map50_mean"], x["map50_std"]), pm(x["map50_95_mean"], x["map50_95_std"])]
            print(f"{task:5s} {r:10s} | {cells[0]:>18s} {cells[1]:>16s} | {cells[2]:>18s} {cells[3]:>16s}  (n={int(x['n_seeds'])})")


def hloc():
    fs = numbered("hloc_metrics_run*.csv")
    if not fs:
        print("no hloc_metrics_run*.csv")
        return
    d = pd.concat([pd.read_csv(f).assign(run=i) for i, f in enumerate(fs)])
    d["s"] = d["scene"].map(short)
    print(f"HLoc, fraction of chaser frames in the largest model, mean (min-max) over {len(fs)} runs")
    g = d.groupby(["s", "regime"]).registered_frac.agg(["mean", "min", "max"])
    for s in sorted(d["s"].unique()):
        cells = [f"{g.loc[(s, r), 'mean']:.2f} ({g.loc[(s, r), 'min']:.2f}-{g.loc[(s, r), 'max']:.2f})" for r in REGIMES]
        print(f"{s:16s} physical {cells[0]:18s} heuristic {cells[1]}")
    r = d.groupby(["regime", "run"]).registered_frac.mean().groupby("regime").agg(["mean", "std"])
    print("over scenarios: " + ", ".join(f"{k} {pm(r.loc[k, 'mean'], r.loc[k, 'std'], 2)}" for k in REGIMES))
    print(f"largest fraction {d['registered_frac'].max():.2f}, largest spread between runs {(g['max'] - g['min']).max():.2f}")
    rot = d.groupby(["s", "regime"]).rot_err_ralign_median.agg(["median", "min", "max"]).round(1)
    print("per-frame median rotation error after rotation-only alignment (deg): median, min and max over runs")
    print(rot.to_string())


def splat():
    fs = numbered("3dgs_gt_metrics_rep*.csv")
    if fs:
        g = pd.concat([pd.read_csv(f).assign(rep=i) for i, f in enumerate(fs)])
        g["s"] = g["scene"].map(short)
        m = g.groupby(["s", "regime"]).psnr.agg(["mean", "min", "max"])
        print(f"3DGS from ground-truth poses, PSNR (dB) on held-out chaser frames, mean (range) over {len(fs)} runs")
        for s in sorted(g["s"].unique()):
            p, h = (m.loc[(s, r)] for r in REGIMES)
            print(f"{s:16s} physical {p['mean']:.1f} ({p['max'] - p['min']:.1f})  heuristic {h['mean']:.1f} ({h['max'] - h['min']:.1f})"
                  f"  diff {p['mean'] - h['mean']:+.1f}")
    f = RESULTS / "3dgs_metrics.csv"
    if f.exists():
        h = pd.read_csv(f)
        h = h[h["status"] == "ok"]
        print("3DGS from HLoc poses (HLoc run 1)")
        for _, x in h.sort_values(["scene", "regime"]).iterrows():
            print(f"{short(x['scene']):16s} {x['regime']:9s} {x['psnr']:.1f} dB  {int(x['n_test_views'])} test views")


def retention():
    r = pd.read_csv(RESULTS / "retention_seed_table.csv")
    r = r[r["viewpoint"] == "chaser"]
    print("Retention, chaser camera, physics-grounded-trained models, mean +- std over seeds")
    for ax, pert in (("distance", "dist1.5x"), ("distance", "dist2x"), ("solar_phase", "t+3mo"), ("solar_phase", "t+6mo"),
                     ("attitude", "tumble6dpm"), ("attitude", "tumble30dpm"), ("orbit", "VBAR")):
        c = []
        for t in ("det:grouped", "seg:grouped"):
            x = r[(r["task"] == t) & (r["axis"] == ax) & (r["perturbation"] == pert)].iloc[0]
            c.append(pm(x["retention_mean"], x["retention_std"], 2))
        print(f"{ax:12s} {pert:12s} det {c[0]}  seg {c[1]}")


def peek():
    d = pd.read_csv(RESULTS / "peek_stability.csv")
    d = d[d["viewpoint"] == "all"].copy()
    d[["regime_tr", "task", "seed"]] = d["model"].str.split("_", n=2, expand=True)
    print("Explanation stability, S_map mean +- std over seeds; distance rows S_rvc; seed reference S_map")
    print(f"{'pair set':20s} " + " ".join(f"{t + ' ' + r:>20s}" for t in ("det", "seg") for r in REGIMES))
    for (ax, lv), g in d.groupby(["axis", "level"], sort=False):
        col = "S_rvc" if ax == "distance" else "S_map"
        row = []
        for t in ("det", "seg"):
            for r in REGIMES:
                x = g[(g["task"] == t) & (g["regime_tr"] == r)][col]
                row.append(f"{x.mean():.3f}" if len(x) == 1 else pm(x.mean(), x.std()))
        print(f"{ax + ' ' + lv:20s} " + " ".join(f"{c:>20s}" for c in row))
    print(f"S_rvc over all pair sets {d['S_rvc'].min():.3f}-{d['S_rvc'].max():.3f}")


TABLES = {"yolo": yolo, "hloc": hloc, "3dgs": splat, "retention": retention, "peek": peek}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tables", nargs="*", help=" ".join(TABLES))
    names = ap.parse_args().tables or list(TABLES)
    unknown = [n for n in names if n not in TABLES]
    if unknown:
        ap.error(f"unknown table {unknown}; choose from {' '.join(TABLES)}")
    for name in names:
        TABLES[name]()
        print()


if __name__ == "__main__":
    main()
