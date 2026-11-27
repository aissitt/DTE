#!/usr/bin/env python3
"""Mean and spread over training seeds of the YOLO results and of retention.

Reads results/yolo/<regime>_<task>_s<seed>.csv for every seed present and writes, per
(regime, task, gt, set): n_seeds, mean, sample std, min and max of mAP@0.5 and mAP@0.5:0.95 over
the whole test subset; and per (task, axis, perturbation, viewpoint) the same statistics of
retention, from results/retention_s<seed>.csv.
"""

import argparse
import glob
import re

import pandas as pd

from common import RESULTS


def stats(g, col):
    v = g[col].astype(float)
    return pd.Series({"n_seeds": len(v), f"{col}_mean": v.mean(), f"{col}_std": v.std(ddof=1) if len(v) > 1 else float("nan"),
                      f"{col}_min": v.min(), f"{col}_max": v.max()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yolo", default=str(RESULTS / "yolo"))
    ap.add_argument("--retention-glob", default=str(RESULTS / "retention_s*.csv"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--out-retention", required=True)
    args = ap.parse_args()
    rows = []
    for f in sorted(glob.glob(f"{args.yolo}/*_s[0-9]*.csv")):
        m = re.search(r"/(physical|heuristic)_(det|seg|seg_component)_s(\d+)\.csv$", f)
        if not m:
            continue
        d = pd.read_csv(f)
        d = d[d.group_by == "all"].assign(regime=m.group(1), task=m.group(2), seed=int(m.group(3)))
        rows.append(d)
    d = pd.concat(rows, ignore_index=True)
    keys = ["regime", "task", "gt", "set"]
    t = d.groupby(keys).apply(lambda g: pd.concat([stats(g, "map50"), stats(g, "map50_95").drop("n_seeds")])).reset_index()
    t["seeds"] = d.groupby(keys).seed.apply(lambda s: ",".join(map(str, sorted(s)))).values
    t.to_csv(args.out, index=False, float_format="%.4f")
    print(t.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    rr = []
    for f in sorted(glob.glob(args.retention_glob)):
        seed = int(re.search(r"retention_s(\d+)\.csv$", f).group(1))
        rr.append(pd.read_csv(f).assign(seed=seed))
    if rr:
        r = pd.concat(rr, ignore_index=True)
        rk = ["task", "axis", "perturbation", "viewpoint"]
        rt = r.groupby(rk).apply(lambda g: stats(g, "retention")).reset_index()
        rt.to_csv(args.out_retention, index=False, float_format="%.4f")
        print(rt.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
