#!/usr/bin/env python3
"""Reduce peek_stability.py outputs to the explanation-stability table and RVC profiles.

    S_map  mean over pairs of the layer-mean Pearson r between paired PEEK maps
    S_rvc  1 - mean over pairs of the JSD between paired RVC profiles

95% intervals: block bootstrap over runs of BLOCK consecutive frames of one camera.
RVC profiles: mean RVC per layer for each model on each side of each pair set.
"""

import argparse
import glob

import numpy as np
import pandas as pd

from common import RESULTS


BLOCK = 30


def boot(values, blocks, n=2000, seed=0):
    """Mean and 95% interval from a block bootstrap: consecutive frames are correlated, so whole
    blocks (BLOCK frames of one camera in one pair set) are resampled."""
    rng = np.random.default_rng(seed)
    v = np.asarray(values, float)
    b = np.asarray(blocks)
    k = np.isfinite(v)
    v, b = v[k], b[k]
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    ids, inv = np.unique(b, return_inverse=True)
    sums = np.bincount(inv, weights=v)
    cnts = np.bincount(inv).astype(float)
    pick = rng.integers(0, len(ids), size=(n, len(ids)))
    m = sums[pick].sum(1) / cnts[pick].sum(1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", default=str(RESULTS / "peek" / "*.csv"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--profiles", required=True)
    args = ap.parse_args()
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(args.inputs))], ignore_index=True)
    d["axis"] = d.pair_set.str.split(":").str[0]
    d["level"] = np.where(d.axis.isin(["regime", "seed"]), "all", d.pair_set.str.split(":").str[1])
    rows = []
    for (model, axis, level), g in d.groupby(["model", "axis", "level"]):
        per_pair = g.groupby(["pair_set", "camera", "frame"]).agg(r=("r", "mean"), jsd=("jsd_rvc", "first"),
                                                                  pose=("pose_diff", "first"))
        idx = per_pair.index.to_frame(index=False)
        per_pair["block"] = (idx.pair_set + "|" + idx.camera + "|" +
                             (idx.frame.str.extract(r"(\d+)")[0].astype(int) // BLOCK).astype(str)).values
        for view, sel in (("all", slice(None)),):
            s_map = boot(per_pair.r.values, per_pair.block.values)
            s_rvc = boot(1.0 - per_pair.jsd.values, per_pair.block.values)
            rows.append({"model": model, "axis": axis, "level": level, "viewpoint": view, "n_pairs": len(per_pair),
                         "max_pose_diff": per_pair.pose.max(), "S_map": s_map[0], "S_map_lo": s_map[1],
                         "S_map_hi": s_map[2], "S_rvc": s_rvc[0], "S_rvc_lo": s_rvc[1], "S_rvc_hi": s_rvc[2]})
        for view, cams in (("chaser", ["chaser"]), ("hilmi", None)):
            pp = per_pair.reset_index()
            pp = pp[pp.camera.isin(cams)] if cams else pp[pp.camera != "chaser"]
            s_map, s_rvc = boot(pp.r.values, pp.block.values), boot(1.0 - pp.jsd.values, pp.block.values)
            rows.append({"model": model, "axis": axis, "level": level, "viewpoint": view, "n_pairs": len(pp),
                         "max_pose_diff": pp.pose.max(), "S_map": s_map[0], "S_map_lo": s_map[1],
                         "S_map_hi": s_map[2], "S_rvc": s_rvc[0], "S_rvc_lo": s_rvc[1], "S_rvc_hi": s_rvc[2]})
    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False, float_format="%.4f")
    print(out.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    prof = d.groupby(["model", "pair_set", "layer"]).agg(rvc_a=("rvc_a", "mean"), rvc_b=("rvc_b", "mean"),
                                                         r=("r", "mean")).reset_index()
    prof.to_csv(args.profiles, index=False, float_format="%.5f")
    reg = prof[prof.pair_set.str.startswith("regime")].groupby(["model", "layer"])[["rvc_a", "rvc_b", "r"]].mean()
    print("\nRVC profile on the regime pairs (a = physical render, b = heuristic render):")
    print(reg.round(3).to_string())


if __name__ == "__main__":
    main()
