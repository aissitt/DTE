#!/usr/bin/env python3
"""PEEK explanation statistics and their stability under appearance-only changes.

For a trained YOLO model and a paired image set (A, B) whose members share the chaser-to-RSO
geometry exactly (same frame of the same scenario, camera-to-body poses checked), the PEEK map
P_l(x) of every hooked layer l is computed from the layer's output for both images
(peek.core.PEEK, the original channel pseudo-entropy). Per pair and layer:

    r_l       Pearson correlation of P_l(x_A) and P_l(x_B) over spatial positions
    var_l     variance of each PEEK map; RVC_l = var_l / sum_l' var_l' (peek.core)

Per pair: JSD between the two RVC profiles (base 2). The summary script reduces these to

    S_map = mean over pairs of the mean over layers of r_l
    S_rvc = 1 - mean over pairs of JSD(RVC(x_A), RVC(x_B))

Pair sets:
    regime     physical vs heuristic render of each Sentinel-6 test frame (all five cameras)
    phase      Sentinel-6 NMC LVLH physical vs the same frames rendered at t+3mo and t+6mo
    distance   Sentinel-6 NMC LVLH physical vs 1.5x and 2x standoff (same direction, different
               range, so only the RVC profile is comparable; r_l is still written)
    seed       the same physical test image through two models that differ only in training seed
               (--weights-b), the reference for how much explanations vary with training alone
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO

PEEK_ROOT = Path(os.environ.get("PEEK_REPO") or Path(__file__).resolve().parents[1] / "external" / "PEEK")
sys.path.insert(0, str(PEEK_ROOT))
from peek.core import PEEK, relative_variance_contribution  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import _data_root  # noqa: E402

DATA = _data_root()
CAMS = ["chaser", "hilmi_vbar_fwd", "hilmi_vbar_aft", "hilmi_hbar_pos", "hilmi_hbar_neg"]
BASE = "Sentinel-6_LEO_NMC_dx46.80_lvlh_ecl_brdf"


def poses(scene, cam):
    f = scene / ("transforms_body.json" if cam == "chaser" else f"{cam}_transforms/transforms_body.json")
    if not f.exists():
        return {}
    d = json.loads(f.read_text())
    return {Path(fr["file_path"]).name: np.array(fr["transform_matrix"]) for fr in d["frames"]}


def pairs(mode):
    out = []
    if mode in ("regime", "seed"):
        for a in sorted((DATA / "physical/test").iterdir()):
            b = DATA / "heuristic/test" / a.name.replace("_brdf", "")
            out += [(a, a if mode == "seed" else b, cam, f"{mode}:{a.name}") for cam in CAMS]
    else:
        tags = ("t+3mo", "t+6mo") if mode == "phase" else ("dist1.5x", "dist2x")
        a = DATA / "physical/test" / BASE
        for tag in tags:
            b = next((DATA / "robustness" / tag).iterdir())
            out += [(a, b, cam, f"{mode}:{tag}") for cam in CAMS]
    rows = []
    for a, b, cam, tag in out:
        fa = {p.name for p in (a / f"{cam}_images").glob("frame_*.png")}
        fb = {p.name for p in (b / f"{cam}_images").glob("frame_*.png")}
        pa, pb = poses(a, cam), poses(b, cam)
        for name in sorted(fa & fb):
            dpose = float(np.abs(pa[name] - pb[name]).max()) if name in pa and name in pb else float("nan")
            rows.append((tag, cam, name, a / f"{cam}_images" / name, b / f"{cam}_images" / name, dpose))
    return rows


class Hooks:
    def __init__(self, seq):
        self.out = {}
        self.handles = [m.register_forward_hook(self._make(i)) for i, m in enumerate(seq)]

    def _make(self, i):
        def hook(_m, _inp, o):
            if isinstance(o, torch.Tensor) and o.ndim == 4 and o.shape[2] >= 2 and o.shape[3] >= 2:
                self.out[i] = o.detach().float().cpu()
        return hook


def jsd(p, q):
    p, q = np.asarray(p, float), np.asarray(q, float)
    m = 0.5 * (p + q)

    def kl(x, y):
        k = x > 0
        return float(np.sum(x[k] * np.log2(x[k] / y[k])))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--model-tag", required=True)
    ap.add_argument("--mode", choices=["regime", "phase", "distance", "seed"], required=True)
    ap.add_argument("--weights-b", default=None)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = pairs(args.mode)[::args.stride]
    print(f"[peek] {args.model_tag} {args.mode}: {len(rows)} pairs, max pose difference "
          f"{np.nanmax([r[5] for r in rows]):.2e}", flush=True)
    if (args.mode == "seed") != (args.weights_b is not None):
        raise SystemExit("--weights-b is required for, and only for, --mode seed")
    model = YOLO(args.weights)
    hooks = Hooks(model.model.model)
    model_b = YOLO(args.weights_b) if args.weights_b else model
    hooks_b = Hooks(model_b.model.model) if args.weights_b else hooks
    peek = PEEK()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out + ".part"
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "pair_set", "camera", "frame", "pose_diff", "layer", "r", "var_a", "var_b",
                    "rvc_a", "rvc_b", "jsd_rvc"])
        for k, (tag, cam, name, pa, pb, dpose) in enumerate(rows):
            maps = []
            for p, m, h in ((pa, model, hooks), (pb, model_b, hooks_b)):
                h.out = {}
                m.predict(source=str(p), imgsz=640, verbose=False, save=False)
                maps.append({i: peek(t[0].permute(1, 2, 0).numpy()) for i, t in h.out.items()})
            layers = sorted(set(maps[0]) & set(maps[1]))
            va = {i: float(np.var(maps[0][i], dtype=np.float64)) for i in layers}
            vb = {i: float(np.var(maps[1][i], dtype=np.float64)) for i in layers}
            ra, rb = relative_variance_contribution(va), relative_variance_contribution(vb)
            d = jsd([ra[i] for i in layers], [rb[i] for i in layers])
            for i in layers:
                x, y = maps[0][i].ravel().astype(np.float64), maps[1][i].ravel().astype(np.float64)
                r = float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else float("nan")
                w.writerow([args.model_tag, tag, cam, name, f"{dpose:.3e}", i, f"{r:.6f}", f"{va[i]:.6e}",
                            f"{vb[i]:.6e}", f"{ra[i]:.6e}", f"{rb[i]:.6e}", f"{d:.6e}"])
            if k % 500 == 0:
                print(f"  {k}/{len(rows)}", flush=True)
    os.replace(tmp, args.out)
    print(f"[peek] wrote {args.out}")


if __name__ == "__main__":
    main()
