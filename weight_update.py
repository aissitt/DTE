#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Fit viewpoint-scoring weights from 3DGS results and saved viewpoint summaries.

- Loads results_root and scoring.weights from config.json
- Scans results_root recursively for scene folders containing both
  viewpoint_summary.json and results.json
- Features: [visibility_mean, parallax_raw_mean, shadow_mean, sun_term_mean]
- Target: z(SSIM) + z(PSNR) − z(LPIPS) from results.json (flat or one-level nested)
- Model: Standardize -> RidgeCV(alphas 1e-3..1e3), then project to
  nonnegative simplex (clamp negatives to 0, renormalize to sum=1)
- Requires at least 3 scenes; else exits with code 2
- Writes audit to results_root/_weight_fits/learned_weights_report.json
- Unless --dry-run, updates config.json scoring.weights
- Optional --online-cache JSONL for per-sample appends and refits
- Prints compact JSON summary to stdout

Why Ridge (not OLS): visibility and parallax are often correlated; OLS is high-variance
under multicollinearity. RidgeCV shrinks coefficients for stability, with CV selecting α.
Projecting to the nonnegative simplex makes the vector usable as interpretable weights
and avoids sign flips.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent / "Scene"))
from config_loader import load_json, load_run_config, resolve_path  # noqa: E402
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline

FEATURE_KEYS = ["visibility_mean", "parallax_raw_mean", "shadow_mean", "sun_term_mean"]
WEIGHT_KEYS = ["visibility", "parallax", "shadow", "sun"]


def _read_json(p: Path):
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_with_subconfigs(cfg_path: Path) -> Dict:
    """The merged run config for cfg_path, through the pipeline's own loader."""
    return dict(load_run_config(config_path=cfg_path, project_root=cfg_path.parent))


def _scoring_config_path(cfg_path: Path) -> Path:
    """The file that holds scoring.weights: the scoring sub-config named in cfg_path,
    or cfg_path itself when it names none."""
    base = load_json(cfg_path)
    rel = (base.get("configs") or {}).get("scoring") if isinstance(base, dict) else None
    return resolve_path(rel, cfg_path.parent) if rel else cfg_path


def _write_json(p: Path, obj: Dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    tmp.replace(p)


def _z(a: np.ndarray) -> np.ndarray:
    # Safe mean: avoid warnings when array is empty
    def _mean_or_zero(arr):
        arr = np.asarray(arr, float)
        return float(np.nanmean(arr)) if arr.size else 0.0

    mu = float(_mean_or_zero(a))
    sd = float(np.nanstd(a))
    if sd == 0.0 or np.isnan(sd):
        sd = 1.0
    return (a - mu) / sd


def _first_metrics(d: Dict) -> Dict:
    """Accept flat or nested shape; return dict with SSIM/PSNR/LPIPS or {}"""
    if isinstance(d, dict) and {"SSIM", "PSNR", "LPIPS"} <= set(d.keys()):
        return {"SSIM": float(d["SSIM"]), "PSNR": float(d["PSNR"]), "LPIPS": float(d["LPIPS"]) }
    for v in d.values():
        if isinstance(v, dict) and {"SSIM", "PSNR", "LPIPS"} <= set(v.keys()):
            return {"SSIM": float(v["SSIM"]), "PSNR": float(v["PSNR"]), "LPIPS": float(v["LPIPS"]) }
    return {}


def _collect_scenes(root: Path) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    rows: List[List[float]] = []
    qual: List[float] = []
    names: List[str] = []
    tmp: List[Tuple[str, List[float], Tuple[float, float, float]]] = []

    # Walk all subdirectories and find pairs of files
    for d in sorted(root.rglob("*")):
        if not d.is_dir():
            continue
        vp = d / "viewpoint_summary.json"
        rs = d / "results.json"
        if not (vp.exists() and rs.exists()):
            continue
        try:
            vpd = _read_json(vp)
        except Exception:
            continue
        if not all(k in vpd for k in FEATURE_KEYS):
            continue
        try:
            rj = _read_json(rs)
        except Exception:
            continue
        m = _first_metrics(rj)
        if not m:
            continue
        tmp.append((d.name, [float(vpd[k]) for k in FEATURE_KEYS], (float(m["SSIM"]), float(m["PSNR"]), float(m["LPIPS"])) ))

    if len(tmp) < 3:
        print(f"[weight_update] Need ≥3 scenes with viewpoint_summary.json + results.json under {root}", file=sys.stderr)
        sys.exit(2)

    # z-score metrics across collected scenes, then composite
    ssim = np.asarray([t[2][0] for t in tmp], float)
    psnr = np.asarray([t[2][1] for t in tmp], float)
    lpip = np.asarray([t[2][2] for t in tmp], float)
    z_ssim, z_psnr, z_lpip = _z(ssim), _z(psnr), _z(lpip)
    comp = z_ssim + z_psnr - z_lpip

    for i, (name, feats, _) in enumerate(tmp):
        rows.append(feats)
        qual.append(float(comp[i]))
        names.append(name)

    X = np.asarray(rows, float)
    y = np.asarray(qual, float)
    return X, y, names


essential_alphas = np.logspace(-3, 3, 13)


def _fit_ridge_simplex(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, Dict]:
    pipe = Pipeline([
        ("scaler", StandardScaler(with_mean=True, with_std=True)),
        ("ridge", RidgeCV(alphas=essential_alphas, fit_intercept=True)),
    ])
    pipe.fit(X, y)
    coef_raw = pipe.named_steps["ridge"].coef_.astype(float)
    # project to nonnegative simplex
    coef = np.clip(coef_raw, 0.0, None)
    s = float(coef.sum())
    if s == 0.0:
        coef[:] = 1.0 / coef.size
    else:
        coef /= s
    info = {
        "alpha_selected": float(pipe.named_steps["ridge"].alpha_),
        "r2": float(pipe.score(X, y)),
        "coef_preclip": coef_raw.tolist(),
        "coef_simplex": coef.tolist(),
    }
    return coef, info


def _update_config(cfg_path: Path, learned: Dict[str, float]) -> Dict:
    """Write the learned weights into the scoring config file, leaving the driver
    config.json and the other sub-configs untouched."""
    target = _scoring_config_path(cfg_path)
    cfg = load_json(target)
    sc = cfg.setdefault("scoring", {})
    w = sc.setdefault("weights", {})
    for k in WEIGHT_KEYS:
        w[k] = float(learned[k])
    _write_json(target, cfg)
    return cfg


def _save_report(out_dir: Path, names: List[str], X: np.ndarray, y: np.ndarray, learned: Dict[str, float], info: Dict) -> None:
    rep = {
        "scenes": names,
        "X_columns": FEATURE_KEYS,
        "X_preview": [list(map(float, r)) for r in X[: min(10, len(X))]],
        "y_preview": [float(v) for v in y[: min(10, len(y))]],
        "learned_weights": learned,
        "fit_info": info,
    }
    _write_json(out_dir / "learned_weights_report.json", rep)


def append_sample_and_refit(
    cache_path: Path,
    feature_row: Dict[str, float],
    metrics_row: Dict[str, float],
    cfg_path: Path,
    dry_run: bool = False,
) -> Dict[str, float]:
    """Append a single sample to an online JSONL cache and re-fit weights.

    Returns the learned weights (and updates config unless dry_run).
    """
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"features": feature_row, "metrics": metrics_row}) + "\n")

    feats: List[List[float]] = []
    m_ssim: List[float] = []
    m_psnr: List[float] = []
    m_lpips: List[float] = []
    with cache_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            fs = obj.get("features", {})
            ms = obj.get("metrics", {})
            if all(k in fs for k in FEATURE_KEYS) and all(k in ms for k in ["SSIM", "PSNR", "LPIPS"]):
                feats.append([float(fs[k]) for k in FEATURE_KEYS])
                m_ssim.append(float(ms["SSIM"]))
                m_psnr.append(float(ms["PSNR"]))
                m_lpips.append(float(ms["LPIPS"]))

    if len(feats) < 3:
        # not enough data yet; return uniform without touching config
        return {k: float(1.0 / len(WEIGHT_KEYS)) for k in WEIGHT_KEYS}

    X = np.asarray(feats, float)
    y = _z(np.asarray(m_ssim, float)) + _z(np.asarray(m_psnr, float)) - _z(np.asarray(m_lpips, float))

    coef, info = _fit_ridge_simplex(X, y)
    learned = {k: float(v) for k, v in zip(WEIGHT_KEYS, coef)}

    _write_json(cache_path.with_suffix(".fitinfo.json"), {"learned_weights": learned, "fit_info": info})
    if not dry_run:
        _update_config(cfg_path, learned)
    return learned


def main():
    ap = argparse.ArgumentParser(description="Fit viewpoint-score weights from 3DGS results + saved viewpoint summaries.")
    ap.add_argument("--config", type=str, default="config.json")
    ap.add_argument("--results-root", type=str, default=None, help="Override results root (else read from config)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--online-cache", type=str, default=None, help="Optional JSONL cache for per-frame updates")
    args = ap.parse_args()

    cfg_path = Path(args.config)
    cfg = _load_with_subconfigs(cfg_path)

    # Prefer explicit arg, else config, else default
    rr_default = "DTE/3dgs_results"
    results_root = Path(args.results_root) if args.results_root else Path(cfg.get("results_root", rr_default))
    X, y, names = _collect_scenes(results_root)
    coef, info = _fit_ridge_simplex(X, y)
    learned = {k: float(v) for k, v in zip(WEIGHT_KEYS, coef)}

    out_dir = results_root / "_weight_fits"
    out_dir.mkdir(parents=True, exist_ok=True)
    _save_report(out_dir, names, X, y, learned, info)

    out_obj = {"learned_weights": learned, "fit_info": info, "config": str(cfg_path)}
    if args.dry_run:
        print(json.dumps(out_obj, indent=2))
    else:
        _update_config(cfg_path, learned)
        out_obj["config_updated"] = True
        print(json.dumps(out_obj, indent=2))

    if args.online_cache:
        # Ensure file exists; actual online updates are via append_sample_and_refit()
        Path(args.online_cache).touch()


if __name__ == "__main__":
    main()
