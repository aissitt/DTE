r"""Star-based attitude validator.

Recovers camera attitude from a rendered star field and compares to ground truth:

    rendered frame -> centroid detection -> pixel->camera unit vectors
                   -> star identification -> Wahba's problem (SVD + TRIAD)
                   -> recovered attitude  -> compare to GT (gt_poses.json)

Two identification layers:
  * known-correspondence: project the truth catalog through the GT pose, match
    detections by nearest pixel. Uses GT to associate, so a clean closure here means
    the catalog -> world -> camera -> pixel chain is right.
  * lost-in-space (voting): identify from the image alone via inter-star angular
    distances voted against a catalog pair DB (no GT in ID). The realistic
    star-tracker scenario; confirms the field is genuinely identifiable.

Solvers: SVD/Markley (default, N>=2) and TRIAD (2-star sanity baseline). Error is the
rotation angle of R_est @ R_gt^T in arcsec, plus per-star residuals and match count.

Run with Blender's bundled python (numpy/scipy/imageio):
  <blender>/4.3/python/bin/python3.11 \
      Validation/validate_star_attitude.py --indir Validation/results/star_field --overlay
"""
import os
import json
import argparse

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

ARCSEC = 180.0 / np.pi * 3600.0  # radians -> arcseconds


# ----------------------------------------------------------------------------- IO
def _load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_gray(path):
    """Read an image as a float grayscale array (sum of RGB channels)."""
    import imageio.v2 as imageio
    arr = np.asarray(imageio.imread(path)).astype(np.float64)
    if arr.ndim == 3:
        arr = arr[..., :3].sum(axis=2)
    return arr


# ------------------------------------------------------------------- centroiding
def detect_centroids(gray, thr_abs=25.0, peak_sep=3, win=4, max_stars=200, method="cog"):
    """Local-maxima star detection with background-subtracted windowed centroids.

    Handles faint stars (absolute floor, not a fraction of the max), saturated flat
    tops (plateau peaks deduped by min distance), and blended neighbors (each maximum
    centroided in its own window). Returns dicts with x, y (sub-pixel), flux, area,
    brightest first.

    method="cog": flat intensity-weighted center of gravity.
    method="gauss": iterative Gaussian-weighted centroid; down-weights wings and
      neighbor flux, suppressing the CoG S-curve bias for a tighter centroid.
    """
    H, W = gray.shape
    mx = ndimage.maximum_filter(gray, size=2 * peak_sep + 1, mode="constant")
    ys, xs = np.where((gray == mx) & (gray > thr_abs))
    cand = []
    for yc, xc in zip(ys, xs):
        y0, y1 = max(0, yc - win), min(H, yc + win + 1)
        x0, x1 = max(0, xc - win), min(W, xc + win + 1)
        patch = gray[y0:y1, x0:x1]
        bg = float(patch.min())
        wts = np.clip(patch - bg, 0.0, None)
        s = float(wts.sum())
        if s <= 0:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        cxr = float((wts * xx).sum() / s)
        cyr = float((wts * yy).sum() / s)
        if method == "gauss":
            sigma = max(1.0, win / 2.0)
            for _ in range(4):
                g = wts * np.exp(-((xx - cxr) ** 2 + (yy - cyr) ** 2) / (2.0 * sigma ** 2))
                gs = g.sum()
                if gs <= 0:
                    break
                cxr = float((g * xx).sum() / gs)
                cyr = float((g * yy).sum() / gs)
        elif method == "fit":
            # full 2D Gaussian least-squares fit (matched model for the PSF render);
            # removes the residual S-curve bias of weighted centroiding
            from scipy.optimize import least_squares
            Xf = xx.ravel().astype(float)
            Yf = yy.ravel().astype(float)
            Vf = patch.ravel().astype(float)
            A0 = max(float(patch.max()) - bg, 1.0)
            p0 = [A0, cxr, cyr, 1.2, bg]

            def _resid(p):
                A, x0, y0, sg, B = p
                sg = max(sg, 0.3)
                model = B + A * np.exp(-((Xf - x0) ** 2 + (Yf - y0) ** 2) / (2.0 * sg * sg))
                return model - Vf
            try:
                sol = least_squares(_resid, p0, method="lm", max_nfev=60)
                _, x0, y0, sg, _ = sol.x
                # accept only a sane fit: reasonable width and center near the seed
                if 0.3 < abs(sg) < 6.0 and (x0 - cxr) ** 2 + (y0 - cyr) ** 2 < (2 * win) ** 2:
                    cxr, cyr = float(x0), float(y0)
            except Exception:
                pass
        cand.append({
            "x": cxr,
            "y": cyr,
            "flux": s,
            "peak": float(gray[yc, xc]),
            "area": int((wts > 0).sum()),
        })
    cand.sort(key=lambda d: d["flux"], reverse=True)
    # greedy dedup: drop peaks whose centroid is within peak_sep of a brighter one
    out = []
    if cand:
        from scipy.spatial import cKDTree as _KD
        for d in cand:
            if out:
                pts = np.array([[o["x"], o["y"]] for o in out])
                if _KD(pts).query([d["x"], d["y"]], k=1)[0] < peak_sep:
                    continue
            out.append(d)
            if len(out) >= max_stars:
                break
    return out


# --------------------------------------------------------------- camera geometry
def pix_to_cam(xy, fx, fy, cx, cy):
    """Pixel(s) -> unit vectors in the OpenCV camera frame (+X right,+Y down,+Z fwd)."""
    xy = np.atleast_2d(xy)
    x = (xy[:, 0] - cx) / fx
    y = (xy[:, 1] - cy) / fy
    v = np.stack([x, y, np.ones_like(x)], axis=1)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def cam_to_pix(vecs, fx, fy, cx, cy, W, H, margin=0.0):
    """Camera-frame unit vectors -> pixel coords (only those in front and in-frame)."""
    vecs = np.atleast_2d(vecs)
    front = vecs[:, 2] > 1e-9
    x = fx * vecs[:, 0] / vecs[:, 2] + cx
    y = fy * vecs[:, 1] / vecs[:, 2] + cy
    inframe = front & (x >= -margin) & (x < W + margin) & (y >= -margin) & (y < H + margin)
    return x, y, inframe


# -------------------------------------------------------------------------- Wahba
def wahba_svd(b_vecs, r_vecs, weights=None):
    """Markley SVD solution. Returns R (world->camera) with b_i ~= R @ r_i."""
    b = np.asarray(b_vecs, float)
    r = np.asarray(r_vecs, float)
    w = np.ones(len(b)) if weights is None else np.asarray(weights, float)
    B = (w[:, None, None] * b[:, :, None] * r[:, None, :]).sum(axis=0)  # sum w_i b_i r_i^T
    U, _, Vt = np.linalg.svd(B)
    d = np.linalg.det(U) * np.linalg.det(Vt)
    R = U @ np.diag([1.0, 1.0, d]) @ Vt
    return R


def triad(b1, b2, r1, r2):
    """TRIAD: attitude (world->camera) from two vector observations. Sanity baseline."""
    def frame(a1, a2):
        t1 = a1 / np.linalg.norm(a1)
        c = np.cross(a1, a2)
        t2 = c / np.linalg.norm(c)
        t3 = np.cross(t1, t2)
        return np.stack([t1, t2, t3], axis=1)  # columns
    Mb = frame(np.asarray(b1, float), np.asarray(b2, float))
    Mr = frame(np.asarray(r1, float), np.asarray(r2, float))
    return Mb @ Mr.T


def rot_angle(R):
    """Rotation angle (radians), robust for small angles.

    arccos((tr-1)/2) loses precision near 0; atan2(||antisym part||, tr-1) =
    atan2(2 sin, 2 cos) is well-conditioned across the full range.
    """
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return float(np.arctan2(np.linalg.norm(w), np.trace(R) - 1.0))


def attitude_error_arcsec(R_est, R_gt):
    return rot_angle(R_est @ R_gt.T) * ARCSEC


def error_components_arcsec(R_est, R_gt):
    """Split attitude error into pointing (cross-boresight) and roll (about-boresight).

    R_err = R_est R_gtᵀ acts in the camera frame; boresight is +Z (OpenCV). The error
    rotation vector's Z component is roll, the perpendicular part is pointing. Roll is
    a star tracker's weak axis (small lever arm), so reporting them separately beats the
    lumped angle. Returns (pointing_arcsec, roll_arcsec).
    """
    R_err = R_est @ R_gt.T
    w = np.array([R_err[2, 1] - R_err[1, 2],
                  R_err[0, 2] - R_err[2, 0],
                  R_err[1, 0] - R_err[0, 1]])
    s = float(np.linalg.norm(w))
    if s < 1e-15:
        return 0.0, 0.0
    ang = np.arctan2(s, np.trace(R_err) - 1.0)  # robust near 0
    e = (w / s) * ang  # rotation vector (rad)
    roll = abs(e[2])               # about boresight (+Z)
    point = float(np.hypot(e[0], e[1]))  # cross-boresight
    return point * ARCSEC, roll * ARCSEC


def ransac_attitude(b_vecs, r_vecs, tol_arcsec=60.0, max_seed=30):
    """Robust attitude from noisy/partly-wrong correspondences.

    Voting in a dense field mis-assigns some stars, so a single SVD over all
    assignments is corrupted. Instead: TRIAD on seed pairs, keep the rotation with the
    largest consensus (R r_i matches b_i within tol), refine with SVD on the inliers.
    Returns (R, inlier_mask) or (None, None).
    """
    b = np.asarray(b_vecs, float)
    r = np.asarray(r_vecs, float)
    n = len(b)
    if n < 3:
        return None, None
    tol = np.radians(tol_arcsec / 3600.0)
    m = min(n, max_seed)
    best_inl, best_cnt = None, 2
    for i in range(m):
        for j in range(i + 1, m):
            try:
                R = triad(b[i], b[j], r[i], r[j])
            except Exception:
                continue
            if not np.all(np.isfinite(R)):
                continue
            ang = np.arccos(np.clip(((R @ r.T).T * b).sum(axis=1), -1.0, 1.0))
            inl = ang < tol
            c = int(inl.sum())
            if c > best_cnt:
                best_cnt, best_inl = c, inl
    if best_inl is None:
        return None, None
    R = wahba_svd(b[best_inl], r[best_inl])
    ang = np.arccos(np.clip(((R @ r.T).T * b).sum(axis=1), -1.0, 1.0))
    inl = ang < tol
    if inl.sum() >= 3:
        R = wahba_svd(b[inl], r[inl])
    return R, inl


def residuals_arcsec(R_est, b_vecs, r_vecs):
    """Per-star angle between predicted (R r_i) and observed b_i, in arcsec."""
    pred = (R_est @ np.asarray(r_vecs, float).T).T
    b = np.asarray(b_vecs, float)
    dots = np.clip((pred * b).sum(axis=1), -1.0, 1.0)
    return np.arccos(dots) * ARCSEC


# ------------------------------------------------------------- lost-in-space DB
def build_pair_db(cat_vecs, cat_mag, bright_mag, max_sep_deg):
    """Catalog angular-distance database over a bright subset (for voting)."""
    sel = np.where(cat_mag <= bright_mag)[0]
    V = cat_vecs[sel]
    cos_min = np.cos(np.radians(max_sep_deg))
    G = V @ V.T
    iu, ju = np.triu_indices(len(sel), k=1)
    cosv = G[iu, ju]
    keep = cosv >= cos_min
    iu, ju, cosv = iu[keep], ju[keep], cosv[keep]
    ang = np.arccos(np.clip(cosv, -1.0, 1.0))
    order = np.argsort(ang)
    return {
        "global_idx": sel,          # map subset idx -> catalog idx
        "a": iu[order], "b": ju[order],
        "ang": ang[order],
    }


def identify_lost_in_space(det_vecs, db, angle_tol_arcsec, min_votes=2):
    """Geometric voting: assign each detected star a catalog (subset) index, no GT.

    Returns dict det_index -> subset catalog index (only confident assignments).
    """
    nd = len(det_vecs)
    if nd < 3:
        return {}
    D = np.asarray(det_vecs, float)
    Gd = np.clip(D @ D.T, -1.0, 1.0)
    tol = np.radians(angle_tol_arcsec / 3600.0)
    ang_db = db["ang"]
    votes = {}  # det_idx -> {subset_idx: count}
    for p in range(nd):
        for q in range(p + 1, nd):
            theta = np.arccos(Gd[p, q])
            lo = np.searchsorted(ang_db, theta - tol, side="left")
            hi = np.searchsorted(ang_db, theta + tol, side="right")
            if hi <= lo:
                continue
            for k in range(lo, hi):
                a = int(db["a"][k]); b = int(db["b"][k])
                for di, ci in ((p, a), (p, b), (q, a), (q, b)):
                    votes.setdefault(di, {})
                    votes[di][ci] = votes[di].get(ci, 0) + 1
    assign = {}
    for di, vd in votes.items():
        ci, cnt = max(vd.items(), key=lambda kv: kv[1])
        runner = sorted(vd.values(), reverse=True)
        second = runner[1] if len(runner) > 1 else 0
        if cnt >= min_votes and cnt > second:  # clear winner
            assign[di] = ci
    return assign


# --------------------------------------------------------------------- per frame
def validate_frame(gray, pose, cat_vecs, cat_mag, K, db, args):
    fx, fy, cx, cy = K["fx"], K["fy"], K["cx"], K["cy"]
    H, W = gray.shape
    R_gt = np.array(pose["opencv_R_w2c"], float)

    dets = detect_centroids(gray, args.thr_abs, args.peak_sep, args.win, args.max_stars, args.centroid)
    det_px = np.array([[d["x"], d["y"]] for d in dets]) if dets else np.empty((0, 2))
    det_vecs = pix_to_cam(det_px, fx, fy, cx, cy) if len(det_px) else np.empty((0, 3))

    # deblending: a detection with a neighbor closer than iso_px has a flux-biased
    # centroid. Still counted for matching/overlay, but excluded from the solve and ID
    # so the recovered pose comes only from clean, well-separated stars.
    iso_mask = np.ones(len(det_px), bool)
    if len(det_px) > 1:
        nn, _ = cKDTree(det_px).query(det_px, k=2)
        iso_mask = nn[:, 1] > args.iso_px

    result = {"n_detected": len(dets), "n_isolated": int(iso_mask.sum())}

    # known-correspondence: project catalog through GT, match by pixel
    proj = (R_gt @ cat_vecs.T).T
    px, py, inframe = cam_to_pix(proj, fx, fy, cx, cy, W, H, margin=2.0)
    cat_idx_frame = np.where(inframe)[0]
    result["n_catalog_in_fov"] = int(len(cat_idx_frame))

    kc = {"n_matched": 0}
    if len(dets) and len(cat_idx_frame):
        proj_px = np.stack([px[inframe], py[inframe]], axis=1)
        tree = cKDTree(proj_px)
        dist, j = tree.query(det_px, k=1)
        # diagnostic: detection distribution vs nearest catalog projection, plus any
        # systematic pixel offset (reveals cx/cy or flip/rotation bugs)
        kc["det_within_px"] = {p: int((dist <= p).sum()) for p in (1, 2, 3, 5, 10, 20)}
        near = dist <= 20.0
        if near.any():
            off = det_px[near] - proj_px[j[near]]
            kc["median_offset_px"] = [float(np.median(off[:, 0])), float(np.median(off[:, 1]))]

        # gate -> iterative outlier-rejecting SVD, restricted to isolated detections
        # so crowded-field centroid bias doesn't leak into the attitude
        gate = (dist <= args.gate_px) & iso_mask
        if gate.sum() >= 3:
            b_m = det_vecs[gate]
            r_m = cat_vecs[cat_idx_frame[j[gate]]]
            keep = np.ones(len(b_m), bool)
            R_svd = None
            for _ in range(5):
                R_svd = wahba_svd(b_m[keep], r_m[keep])
                res = residuals_arcsec(R_svd, b_m, r_m)
                thr = max(3.0 * np.median(res[keep]), 60.0)
                newkeep = res < thr
                if newkeep.sum() == keep.sum() or newkeep.sum() < 3:
                    keep = newkeep if newkeep.sum() >= 3 else keep
                    break
                keep = newkeep
            res = residuals_arcsec(R_svd, b_m[keep], r_m[keep])
            kc["n_matched"] = int(keep.sum())
            kc["svd_error_arcsec"] = attitude_error_arcsec(R_svd, R_gt)
            pt, rl = error_components_arcsec(R_svd, R_gt)
            kc["pointing_arcsec"] = pt
            kc["roll_arcsec"] = rl
            kc["svd_residual_rms_arcsec"] = float(np.sqrt(np.mean(res ** 2)))
            kc["svd_residual_max_arcsec"] = float(res.max())
            # TRIAD baseline: among bright inliers, pick the two with the largest
            # angular separation. error ~ centroid_noise / sin(sep), so well-separated
            # stars give a fair 2-star baseline (close pairs are ill-conditioned)
            bm_k, rm_k = b_m[keep], r_m[keep]
            fl_k = np.array([d["flux"] for d in dets])[gate][keep]
            bright = np.argsort(fl_k)[::-1][:60]
            if len(bright) >= 2:
                Bv = bm_k[bright]
                G = Bv @ Bv.T
                iu, ju = np.triu_indices(len(bright), k=1)
                p = int(np.argmin(G[iu, ju]))  # min cosine -> max angular separation
                i0, i1 = bright[iu[p]], bright[ju[p]]
                R_tri = triad(bm_k[i0], bm_k[i1], rm_k[i0], rm_k[i1])
                kc["triad_error_arcsec"] = attitude_error_arcsec(R_tri, R_gt)
    result["known_correspondence"] = kc

    # lost-in-space: identify from image alone, then solve
    lis = {"n_identified": 0}
    if db is not None and len(det_vecs) >= 3:
        # vote over the brightest isolated stars: faint fields give ambiguous angular
        # matches and blended centroids corrupt inter-star angles, so bright+isolated
        # is the cleanest subset
        det_sub = det_vecs[iso_mask][:args.lis_max]
        assign = identify_lost_in_space(det_sub, db, args.angle_tol_arcsec, args.min_votes)
        lis["n_identified"] = len(assign)
        if len(assign) >= 3:
            di = list(assign.keys())
            ci_global = db["global_idx"][[assign[d] for d in di]]
            b_m = det_sub[di]
            r_m = cat_vecs[ci_global]
            # RANSAC consensus rejects mis-voted assignments before solving
            R_l, inl = ransac_attitude(b_m, r_m, args.lis_consensus_arcsec)
            if R_l is not None and inl is not None and int(inl.sum()) >= 3:
                lis["n_inliers"] = int(inl.sum())
                lis["svd_error_arcsec"] = attitude_error_arcsec(R_l, R_gt)
                res1 = residuals_arcsec(R_l, b_m[inl], r_m[inl])
                lis["svd_residual_rms_arcsec"] = float(np.sqrt(np.mean(res1 ** 2)))
    result["lost_in_space"] = lis

    return result, dets, (px, py, inframe)


def write_overlay(path, gray, dets, proj, R_gt):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    px, py, inframe = proj
    fig, ax = plt.subplots(figsize=(6, 6), dpi=110)
    ax.imshow(np.clip(gray / max(gray.max(), 1), 0, 1), cmap="gray", origin="upper")
    ax.scatter(px[inframe], py[inframe], s=70, facecolors="none", edgecolors="lime",
               linewidths=0.6, label="catalog (projected via GT)")
    if dets:
        ax.scatter([d["x"] for d in dets], [d["y"] for d in dets], s=8, c="red",
                   marker="x", label="detected centroid")
    ax.set_xlim(0, gray.shape[1]); ax.set_ylim(gray.shape[0], 0)
    ax.set_xticks([]); ax.set_yticks([])
    ax.legend(loc="upper right", fontsize=7, framealpha=0.6)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Validate camera attitude from rendered star fields")
    ap.add_argument("--indir", default="Validation/results/star_field")
    ap.add_argument("--thr_abs", type=float, default=12.0, help="absolute detection floor (summed-RGB DN)")
    ap.add_argument("--peak_sep", type=int, default=3, help="min separation between detected peaks (px)")
    ap.add_argument("--win", type=int, default=4, help="half-window for centroid (px)")
    ap.add_argument("--max_stars", type=int, default=1500, help="cap on detections kept (brightest first)")
    ap.add_argument("--centroid", choices=["cog", "gauss", "fit"], default="cog",
                    help="centroiding: flat center-of-gravity, Gaussian-weighted, or full 2D Gaussian fit (tightest)")
    ap.add_argument("--lis_max", type=int, default=80, help="brightest N detections used for lost-in-space")
    ap.add_argument("--lis_consensus_arcsec", type=float, default=60.0, help="RANSAC inlier tol for lost-in-space")
    ap.add_argument("--tol_px", type=float, default=3.0, help="(legacy) nearest-match report tolerance (px)")
    ap.add_argument("--gate_px", type=float, default=12.0, help="initial match gate for robust SVD (px)")
    ap.add_argument("--iso_px", type=float, default=6.0,
                    help="min neighbor distance for a detection to count as isolated (deblending)")
    ap.add_argument("--bright_mag", type=float, default=6.0, help="catalog subset for lost-in-space DB")
    ap.add_argument("--max_sep_deg", type=float, default=60.0, help="max star separation in pair DB")
    ap.add_argument("--angle_tol_arcsec", type=float, default=90.0, help="lost-in-space angle match tol")
    ap.add_argument("--min_votes", type=int, default=2)
    ap.add_argument("--overlay", action="store_true")
    ap.add_argument("--square_pixels", action="store_true",
                    help="diagnostic: force fy=fx (Blender square-pixel truth) to test the fl_y bug")
    ap.add_argument("--legacy_principal_point", action="store_true",
                    help="subtract 0.5px from cx,cy (for datasets rendered with the old W/2 "
                         "principal point, before the canonical intrinsics fix)")
    args = ap.parse_args()

    indir = os.path.abspath(args.indir)
    catalog = _load_json(os.path.join(indir, "star_catalog.json"))
    gt = _load_json(os.path.join(indir, "gt_poses.json"))
    intr = _load_json(os.path.join(indir, "camera_intrinsics.json"))
    fy = float(intr["fl_x"]) if args.square_pixels else float(intr["fl_y"])
    cx, cy = float(intr["cx"]), float(intr["cy"])
    if args.legacy_principal_point:
        # old pipeline wrote cx,cy = W/2 (pixel-edge); numpy/OpenCV index pixel-center,
        # so the true principal point is (W-1)/2 = W/2 - 0.5
        cx -= 0.5
        cy -= 0.5
        print(f"[Validator] legacy principal-point fix: {intr['cx']:.1f},{intr['cy']:.1f} -> {cx:.1f},{cy:.1f}")
    K = {"fx": float(intr["fl_x"]), "fy": fy, "cx": cx, "cy": cy}
    if args.square_pixels:
        print(f"[Validator] square_pixels: forcing fy=fx={K['fx']:.1f} (was fl_y={intr['fl_y']:.1f})")

    cat_vecs = np.array([s["u_world"] for s in catalog["stars"]], float)
    cat_mag = np.array([s["magnitude"] for s in catalog["stars"]], float)

    print(f"[Validator] catalog: {len(cat_vecs)} stars (mag<={catalog['mag_limit']}); "
          f"building lost-in-space DB (mag<={args.bright_mag}, sep<{args.max_sep_deg} deg)...")
    db = build_pair_db(cat_vecs, cat_mag, args.bright_mag, args.max_sep_deg)
    print(f"[Validator] pair DB: {len(db['ang'])} catalog pairs over "
          f"{len(db['global_idx'])} bright stars")

    overlay_dir = os.path.join(indir, "overlays")
    if args.overlay:
        os.makedirs(overlay_dir, exist_ok=True)

    report = []
    print()
    hdr = ("{:>6} {:>4} {:>5} | KC {:>7} {:>8} {:>8} {:>8} | LIS {:>3} {:>9}".format(
        "frame", "det", "fov", "matched", "svd_as", "triad_as", "resRMS_as", "id", "svd_as"))
    print(hdr); print("-" * len(hdr))
    for pose in gt["poses"]:
        fpath = os.path.join(indir, pose["file"])
        gray = load_gray(fpath)
        res, dets, proj = validate_frame(gray, pose, cat_vecs, cat_mag, K, db, args)
        res["frame"] = pose["file"]
        res["boresight"] = [pose["boresight_ra_hours"], pose["boresight_dec_degrees"], pose["roll_degrees"]]
        report.append(res)

        kc = res["known_correspondence"]; lis = res["lost_in_space"]
        print(f"{pose['frame_index']:>6} {res['n_detected']:>4} {res['n_catalog_in_fov']:>5} | "
              f"   {kc.get('n_matched', 0):>7} "
              f"{kc.get('svd_error_arcsec', float('nan')):>8.1f} "
              f"{kc.get('triad_error_arcsec', float('nan')):>8.1f} "
              f"{kc.get('svd_residual_rms_arcsec', float('nan')):>8.1f} | "
              f"    {lis.get('n_identified', 0):>3} "
              f"{lis.get('svd_error_arcsec', float('nan')):>9.1f}")

        dw = kc.get("det_within_px")
        if dw is not None:
            f1 = lambda x: f"{x:.1f}" if x is not None else "-"
            print(f"        diag: pointing={f1(kc.get('pointing_arcsec'))} roll={f1(kc.get('roll_arcsec'))} arcsec  "
                  f"det<=px {dw}  median_offset_px={kc.get('median_offset_px')}")

        if args.overlay:
            write_overlay(os.path.join(overlay_dir, f"overlay_{pose['frame_index']:03d}.png"),
                          gray, dets, proj, np.array(pose["opencv_R_w2c"], float))

    out = os.path.join(indir, "validation_report.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "frames": report}, f, indent=2)

    # Summary verdict
    kc_err = [r["known_correspondence"].get("svd_error_arcsec") for r in report
              if r["known_correspondence"].get("svd_error_arcsec") is not None]
    print()
    if kc_err:
        kc_err = np.array(kc_err)
        print(f"[Validator] known-correspondence SVD attitude error: "
              f"median {np.median(kc_err):.1f}\"  max {kc_err.max():.1f}\"  "
              f"({np.median(kc_err)/60:.2f}' / {kc_err.max()/60:.2f}')")
        verdict = "PASS" if kc_err.max() < 60.0 else ("MARGINAL" if kc_err.max() < 600.0 else "FAIL")
        print(f"[Validator] verdict: {verdict}  "
              f"(<1' sub-arcmin = frames correct; large constant offset = frame bug)")
    print(f"[Validator] report -> {out}")
    if args.overlay:
        print(f"[Validator] overlays -> {overlay_dir}")


if __name__ == "__main__":
    main()
