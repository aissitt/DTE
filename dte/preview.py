"""What a run will produce, before rendering: frames, eclipse, images, framing, and an
optional plot of the chaser trajectory in LVLH."""

import math

import numpy as np

from . import geometry, schema


def summarize(cfg):
    """A dict of derived numbers for a merged config."""
    out = {"scenario": cfg.get("RSO_name"), "pattern": cfg.get("inspection_orbit")}
    cam = cfg.get("camera") or {}
    hfov, vfov = geometry.field_of_view_deg(cam)
    out["fov_deg"] = (round(hfov, 2), round(vfov, 2))
    out["resolution"] = (int(cam.get("resolution_x", 640)), int(cam.get("resolution_y", cam.get("resolution_x", 640))))
    if cfg.get("inspection_orbit") not in schema.INSPECTION:
        return out
    t = geometry.timing(cfg)
    ts = geometry.times_s(t)
    out.update(period_min=t.period_s / 60, duration_min=t.seconds_total / 60, frames=t.total_frames,
               frame_interval_s=t.dt_s)
    shadow = geometry.eclipse(cfg, ts)
    if shadow is not None:
        out["sunlit"] = int((shadow == "sunlight").sum())
        out["penumbra"] = int((shadow == "penumbra").sum())
        out["umbra"] = int((shadow == "umbra").sum())
        kept = t.total_frames - (out["umbra"] if cfg.get("filter_eclipse") else 0)
    else:
        kept = t.total_frames
    out["frames_rendered"] = kept
    chaser, hilmi = geometry.cameras_rendered(cfg)
    out["cameras"] = chaser + hilmi
    out["images"] = kept * (chaser + hilmi)
    pos = geometry.chaser_lvlh_m(cfg, ts)
    rng = np.linalg.norm(pos, axis=1)
    out["range_m"] = (float(rng.min()), float(rng.max()))
    radius = geometry.bounding_radius_m(cfg.get("RSO_name", ""))
    if radius:
        out["rso_radius_m"] = radius
        out["rso_px"] = (geometry.pixels_across(radius, rng.max(), cam),
                         geometry.pixels_across(radius, rng.min(), cam))
        if hilmi:
            dist = [(c["slug"], geometry.hilmi_distance_m(c["pos_m"], radius)) for c in geometry.hilmi_rig(cfg)]
            out["hilmi"] = [(slug, d, geometry.pixels_across(radius, d, cam)) for slug, d in dist]
    out["folder"] = geometry.scenario_folder(cfg)
    out["_ts"], out["_pos"], out["_shadow"] = ts, pos, shadow
    return out


def format_summary(s):
    rows = [("Target", s["scenario"]), ("Pattern", s["pattern"]),
            ("Field of view", f"{s['fov_deg'][0]:.2f} x {s['fov_deg'][1]:.2f} deg at "
                              f"{s['resolution'][0]} x {s['resolution'][1]} px")]
    if "frames" in s:
        rows += [("Orbital period", f"{s['period_min']:.1f} min"),
                 ("Duration", f"{s['duration_min']:.1f} min, {s['frames']} frames every {s['frame_interval_s']:.2f} s")]
        if "sunlit" in s:
            rows.append(("Illumination", f"{s['sunlit']} sunlit, {s['penumbra']} penumbra, {s['umbra']} umbra"))
        rows += [("Rendered", f"{s['frames_rendered']} frames x {s['cameras']} cameras = {s['images']} images"),
                 ("Chaser range", f"{s['range_m'][0]:.1f} to {s['range_m'][1]:.1f} m")]
        if "rso_px" in s:
            rows.append(("Target size", f"{s['rso_radius_m']:.2f} m bounding radius, {s['rso_px'][0]:.0f} to "
                                        f"{s['rso_px'][1]:.0f} px across from the chaser"))
        for slug, d, px in s.get("hilmi", []):
            rows.append((f"  {slug}", f"{d:.1f} m, {px:.0f} px"))
        rows.append(("Output", s["folder"]))
    w = max(len(k) for k, _ in rows)
    return "\n".join(f"{k:<{w}}  {v}" for k, v in rows)


def plot(s, cfg, path):
    """LVLH trajectory (along-track vs radial, zenith up) with umbra frames greyed, the RSO's
    bounding sphere and the rig cameras; a range strip underneath."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pos, shadow, ts = s["_pos"], s["_shadow"], s["_ts"]
    lit = np.ones(len(ts), bool) if shadow is None else shadow != "umbra"
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_axes([0.09, 0.36, 0.88, 0.56])
    x, z = pos[:, 0], -pos[:, 2]
    ax.plot(x, z, color="0.85", lw=1, zorder=1)
    ax.scatter(x[lit], z[lit], s=4, color="#1f6fb4", zorder=2, linewidths=0)
    ax.scatter(x[~lit], z[~lit], s=4, color="0.55", zorder=2, linewidths=0)
    ax.scatter([x[0]], [z[0]], s=30, color="#1f6fb4", marker="o", zorder=3)
    r = s.get("rso_radius_m")
    if r:
        ax.add_patch(plt.Circle((0, 0), r, color="#c0392b", alpha=0.25, lw=0))
        for c in geometry.hilmi_rig(cfg) if s.get("hilmi") else []:
            px, _, pz = c["pos_m"]
            pr = [v + math.copysign(r, v) if abs(v) > 1e-9 else 0.0 for v in (px, 0, pz)]
            if c["pos_m"][1] == 0:
                ax.scatter([pr[0]], [-pr[2]], marker="s", s=28, color="#2d2d2d", zorder=4)
    ax.scatter([0], [0], s=12, color="#c0392b", zorder=4)
    pad = 0.08 * max(np.ptp(x), np.ptp(z), 2 * (r or 1))
    xs = np.concatenate([x, [-(r or 0), r or 0]])
    zs = np.concatenate([z, [-(r or 0), r or 0]])
    ax.set_xlim(xs.min() - pad, xs.max() + pad)
    ax.set_ylim(zs.min() - pad, zs.max() + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("along-track (m)")
    ax.set_ylabel("zenith (m)")
    ax.set_title(f"{cfg.get('RSO_name')}  {cfg.get('inspection_orbit')}  delta_x {cfg.get('delta_x')} m",
                 loc="left", fontsize=11)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    bx = fig.add_axes([0.09, 0.09, 0.88, 0.17])
    rng = np.linalg.norm(pos, axis=1)
    bx.plot(ts / 60, rng, color="#1f6fb4", lw=1.2)
    if shadow is not None and (~lit).any():
        bx.fill_between(ts / 60, 0, rng.max() * 1.05, where=~lit, color="0.9", lw=0)
    bx.set_ylim(0, rng.max() * 1.05)
    bx.set_xlabel("time (min)")
    bx.set_ylabel("range (m)")
    for sp in ("top", "right"):
        bx.spines[sp].set_visible(False)
    fig.savefig(path, dpi=150)
    plt.close(fig)
