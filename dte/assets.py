"""Where the pipeline finds a satellite's CAD model, mirrored from
Scene/import_objects.import_and_rescale_satellite.

Segmented models are CAD/segmented/sat_components_<name>.glb (the older layout,
CAD/segmented/<name>.glb, is also found). Unsegmented models are searched in CAD/raw,
then CAD. Names are tried as given, without dashes and underscores, and as the catalog's
CadModel override.
"""

from pathlib import Path

from . import geometry
from .config import REPO

EXTS = (".glb", ".fbx")


def candidate_names(name, repo=REPO):
    nm = str(name)
    names = [nm]
    stripped = nm.replace("-", "").replace("_", "")
    if stripped != nm:
        names.append(stripped)
    entry = geometry.satellite_entry(nm, repo) or {}
    override = entry.get("CadModel") or entry.get("CADModel") or entry.get("cad_model")
    if override:
        names.insert(0, override)
    return names


def _labeling(cfg):
    return ((cfg.get("labeling") or {}).get("dte") or {})


def _repo_path(value, repo):
    p = Path(value)
    return p if p.is_absolute() else Path(repo) / p


def segmented_model(cfg, repo=REPO):
    lab = _labeling(cfg)
    if not lab.get("use_segmented_glb", True):
        return None
    if lab.get("segmented_glb"):
        p = _repo_path(lab["segmented_glb"], repo)
        if p.exists():
            return p
    seg_dir = _repo_path(lab.get("segmented_cad_dir") or Path(cfg.get("cad_dir", "CAD")) / "segmented", repo)
    for nm in candidate_names(cfg.get("RSO_name", ""), repo):
        for stem in (f"sat_components_{nm}", nm):
            for ext in EXTS:
                if (seg_dir / f"{stem}{ext}").exists():
                    return seg_dir / f"{stem}{ext}"
    return None


def raw_model(cfg, repo=REPO):
    cad = _repo_path(cfg.get("cad_dir", "CAD"), repo)
    for d in (cad / "raw", cad):
        for nm in candidate_names(cfg.get("RSO_name", ""), repo):
            for ext in EXTS:
                if (d / f"{nm}{ext}").exists():
                    return d / f"{nm}{ext}"
    return None


def available(repo=REPO, cad_dir="CAD"):
    """(all model names, names with a segmented model) in this checkout."""
    cad = _repo_path(cad_dir, repo)
    seg = {p.stem.removeprefix("sat_components_") for p in (cad / "segmented").glob("*.glb")}
    raw = {p.stem for d in (cad / "raw", cad) for p in d.glob("*.glb")}
    return sorted(seg | raw, key=str.lower), sorted(seg, key=str.lower)
