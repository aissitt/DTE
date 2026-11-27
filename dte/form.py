"""A single-file HTML config builder generated from the schema and this checkout's assets.

The page embeds the schema, the shipped repo config (the base the overlay is diffed
against), the CAD models, segmented models, label maps, satellite bounding radii and
camera presets, so it works offline and matches the repo it was built from.
"""

import json
import math
from pathlib import Path

from . import assets, geometry, launch, schema
from .config import REPO, merge

TEMPLATE = Path(__file__).with_name("form_template.html")
MACHINE_KEYS = ("project_root", "output_path")


def page_data(repo=REPO):
    repo = Path(repo)
    base = merge(None, repo_root=repo, derived=False).config
    for k in MACHINE_KEYS:
        base.pop(k, None)
    base.pop("configs", None)
    dims = json.loads((repo / "CAD" / "Sat_Dimensions.json").read_text())
    sats = {}
    for e in dims if isinstance(dims, list) else dims.get("satellites", []):
        r = 0.5 * math.sqrt(sum((e[k] / 100.0) ** 2 for k in ("Depth_cm", "Length_cm", "Height_cm")))
        for n in [e["Satellite"], *(e.get("Aliases") or [])]:
            sats[geometry.canon(n)] = round(r, 4)
    cad, seg = assets.available(repo)
    labels = sorted(p.stem[len("labels_"):] for p in (repo / "labeling_tools" / "class_keys").glob("labels_*.json"))
    presets = sorted(k for k in json.loads((repo / "configs" / "cameras.json").read_text()) if k != "notes")
    example = {k: v for k, v in launch.STARTERS["inspection"].items() if k not in MACHINE_KEYS}
    return {"schema": schema.build(), "base": base, "example": example, "sats": sats, "cad": cad,
            "segmented": seg, "labels": labels, "presets": presets}


def render(fragment=False, repo=REPO):
    data = json.dumps(page_data(repo), separators=(",", ":")).replace("</", "<\\/")
    body = TEMPLATE.read_text().replace("/*DTE_DATA*/null", data)
    if fragment:
        return body
    return ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
            '</head>\n<body>\n' + body + "\n</body>\n</html>\n")
