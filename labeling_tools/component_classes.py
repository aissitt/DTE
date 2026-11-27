#!/usr/bin/env python3
"""What each CAD component is, and how components collapse into training classes.

Every component keeps its own mesh and mask colour. Choosing fewer classes never re-cuts a model or re-renders
anything: a class set only decides which label each component's mask receives.

Metadata per component, stored in class_keys/labels_<SAT>.json and copied into the COCO categories:
  kind     what the part physically is: antenna, telescope, radiator, rtg, ...
  class    six-class label: antenna, startracker, thruster, instrument, body, solar
  on_body  an instrument mounted on the bus. These are the instruments the "fused" class set merges into body.
  fused_group  optional. Components on one satellite sharing this value become one box and mask under fused only.

Components are physical objects, so detection gets one box each: four separate solar panels are four components. The
exceptions are the bus (under fused and full, everything labelled body on one satellite becomes a single box and mask)
and fused_group, a reviewer's decision that several components count as one object under fused.

Class sets (coco_to_yolo_grouped.py --class-set, or labeling config class_set):
  fused      default. Six classes, with on-body instruments merged into body
  full       all six classes
  kind       one class per kind
  component  one class per component

Decisions live in component_classes.json. After changing it or adding a model, rewrite the labels:
  python labeling_tools/component_classes.py            # write the fields into class_keys/labels_*.json
  python labeling_tools/component_classes.py --check    # fail if any labels file is out of date, e.g. in CI
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "component_classes.json"
CLASS_KEYS = HERE / "class_keys"
CLASS_SETS = ("fused", "full", "kind", "component")
DEFAULT_CLASS_SET = "fused"
META_FIELDS = ("kind", "class", "on_body", "fused_group")
BODY_MERGED_CLASS_SETS = ("fused", "full")

_config = json.loads(CONFIG.read_text())


def kind_from_name(name: str) -> Optional[str]:
    """Kind from the <Kind>_<Detail> naming convention, or None when the prefix is unknown."""
    return _config["kind_by_prefix"].get(name.split("_")[0].lower())


def component_meta(sat: str, name: str) -> dict:
    """Metadata for one component. Raises on an unknown prefix, so every new prefix needs a decision in the JSON."""
    kind = kind_from_name(name)
    if kind is None:
        raise ValueError(f"{sat}: component {name!r} has an unknown prefix. Add it to {CONFIG.name}.")
    meta = {"kind": kind, "class": _config["class_by_kind"][kind], "on_body": True}
    meta.update(_config["overrides"].get(sat, {}).get(name, {}))
    return meta


def label_for(name: str, meta: Optional[dict], class_set: str = DEFAULT_CLASS_SET) -> str:
    """Training label of one component under a class set.

    meta is the component's metadata, normally from a COCO category. Without it (COCO written before this metadata
    existed, or the whole-satellite category) the class comes from the name, so a reviewer override cannot apply.
    A name with no known prefix stays its own class: that is how the whole-satellite category passes through.
    """
    if class_set not in CLASS_SETS:
        raise ValueError(f"Unknown class set {class_set!r}. Choose from {CLASS_SETS}.")
    if class_set == "component":
        return name
    if not meta or "class" not in meta:
        kind = kind_from_name(name)
        if kind is None:
            return name
        meta = {"kind": kind, "class": _config["class_by_kind"][kind], "on_body": True}
    if class_set == "kind":
        return meta["kind"]
    if class_set == "fused" and meta["class"] == "instrument" and meta.get("on_body", True):
        return "body"
    return meta["class"]


def box_group(label: str, meta: Optional[dict], class_set: str = DEFAULT_CLASS_SET) -> Optional[str]:
    """Which shared box a component falls in under a class set, or None when it keeps its own box.

    label is the component's label_for() result. Used by coco_to_yolo_grouped.py to merge annotations and by the viewer to count boxes.
    """
    if label == "body" and class_set in BODY_MERGED_CLASS_SETS:
        return "body"
    if class_set == "fused" and meta:
        return meta.get("fused_group")
    return None


def annotate_file(path: Path, write: bool) -> bool:
    """Bring one labels_<SAT>.json up to date. Mask colours and names are never changed. Returns True if it changed."""
    sat = path.stem[len("labels_"):]
    before = path.read_text()
    labels = json.loads(before)
    for hex_key, info in labels.items():
        info.pop("fused_group", None)  # optional field: drop it when the override is gone
        info.update(component_meta(sat, info["name"]))
    after = json.dumps(labels, indent=2) + "\n"
    if after == before:
        return False
    if write:
        path.write_text(after)
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description="Write component metadata into class_keys/labels_*.json.")
    ap.add_argument("--check", action="store_true", help="Change nothing; exit 1 if any labels file is out of date.")
    args = ap.parse_args()
    stale = [p.name for p in sorted(CLASS_KEYS.glob("labels_*.json")) if annotate_file(p, write=not args.check)]
    print(("Out of date: " if args.check else "Updated: ") + (", ".join(stale) or "none"))
    return 1 if args.check and stale else 0


if __name__ == "__main__":
    sys.exit(main())
