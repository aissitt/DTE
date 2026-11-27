"""The run config as the pipeline will see it, with where each value came from.

Mirrors Scene/config_loader.load_run_config layer by layer (the test in
Scene/tests/test_dte_cli.py checks that both give the same dict) and records, per
top-level key, the layer that last set it.
"""

import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SUB_CONFIG_KEYS = ("orbit", "scoring", "labeling", "render")


def scene_import(name):
    """Import a Blender-free module from Scene/ (orbit_utils, config_loader, mission_csv), or one
    that only imports bpy at module level (utils), with bpy stubbed out."""
    import importlib
    import types
    scene = str(REPO / "Scene")
    if scene not in sys.path:
        sys.path.insert(0, scene)
    for stub in ("bpy", "mathutils"):
        sys.modules.setdefault(stub, types.ModuleType(stub))
    return importlib.import_module(name)


@dataclass
class Layer:
    label: str
    path: Path | None
    data: dict


@dataclass
class Merged:
    config: dict
    source: dict
    layers: list
    missing_subconfigs: list = field(default_factory=list)
    env_output_path: str | None = None


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def file_layers(config_path, repo_root, tag):
    """config.json and the sub-configs it names, as separate layers in merge order.
    Sub-config paths resolve against the repo root, as config_loader does."""
    base = _load(config_path)
    layers = [Layer(f"{tag}:{Path(config_path).name}", Path(config_path), base)]
    missing = []
    for key in SUB_CONFIG_KEYS:
        rel = (base.get("configs") or {}).get(key)
        if not rel:
            continue
        p = Path(rel)
        p = p if p.is_absolute() else (Path(repo_root) / p).resolve()
        if p.exists():
            layers.append(Layer(f"{tag}:{key}", p, _load(p)))
        else:
            missing.append((f"{tag}:{key}", rel, p))
    return layers, missing


def merge(overlay=None, cli=None, repo_root=REPO, derived=True):
    """Merge exactly as config_loader.load_run_config does and record provenance. derived=False
    skips the values the loader sizes to the RSO (the monitoring-camera offsets)."""
    repo_root = Path(repo_root)
    loader = scene_import("config_loader")
    layers, missing = file_layers(repo_root / "config.json", repo_root, "repo")
    if overlay:
        overlay = Path(overlay).expanduser().resolve()
        if overlay != (repo_root / "config.json").resolve():
            more, miss = file_layers(overlay, repo_root, "overlay")
            layers += more
            missing += miss
    if cli:
        layers.append(Layer("cli", None, dict(cli)))

    cfg, source = {}, {}
    for layer in layers:
        loader.deep_update(cfg, layer.data)
        for key in layer.data:
            source[key] = layer.label
    cfg["project_root"] = str(repo_root)
    source["project_root"] = "loader"
    for key, val in loader.DEFAULTS.items():
        if key not in cfg:
            cfg[key] = val
            source[key] = "code default"
    out = cfg.get("output_path")
    if not out:
        cfg["output_path"] = str((repo_root / "Scene" / "Datasets").resolve())
        source.setdefault("output_path", "loader")
    elif isinstance(out, str) and not os.path.isabs(out):
        cfg["output_path"] = str((repo_root / out).resolve())
    if derived and loader.fill_derived(cfg, repo_root):
        source["hilmi_cameras"] = "sized to RSO"
    return Merged(cfg, source, layers, missing, os.environ.get("CLI_OUTPUT_PATH"))


def parse_set(items):
    """--set key=value pairs; values are parsed as JSON when they parse, else kept as strings.
    Dotted keys (camera.lens_mm=85) set one key of a nested block."""
    out = {}
    for item in items or []:
        key, _, raw = item.partition("=")
        try:
            val = json.loads(raw)
        except json.JSONDecodeError:
            val = raw
        parts = key.split(".")
        node = out
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = val
    return out
