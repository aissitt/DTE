bl_info = {
    "name": "DTE",
    "author": "DTE contributors",
    "version": (0, 1, 0),
    "blender": (4, 3, 0),
    "location": "3D Viewport > Sidebar > DTE",
    "description": "Edit, check, preview and launch DTE runs",
    "category": "Render",
}

import copy
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty

REPO_DEFAULT = ""
ADDON = __name__
SCALAR = ("boolean", "integer", "number", "string")
PREVIEW_SCENE = "DTE preview"
EMPTY_ENUM = "_DEFAULT_"
STILL_IMAGE = "DTE still"

STATE = {"overlay_path": "", "overlay": {}, "loaded": {}, "merged": None, "findings": [], "summary": [],
         "notes": [], "specs": [], "choices": {}, "appended": [], "jobs": {}}
CLASSES = {"fields": None, "panels": []}


def _prefs():
    addon = bpy.context.preferences.addons.get(ADDON)
    return addon.preferences if addon else None


def repo_root():
    p = _prefs()
    for cand in ((p.repo_path if p else ""), REPO_DEFAULT, str(Path(__file__).resolve().parents[1])):
        if cand and (Path(bpy.path.abspath(cand)) / "dte" / "schema.py").exists():
            return Path(bpy.path.abspath(cand)).resolve()
    return None


def dte():
    root = repo_root()
    if root is None:
        raise RuntimeError("DTE repository not found; set it in the add-on preferences")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import dte.assets
    import dte.config
    import dte.launch
    import dte.lint
    import dte.preview
    import dte.schema
    return sys.modules["dte"]


def ident(key):
    return key.replace(".", "__")


def _base_type(t):
    if isinstance(t, list):
        rest = [x for x in t if x != "null"]
        return (rest[0] if len(rest) == 1 else None), "null" in t
    return t, False


def field_specs(sch):
    specs = []

    def add(key, prop, parent=None):
        typ, nullable = _base_type(prop.get("type"))
        if typ not in SCALAR:
            return
        parent = parent or {}
        group = prop.get("x-dte-group") or parent.get("x-dte-group") or "Other"
        title = prop.get("title") or key.split(".")[-1]
        units = prop.get("x-dte-units")
        specs.append({
            "key": key, "id": ident(key), "type": typ, "nullable": nullable,
            "title": f"{title} ({units})" if units else title,
            "desc": prop.get("description", ""), "default": prop.get("default"),
            "enum": prop.get("enum"), "choices_from": prop.get("x-dte-choices-from"),
            "group": group, "advanced": bool(prop.get("x-dte-advanced") or parent.get("x-dte-advanced")),
            "show_if": prop.get("x-dte-show-if") or parent.get("x-dte-show-if"),
            "min": prop.get("minimum", prop.get("exclusiveMinimum")), "max": prop.get("maximum"),
        })

    for key, prop in sch["properties"].items():
        prop = dte().schema.resolve(sch, prop)
        if prop.get("type") == "object" and isinstance(prop.get("properties"), dict):
            for sub, sp in prop["properties"].items():
                add(f"{key}.{sub}", dte().schema.resolve(sch, sp), prop)
        else:
            add(key, prop)
    return specs


def _choices(spec):
    if not spec["choices_from"]:
        return []
    root = repo_root()
    out = set()
    for pat in spec["choices_from"]:
        if pat.endswith(":keys"):
            try:
                out |= {k for k in json.loads((root / pat[:-5]).read_text()) if k != "notes"}
            except Exception:
                pass
    if spec["key"] == "RSO_name":
        cad, _ = dte().assets.available(root)
        out |= set(cad)
    for pat in spec["choices_from"]:
        if not pat.endswith(":keys"):
            out |= {p.stem for p in root.glob(pat)}
    return sorted(out)


def _make_prop(spec):
    name, desc = spec["title"], spec["desc"]
    d = spec["default"]
    if spec["type"] == "boolean":
        return BoolProperty(name=name, description=desc, default=bool(d) if d is not None else False)
    if spec["type"] == "integer":
        kw = {}
        if isinstance(spec["min"], (int, float)):
            kw["min"] = int(math.ceil(spec["min"]))
        if isinstance(spec["max"], (int, float)):
            kw["max"] = int(spec["max"])
        return IntProperty(name=name, description=desc, default=int(d) if isinstance(d, (int, float)) else 0, **kw)
    if spec["type"] == "number":
        kw = {}
        if isinstance(spec["min"], (int, float)):
            kw["min"] = float(spec["min"])
        if isinstance(spec["max"], (int, float)):
            kw["max"] = float(spec["max"])
        return FloatProperty(name=name, description=desc, default=float(d) if isinstance(d, (int, float)) else 0.0,
                             precision=4, step=10, **kw)
    if spec["enum"]:
        items = [(str(v), str(v), "") if v != "" else (EMPTY_ENUM, "Default", "") for v in spec["enum"]]
        default = (str(d) if d != "" else EMPTY_ENUM) if d in spec["enum"] else items[0][0]
        return EnumProperty(name=name, description=desc, items=items, default=default)
    if spec["choices_from"]:
        key = spec["id"]

        def search(self, context, edit_text):
            return [c for c in STATE["choices"].get(key, []) if edit_text.lower() in c.lower()]
        return StringProperty(name=name, description=desc, default=str(d or ""), search=search)
    return StringProperty(name=name, description=desc, default=str(d) if d is not None else "")


def build_fields():
    unregister_fields()
    sch = dte().schema.build()
    specs = field_specs(sch)
    ann = {}
    for s in specs:
        ann[s["id"]] = _make_prop(s)
        if s["nullable"]:
            ann[s["id"] + "__set"] = BoolProperty(name="Set", description=f"Unset means: {s['desc'] or 'code default'}")
        if s["choices_from"]:
            STATE["choices"][s["id"]] = _choices(s)
    cls = type("DTE_PG_fields", (bpy.types.PropertyGroup,), {"__annotations__": ann})
    bpy.utils.register_class(cls)
    bpy.types.WindowManager.dte_fields = PointerProperty(type=cls)
    CLASSES["fields"] = cls
    STATE["specs"] = specs
    groups = [g for g in sch.get("x-dte-groups", []) if any(s["group"] == g for s in specs)]
    groups += sorted({s["group"] for s in specs} - set(groups))
    for i, g in enumerate(groups):
        pcls = type(f"DTE_PT_group_{i}", (DTEGroupPanel,), {
            "bl_idname": f"DTE_PT_group_{i}", "bl_label": g, "bl_parent_id": "DTE_PT_main",
            "bl_options": {"DEFAULT_CLOSED"}, "dte_group": g, "bl_order": 10 + i})
        bpy.utils.register_class(pcls)
        CLASSES["panels"].append(pcls)
    return specs


def unregister_fields():
    for pcls in reversed(CLASSES["panels"]):
        bpy.utils.unregister_class(pcls)
    CLASSES["panels"] = []
    if CLASSES["fields"] is not None:
        del bpy.types.WindowManager.dte_fields
        bpy.utils.unregister_class(CLASSES["fields"])
        CLASSES["fields"] = None


def _get(cfg, dotted):
    node = cfg
    for p in dotted.split("."):
        if not isinstance(node, dict) or p not in node:
            return None
        node = node[p]
    return node


def _same(a, b):
    if isinstance(a, float) or isinstance(b, float):
        try:
            return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-9)
        except (TypeError, ValueError):
            return False
    return a == b


def read_field(fields, spec):
    if spec["nullable"] and not getattr(fields, spec["id"] + "__set"):
        return None
    v = getattr(fields, spec["id"])
    if spec["enum"] and v == EMPTY_ENUM:
        return ""
    if spec["type"] == "number":
        return float(f"{v:.7g}")
    return v


def write_field(fields, spec, value):
    """Set a field from a config value; returns a note when the value cannot be shown."""
    if spec["nullable"]:
        setattr(fields, spec["id"] + "__set", value is not None)
        if value is None:
            return None
    if value is None:
        value = spec["default"]
        if value is None:
            return None
    try:
        if spec["type"] == "boolean":
            value = bool(value)
        elif spec["type"] == "integer":
            value = int(value)
        elif spec["type"] == "number":
            value = float(value)
        else:
            value = str(value)
            if spec["enum"] and value == "":
                value = EMPTY_ENUM
        setattr(fields, spec["id"], value)
    except (TypeError, ValueError):
        return f"{spec['key']} = {json.dumps(value)} cannot be shown in the panel; it is kept as is"
    return None


def load(path=None):
    d = dte()
    STATE["notes"] = []
    if path:
        path = str(Path(bpy.path.abspath(path)).resolve())
        overlay = json.loads(Path(path).read_text())
    else:
        overlay = {}
    merged = d.config.merge(path or None, derived=False)
    fields = bpy.context.window_manager.dte_fields
    loaded = {}
    for s in STATE["specs"]:
        note = write_field(fields, s, _get(merged.config, s["key"]))
        if note:
            STATE["notes"].append(note)
        loaded[s["id"]] = read_field(fields, s)
    STATE.update(overlay_path=path or "", overlay=overlay, loaded=loaded, merged=merged, findings=[], summary=[])
    bpy.context.window_manager.dte_overlay_path = path or ""


def edits():
    """{dotted key: value} for fields changed since the config was loaded."""
    fields = bpy.context.window_manager.dte_fields
    out = {}
    for s in STATE["specs"]:
        v = read_field(fields, s)
        if not _same(v, STATE["loaded"].get(s["id"])):
            out[s["key"]] = v
    return out


def nested(flat):
    out = {}
    for k, v in flat.items():
        node = out
        parts = k.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = v
    return out


def shadowed(changed):
    """Edited keys that a sub-config named by the overlay sets again, so the edit would not apply."""
    m = STATE["merged"]
    if not m or not STATE["overlay_path"]:
        return []
    base_label = f"overlay:{Path(STATE['overlay_path']).name}"
    out = []
    for k in changed:
        top = k.split(".")[0]
        for layer in m.layers:
            if layer.label.startswith("overlay:") and layer.label != base_label and top in layer.data:
                out.append(f"{k} is also set in {layer.path}; the edit is saved in the overlay but that file wins")
    return out


def save(path=None):
    path = str(Path(bpy.path.abspath(path or STATE["overlay_path"])).resolve())
    changed = edits()
    notes = []
    if shadowed(changed):
        loader = dte().config.scene_import("config_loader")
        out = {}
        folded = []
        for layer in STATE["merged"].layers:
            if layer.label.startswith("overlay:"):
                loader.deep_update(out, copy.deepcopy(layer.data))
                folded.append(layer.path.name)
        out.pop("configs", None)
        notes.append(f"folded {', '.join(folded[1:])} into the file so the edits apply")
    else:
        out = copy.deepcopy(STATE["overlay"])
    for k, v in changed.items():
        dte().launch._deep_set(out, k, v)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(out, indent=2) + "\n")
    load(path)
    STATE["notes"] = notes + STATE["notes"]
    return path, len(changed)


def current_merged():
    d = dte()
    cli = nested(edits())
    if not STATE["overlay_path"]:
        base = copy.deepcopy(STATE["overlay"])
        d.config.scene_import("config_loader").deep_update(base, cli)
        cli = base
    return d.config.merge(STATE["overlay_path"] or None, cli=cli, derived=True)


def visible(spec, fields, advanced):
    if spec["advanced"] and not advanced:
        return False
    cond = spec["show_if"]
    if not cond:
        return True
    by_key = {s["key"]: s for s in STATE["specs"]}
    for k, want in cond.items():
        cur = read_field(fields, by_key[k]) if k in by_key else _get(STATE["merged"].config if STATE["merged"] else {}, k)
        wants = want if isinstance(want, list) else [want]
        if not any(str(cur).upper() == str(w).upper() for w in wants):
            return False
    return True


def _redraw():
    for w in bpy.context.window_manager.windows:
        for a in w.screen.areas:
            if a.type in ("VIEW_3D", "IMAGE_EDITOR"):
                a.tag_redraw()


def start_job(name, cmd, log_path, on_done=None):
    old = STATE["jobs"].get(name)
    if old and old["proc"].poll() is None:
        raise RuntimeError(f"{name} is already running")
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = open(log_path, "w")
    log.write(" ".join(cmd) + "\n\n")
    log.flush()
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=dte().launch.blender_env(cmd[0]))
    STATE["jobs"][name] = {"proc": proc, "log": log, "log_path": str(log_path), "start": time.time(),
                           "on_done": on_done, "rc": None, "error": ""}
    if not bpy.app.timers.is_registered(poll_jobs):
        bpy.app.timers.register(poll_jobs, first_interval=1.0)


def poll_jobs():
    running = False
    for name, j in STATE["jobs"].items():
        if j["rc"] is not None:
            continue
        rc = j["proc"].poll()
        if rc is None:
            running = True
            continue
        j["log"].close()
        j["rc"] = rc
        j["end"] = time.time()
        if rc == 0 and j["on_done"]:
            try:
                j["on_done"]()
            except Exception as e:
                j["error"] = str(e)
    _redraw()
    return 1.0 if running else None


def log_tail(path, n=1):
    try:
        lines = [ln for ln in Path(path).read_text(errors="replace").splitlines() if ln.strip()]
        return lines[-n:]
    except OSError:
        return []


def append_scene(blend):
    if STATE["appended"]:
        alive = []
        for i in STATE["appended"]:
            try:
                i.name
                alive.append(i)
            except ReferenceError:
                pass
        keep = [sc for sc in bpy.data.scenes if sc not in alive]
        if keep:
            for w in bpy.context.window_manager.windows:
                if w.scene in alive:
                    w.scene = keep[0]
            bpy.data.batch_remove(alive)
        STATE["appended"] = []
    before = {c: set(getattr(bpy.data, c)) for c in ("scenes", "objects", "meshes", "materials", "images",
                                                      "node_groups", "worlds", "cameras", "lights", "collections",
                                                      "actions", "texts")}
    with bpy.data.libraries.load(str(blend), link=False) as (src, dst):
        dst.scenes = list(src.scenes)
    new = []
    for c, old in before.items():
        new += [i for i in getattr(bpy.data, c) if i not in old]
    STATE["appended"] = new
    scenes = [s for s in dst.scenes if s is not None]
    if not scenes:
        raise RuntimeError(f"no scene in {blend}")
    sc = max(scenes, key=lambda s: len(s.objects))
    sc.name = PREVIEW_SCENE
    for w in bpy.context.window_manager.windows:
        w.scene = sc


def show_image(path):
    old = bpy.data.images.get(STILL_IMAGE)
    if old:
        bpy.data.images.remove(old)
    img = bpy.data.images.load(str(path), check_existing=False)
    img.name = STILL_IMAGE
    shown = False
    for w in bpy.context.window_manager.windows:
        for a in w.screen.areas:
            if a.type == "IMAGE_EDITOR":
                a.spaces.active.image = img
                shown = True
    return shown


def work_dir():
    if not STATE["overlay_path"]:
        raise RuntimeError("save the config to a file first; previews are written next to it")
    return Path(STATE["overlay_path"]).parent / "dte_preview"


def lint_errors(merged):
    return [f for f in dte().lint.run(merged) if f["level"] == "ERROR"]


class DTE_AP_prefs(bpy.types.AddonPreferences):
    bl_idname = ADDON

    repo_path: StringProperty(name="DTE repository", subtype="DIR_PATH", default=REPO_DEFAULT,
                              update=lambda self, ctx: _safe_build())

    def draw(self, context):
        self.layout.prop(self, "repo_path")
        root = repo_root()
        self.layout.label(text=f"Using {root}" if root else "No DTE checkout found at this path",
                          icon="CHECKMARK" if root else "ERROR")


def _safe_build():
    try:
        build_fields()
        load(STATE["overlay_path"] or None)
    except Exception as e:
        STATE["notes"] = [f"could not read the DTE schema: {e}"]


class DTE_OT_load(bpy.types.Operator):
    bl_idname = "dte.load"
    bl_label = "Load config"
    bl_description = "Load an overlay config.json; the repo config is the base"
    filepath: StringProperty(subtype="FILE_PATH")
    filter_glob: StringProperty(default="*.json", options={"HIDDEN"})

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        try:
            load(self.filepath)
        except Exception as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        self.report({"INFO"}, f"loaded {self.filepath}")
        return {"FINISHED"}


class DTE_OT_new(bpy.types.Operator):
    bl_idname = "dte.new"
    bl_label = "New"
    bl_description = "Start from a starter config (not saved until you save it)"
    kind: EnumProperty(items=[("inspection", "Inspection", ""), ("turntable", "Turntable", ""),
                              ("ephemeris", "Ephemeris CSV", ""), ("repo", "Repo defaults", "")])

    def execute(self, context):
        try:
            load(None)
            if self.kind != "repo":
                starter = {k: v for k, v in dte().launch.STARTERS[self.kind].items() if k != "output_path"}
                STATE["overlay"] = copy.deepcopy(starter)
                merged = dte().config.merge(None, cli=starter, derived=False)
                fields = context.window_manager.dte_fields
                for s in STATE["specs"]:
                    write_field(fields, s, _get(merged.config, s["key"]))
                    STATE["loaded"][s["id"]] = read_field(fields, s)
                STATE["merged"] = merged
        except Exception as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        return {"FINISHED"}


class DTE_OT_save(bpy.types.Operator):
    bl_idname = "dte.save"
    bl_label = "Save"
    bl_description = "Write the overlay: the loaded file plus the keys changed in the panel"
    filepath: StringProperty(subtype="FILE_PATH")
    filter_glob: StringProperty(default="*.json", options={"HIDDEN"})
    save_as: BoolProperty(default=False, options={"HIDDEN"})

    def invoke(self, context, event):
        if self.save_as or not STATE["overlay_path"]:
            self.filepath = STATE["overlay_path"] or "config.json"
            context.window_manager.fileselect_add(self)
            return {"RUNNING_MODAL"}
        return self.execute(context)

    def execute(self, context):
        try:
            path, n = save(self.filepath if (self.save_as or not STATE["overlay_path"]) else None)
        except Exception as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        self.report({"INFO"}, f"saved {path} ({n} changed key(s))")
        return {"FINISHED"}


class DTE_OT_check(bpy.types.Operator):
    bl_idname = "dte.check"
    bl_label = "Check"
    bl_description = "Schema errors and lint warnings for the config as edited (same as dte check)"

    def execute(self, context):
        try:
            STATE["findings"] = dte().lint.run(current_merged())
        except Exception as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        n = sum(f["level"] == "ERROR" for f in STATE["findings"])
        self.report({"ERROR" if n else "INFO"}, f"{n} error(s)")
        return {"FINISHED"}


class DTE_OT_preview(bpy.types.Operator):
    bl_idname = "dte.preview"
    bl_label = "Numbers"
    bl_description = "Frames, eclipse cut, images, range and target size (same as dte preview)"

    def execute(self, context):
        try:
            d = dte()
            s = d.preview.summarize(current_merged().config)
            STATE["summary"] = d.preview.format_summary(s).splitlines()
        except Exception as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        return {"FINISHED"}


def _saved_or_report(op):
    if edits():
        op.report({"ERROR"}, "unsaved edits; save the config first so the run matches the file")
        return False
    if not STATE["overlay_path"]:
        op.report({"ERROR"}, "save the config to a file first")
        return False
    return True


class DTE_OT_scene(bpy.types.Operator):
    bl_idname = "dte.scene"
    bl_label = "Build scene"
    bl_description = ("Build the keyframed scene in a background Blender (as dte scene) and append it here as "
                      f"'{PREVIEW_SCENE}'; nothing is rendered")

    def execute(self, context):
        wm = context.window_manager
        try:
            if not _saved_or_report(self):
                return {"CANCELLED"}
            if lint_errors(current_merged()):
                self.report({"ERROR"}, "the config has errors; run Check")
                return {"CANCELLED"}
            out = work_dir() / "scene.blend"
            cmd = dte().launch.scene_command(STATE["overlay_path"], out, wm.dte_scene_frames or None,
                                             bpy.app.binary_path)
            start_job("Build scene", cmd, work_dir() / "scene.log", lambda: append_scene(out))
        except Exception as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        return {"FINISHED"}


class DTE_OT_still(bpy.types.Operator):
    bl_idname = "dte.still"
    bl_label = "Render still"
    bl_description = "Render one chaser frame at reduced resolution in a background Blender (as dte still)"

    def execute(self, context):
        wm = context.window_manager
        try:
            if not _saved_or_report(self):
                return {"CANCELLED"}
            if lint_errors(current_merged()):
                self.report({"ERROR"}, "the config has errors; run Check")
                return {"CANCELLED"}
            out = work_dir() / "still"
            cmd, name = dte().launch.still_command(STATE["overlay_path"], wm.dte_still_frame, out,
                                                   wm.dte_still_scale, wm.dte_still_monitoring, bpy.app.binary_path)

            def done():
                img, _ = dte().launch.find_still(out, name)
                if img is None:
                    raise RuntimeError(f"no {name} written; the frame may fall in an eclipse cut")
                show_image(img)
            start_job("Render still", cmd, work_dir() / "still.log", done)
        except Exception as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        return {"FINISHED"}


class DTE_OT_render(bpy.types.Operator):
    bl_idname = "dte.render"
    bl_label = "Render run"
    bl_description = "Run the full render in a background Blender on this machine (as dte render)"

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, context):
        try:
            if not _saved_or_report(self):
                return {"CANCELLED"}
            if lint_errors(current_merged()):
                self.report({"ERROR"}, "the config has errors; run Check")
                return {"CANCELLED"}
            cmd = dte().launch.blender_command(STATE["overlay_path"], bpy.app.binary_path)
            start_job("Render run", cmd, Path(STATE["overlay_path"]).parent / "dte_render.log")
        except Exception as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        return {"FINISHED"}


class DTE_OT_sbatch(bpy.types.Operator):
    bl_idname = "dte.sbatch"
    bl_label = "Write sbatch"
    bl_description = "Write an sbatch file for the same render (as dte sbatch)"

    def execute(self, context):
        wm = context.window_manager
        try:
            if not _saved_or_report(self):
                return {"CANCELLED"}
            if lint_errors(current_merged()):
                self.report({"ERROR"}, "the config has errors; run Check")
                return {"CANCELLED"}
            if not wm.dte_sb_partition or not wm.dte_sb_time:
                self.report({"ERROR"}, "set a partition and a time limit")
                return {"CANCELLED"}
            text = dte().launch.sbatch_script(STATE["overlay_path"], wm.dte_sb_partition, wm.dte_sb_time,
                                              wm.dte_sb_mem, wm.dte_sb_cpus)
            out = Path(STATE["overlay_path"]).parent / "dte_render.sbatch"
            out.write_text(text)
        except Exception as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        self.report({"INFO"}, f"wrote {out}; submit with: sbatch {out}")
        return {"FINISHED"}


class DTE_OT_cancel(bpy.types.Operator):
    bl_idname = "dte.cancel"
    bl_label = "Stop"
    bl_description = "Stop this background job"
    name: StringProperty()

    def execute(self, context):
        j = STATE["jobs"].get(self.name)
        if j and j["proc"].poll() is None:
            j["proc"].terminate()
        return {"FINISHED"}


class DTE_OT_reload(bpy.types.Operator):
    bl_idname = "dte.reload"
    bl_label = "Reload schema"
    bl_description = "Rebuild the panel from the repository's schema"

    def execute(self, context):
        _safe_build()
        return {"FINISHED"}


class DTE_PT_main(bpy.types.Panel):
    bl_idname = "DTE_PT_main"
    bl_label = "DTE"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "DTE"

    def draw(self, context):
        lay = self.layout
        wm = context.window_manager
        if CLASSES["fields"] is None:
            lay.label(text="Set the DTE repository in the add-on preferences", icon="ERROR")
            lay.operator("dte.reload")
            for n in STATE["notes"]:
                lay.label(text=n)
            return
        col = lay.column(align=True)
        col.label(text=Path(STATE["overlay_path"]).name if STATE["overlay_path"] else "Unsaved config",
                  icon="FILE")
        row = col.row(align=True)
        row.operator("dte.load", text="Open", icon="FILEBROWSER")
        row.operator_menu_enum("dte.new", "kind", text="New")
        row.operator("dte.save", text="Save", icon="FILE_TICK").save_as = False
        row.operator("dte.save", text="Save as").save_as = True
        n = len(edits())
        if n:
            col.label(text=f"{n} unsaved change(s)", icon="INFO")
        row = lay.row(align=True)
        row.operator("dte.check", icon="CHECKMARK")
        row.operator("dte.preview", icon="TIME")
        lay.prop(wm, "dte_show_advanced")
        for note in STATE["notes"]:
            lay.label(text=note, icon="ERROR")
        if STATE["findings"]:
            box = lay.box()
            icons = {"ERROR": "CANCEL", "WARN": "ERROR", "INFO": "INFO"}
            for f in STATE["findings"]:
                box.label(text=f"[{f['rule']}] {f['message']}", icon=icons.get(f["level"], "DOT"))
        if STATE["summary"]:
            box = lay.box()
            for line in STATE["summary"]:
                box.label(text=line)


class DTEGroupPanel(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "DTE"
    dte_group = ""

    def draw(self, context):
        wm = context.window_manager
        fields = wm.dte_fields
        col = self.layout.column()
        shown = 0
        for s in STATE["specs"]:
            if s["group"] != self.dte_group or not visible(s, fields, wm.dte_show_advanced):
                continue
            shown += 1
            if s["nullable"]:
                row = col.row(align=True)
                row.prop(fields, s["id"] + "__set", text="")
                sub = row.row(align=True)
                sub.enabled = getattr(fields, s["id"] + "__set")
                sub.prop(fields, s["id"])
            else:
                col.prop(fields, s["id"])
        if not shown:
            col.label(text="Nothing here for this pattern; see advanced")


class DTE_PT_run(bpy.types.Panel):
    bl_idname = "DTE_PT_run"
    bl_label = "Preview and launch"
    bl_parent_id = "DTE_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "DTE"
    bl_order = 1

    @classmethod
    def poll(cls, context):
        return CLASSES["fields"] is not None

    def draw(self, context):
        wm = context.window_manager
        lay = self.layout
        box = lay.box()
        box.prop(wm, "dte_scene_frames")
        box.operator("dte.scene", icon="SCENE_DATA")
        box = lay.box()
        row = box.row(align=True)
        row.prop(wm, "dte_still_frame")
        row.prop(wm, "dte_still_scale")
        box.prop(wm, "dte_still_monitoring")
        box.operator("dte.still", icon="RENDER_STILL")
        box = lay.box()
        box.operator("dte.render", icon="RENDER_ANIMATION")
        col = box.column(align=True)
        col.prop(wm, "dte_sb_partition")
        col.prop(wm, "dte_sb_time")
        row = col.row(align=True)
        row.prop(wm, "dte_sb_mem")
        row.prop(wm, "dte_sb_cpus")
        box.operator("dte.sbatch", icon="CONSOLE")
        for name, j in STATE["jobs"].items():
            jb = lay.box()
            end = j.get("end") or time.time()
            mins = (end - j["start"]) / 60
            if j["rc"] is None:
                head = f"{name}: running, {mins:.1f} min"
            elif j["rc"] == 0 and not j["error"]:
                head = f"{name}: done in {mins:.1f} min"
            else:
                head = f"{name}: failed (exit {j['rc']})"
            row = jb.row()
            row.label(text=head, icon="SORTTIME" if j["rc"] is None else
                      ("CHECKMARK" if j["rc"] == 0 and not j["error"] else "CANCEL"))
            if j["rc"] is None:
                row.operator("dte.cancel", text="", icon="X").name = name
            if j["error"]:
                jb.label(text=j["error"])
            for line in log_tail(j["log_path"], 1):
                jb.label(text=line[:120])
            jb.label(text=f"log: {j['log_path']}")


STATIC = (DTE_AP_prefs, DTE_OT_load, DTE_OT_new, DTE_OT_save, DTE_OT_check, DTE_OT_preview, DTE_OT_scene,
          DTE_OT_still, DTE_OT_render, DTE_OT_sbatch, DTE_OT_cancel, DTE_OT_reload, DTE_PT_main, DTE_PT_run)

WM_PROPS = {
    "dte_overlay_path": StringProperty(name="Config"),
    "dte_show_advanced": BoolProperty(name="Show advanced settings", default=False),
    "dte_scene_frames": IntProperty(name="Frames to keyframe", description="0 keyframes every frame", default=0,
                                    min=0),
    "dte_still_frame": IntProperty(name="Frame", default=0, min=0),
    "dte_still_scale": FloatProperty(name="Scale", description="Fraction of the configured resolution",
                                     default=0.5, min=0.05, max=1.0),
    "dte_still_monitoring": BoolProperty(name="Also render the monitoring cameras", default=False),
    "dte_sb_partition": StringProperty(name="Partition"),
    "dte_sb_time": StringProperty(name="Time limit", description="Set it well above the expected runtime",
                                  default="12:00:00"),
    "dte_sb_mem": StringProperty(name="Memory", default="8G"),
    "dte_sb_cpus": IntProperty(name="CPUs", default=8, min=1),
}


def register():
    for c in STATIC:
        bpy.utils.register_class(c)
    for k, v in WM_PROPS.items():
        setattr(bpy.types.WindowManager, k, v)
    if repo_root() is not None:
        try:
            build_fields()
        except Exception as e:
            STATE["notes"] = [f"could not read the DTE schema: {e}"]
            return
        bpy.app.timers.register(_initial_load, first_interval=0.1)


def _initial_load():
    try:
        load(None)
    except Exception as e:
        STATE["notes"] = [f"could not load the repo config: {e}"]
    return None


def unregister():
    for j in STATE["jobs"].values():
        if j["proc"].poll() is None:
            j["proc"].terminate()
    if bpy.app.timers.is_registered(poll_jobs):
        bpy.app.timers.unregister(poll_jobs)
    unregister_fields()
    for k in WM_PROPS:
        delattr(bpy.types.WindowManager, k)
    for c in reversed(STATIC):
        bpy.utils.unregister_class(c)


if __name__ == "__main__":
    register()
