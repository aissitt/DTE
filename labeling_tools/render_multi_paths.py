# Run inside Blender:
#   blender -b <blend> --python render_multi_paths.py -- --out ... --paths orbit(...) ... --depth png16
import bpy, os, sys, json, argparse, re
from math import radians
from mathutils import Vector
from pathlib import Path

# ------------------ CLI ------------------
def parse_args():
    argv = sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description="Render camera paths: RGB + Mask (+ optional Depth)")
    ap.add_argument("--out", default="images", help="Root output folder")
    ap.add_argument("--sat", default="", help="Satellite name for folder prefix; if empty, derived from .blend name")
    ap.add_argument("--res", type=int, nargs=2, default=[640, 640], help="Resolution (W H)")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--seconds", type=float, default=8.0, help="Duration per path (seconds)")
    ap.add_argument("--engine", default="", help="BLENDER_EEVEE_NEXT/BLENDER_EEVEE/CYCLES (hint)")
    ap.add_argument("--persp", action="store_true", help="Use perspective cam (default: orthographic)")
    ap.add_argument("--labels", default="", help="labels.json (HEX -> {name,...} or HEX->name) for mask colors")
    ap.add_argument("--components", default="Components", help="Components collection name")
    ap.add_argument("--satellite", default="Satellite", help="(optional) Satellite collection name")
    ap.add_argument("--encode", action="store_true", help="Encode MP4s after PNGs per path")
    ap.add_argument("--paths", nargs="+", default=["orbit(deg=360,el=20)"], help="Path presets with optional params")
    ap.add_argument("--az", type=float, default=45.0, help="Default azimuth (deg)")
    ap.add_argument("--el", type=float, default=20.0, help="Default elevation (deg)")
    ap.add_argument("--dist", type=float, default=2.0, help="Default distance factor (relative to bbox size)")
    ap.add_argument("--depth", default="none", choices=["none","exr","png16","rgba"],
                    help="Depth output: none | exr(float32) | png16(16-bit) | rgba(PNG alpha carries normalized depth)")
    return ap.parse_args(argv)

# ------------------ basics ------------------
def set_engine_and_res(w,h,eng_hint=""):
    scn=bpy.context.scene
    avail=[e.identifier for e in bpy.types.RenderSettings.bl_rna.properties['engine'].enum_items]
    for e in ([eng_hint] if eng_hint else [])+["BLENDER_EEVEE_NEXT","BLENDER_EEVEE","CYCLES"]:
        if e in avail:
            scn.render.engine=e; break
    scn.render.resolution_x=w; scn.render.resolution_y=h; scn.render.resolution_percentage=100
    scn.display_settings.display_device='sRGB'
    scn.view_settings.view_transform='Standard'
    scn.render.use_persistent_data=False
    scn.render.use_compositing=True

def set_rgb_quality():
    scn=bpy.context.scene
    ee=getattr(scn, "eevee", None)
    scn.view_settings.view_transform='Filmic'
    scn.view_settings.look='None'; scn.view_settings.exposure=0.0; scn.view_settings.gamma=1.0
    scn.render.dither_intensity=0.0
    scn.render.use_motion_blur=False
    if ee:
        for a,v in [
            ("use_taa", True),
            ("use_taa_reprojection", False),  # avoid ghosting on moving cam
            ("render_samples", 64),
            ("taa_render_samples", 64),
            ("use_ssr", False),
            ("use_bloom", True),
            ("use_gtao", True),
            ("use_volumetric", False),
            ("use_high_quality_normals", True),
        ]:
            if hasattr(ee,a): setattr(ee,a,v)
    bpy.context.view_layer.update()

def set_mask_quality():
    scn=bpy.context.scene
    ee=getattr(scn, "eevee", None)
    scn.view_settings.view_transform='Raw'
    scn.view_settings.look='None'; scn.view_settings.exposure=0.0; scn.view_settings.gamma=1.0
    scn.render.dither_intensity=0.0
    scn.render.use_motion_blur=False
    if ee:
        for a,v in [
            ("use_taa", False),
            ("use_taa_reprojection", False),
            ("render_samples", 1),
            ("taa_render_samples", 1),
            ("use_ssr", False),
            ("use_bloom", False),
            ("use_gtao", False),
            ("use_volumetric", False),
        ]:
            if hasattr(ee,a): setattr(ee,a,v)
    bpy.context.view_layer.update()

def hard_reset_renderer():
    scn=bpy.context.scene
    current=scn.render.engine
    alt='BLENDER_WORKBENCH' if current!='BLENDER_WORKBENCH' else 'BLENDER_EEVEE_NEXT'
    scn.render.engine=alt; bpy.context.view_layer.update()
    scn.render.engine=current; bpy.context.view_layer.update()
    for img in bpy.data.images:
        try:
            if img.source=='FILE' and img.packed_file is None:
                img.reload()
        except: pass
    scn.frame_set(scn.frame_start)
    bpy.context.view_layer.update()

def ensure_world_black():
    scn=bpy.context.scene
    if scn.world is None: scn.world=bpy.data.worlds.new("World")
    try:
        scn.world.use_nodes=True
        nt=scn.world.node_tree
        for n in list(nt.nodes): nt.nodes.remove(n)
        bg=nt.nodes.new("ShaderNodeBackground"); out=nt.nodes.new("ShaderNodeOutputWorld")
        nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
        bg.inputs[0].default_value=(0,0,0,1); bg.inputs[1].default_value=0.0
    except:
        scn.world.use_nodes=False; scn.world.color=(0,0,0)

def add_key_fill(parent_to=None):
    scn=bpy.context.scene
    for nm in ("KeySun","FillArea"):
        o=bpy.data.objects.get(nm)
        if o and o.type=="LIGHT": bpy.data.objects.remove(o, do_unlink=True)
    sun=bpy.data.objects.new("KeySun", bpy.data.lights.new("KeySun",'SUN')); sun.data.energy=12.0
    fill=bpy.data.objects.new("FillArea", bpy.data.lights.new("FillArea",'AREA')); fill.data.energy=250.0; fill.data.size=3.0
    scn.collection.objects.link(sun); scn.collection.objects.link(fill)
    if parent_to:
        sun.parent=parent_to; sun.matrix_parent_inverse=parent_to.matrix_world.inverted(); sun.location=(0,0,3)
        fill.parent=parent_to; fill.matrix_parent_inverse=parent_to.matrix_world.inverted(); fill.location=(2.5,-1.5,1.5)
    return sun, fill

def force_link(coll):
    root=bpy.context.scene.collection
    if coll and coll.name not in [c.name for c in root.children]:
        root.children.link(coll)

def ensure_in_viewlayer(coll):
    if not coll: return
    vl=bpy.context.view_layer
    def walk(lc):
        if lc.collection==coll:
            lc.exclude=False
            try: lc.holdout=False; lc.indirect_only=False
            except: pass
            return True
        for ch in lc.children:
            if walk(ch):
                lc.exclude=False
                try: lc.holdout=False; lc.indirect_only=False
                except: pass
                return True
        return False
    walk(vl.layer_collection)

def unhide(obj):
    while obj:
        if hasattr(obj,"hide_viewport"): obj.hide_viewport=False
        if hasattr(obj,"hide_render"):   obj.hide_render=False
        obj=obj.parent

def collect_meshes(coll):
    if not coll: return []
    return [o for o in coll.all_objects if o.type=='MESH' and getattr(o.data,'polygons',None) and len(o.data.polygons)>0]

def bounds(objs):
    mi=Vector(( 1e9, 1e9, 1e9)); ma=Vector((-1e9,-1e9,-1e9))
    for o in objs:
        for v in o.bound_box:
            w=o.matrix_world @ Vector(v)
            mi.x=min(mi.x,w.x); mi.y=min(mi.y,w.y); mi.z=min(mi.z,w.z)
            ma.x=max(ma.x,w.x); ma.y=max(ma.y,w.y); ma.z=max(ma.z,w.z)
    center=(mi+ma)*0.5; size=max(ma-mi)
    return center, size

# ------------------ camera rig ------------------
def build_camera_rig(center, size, base_az, base_el, dist_factor, perspective=False):
    scn=bpy.context.scene
    yaw = bpy.data.objects.get("RigYaw") or bpy.data.objects.new("RigYaw", None)
    pitch = bpy.data.objects.get("RigPitch") or bpy.data.objects.new("RigPitch", None)
    target = bpy.data.objects.get("RigTarget") or bpy.data.objects.new("RigTarget", None)
    for o in (yaw, pitch, target):
        if o.name not in scn.collection.objects:
            scn.collection.objects.link(o)
        o.location = center
    pitch.parent = yaw
    target.parent = None
    cam = bpy.data.objects.get("Camera")
    if not cam:
        cam=bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
        scn.collection.objects.link(cam)
    scn.camera = cam
    cam.parent = pitch
    R = max(1.0, size*dist_factor)
    cam.matrix_parent_inverse = pitch.matrix_world.inverted()
    cam.location = Vector((0.0, -R, 0.0))
    cam.rotation_euler = (0.0, 0.0, 0.0)
    for c in list(cam.constraints): cam.constraints.remove(c)
    ct = cam.constraints.new('DAMPED_TRACK'); ct.target = target; ct.track_axis = 'TRACK_NEGATIVE_Z'
    cam.data.type='PERSP' if perspective else 'ORTHO'
    if perspective:
        cam.data.lens=45.0; cam.data.sensor_fit='AUTO'
    else:
        cam.data.ortho_scale = max(1.0, size*1.3)
    cam.data.clip_start=0.001; cam.data.clip_end=1_000_000.0
    yaw.rotation_euler = (0.0, 0.0, radians(base_az))
    pitch.rotation_euler = (radians(base_el), 0.0, 0.0)
    return cam, yaw, pitch, target

def clear_anim(obj):
    if obj and obj.animation_data:
        obj.animation_data_clear()

def anim_yaw(yaw, frames, az0, az1):
    clear_anim(yaw)
    yaw.rotation_euler=(0,0,radians(az0)); yaw.keyframe_insert("rotation_euler", index=2, frame=1)
    yaw.rotation_euler=(0,0,radians(az1)); yaw.keyframe_insert("rotation_euler", index=2, frame=frames)
    for fcu in yaw.animation_data.action.fcurves:
        for kp in fcu.keyframe_points: kp.interpolation='LINEAR'

def anim_pitch(pitch, frames, el0, el1):
    clear_anim(pitch)
    pitch.rotation_euler=(radians(el0),0,0); pitch.keyframe_insert("rotation_euler", index=0, frame=1)
    pitch.rotation_euler=(radians(el1),0,0); pitch.keyframe_insert("rotation_euler", index=0, frame=frames)
    for fcu in pitch.animation_data.action.fcurves:
        for kp in fcu.keyframe_points: kp.interpolation='LINEAR'

def anim_orbit(yaw, frames, start_az, deg):
    anim_yaw(yaw, frames, start_az, start_az+deg)

def anim_spiral(yaw, pitch, frames, az0, deg, el0, el1):
    anim_yaw(yaw, frames, az0, az0+deg)
    anim_pitch(pitch, frames, el0, el1)

def anim_dolly(cam, frames, R0, R1):
    clear_anim(cam)
    cam.location = Vector((0, -R0, 0)); cam.keyframe_insert("location", frame=1)
    cam.location = Vector((0, -R1, 0)); cam.keyframe_insert("location", frame=frames)
    for fcu in cam.animation_data.action.fcurves:
        for kp in fcu.keyframe_points: kp.interpolation='LINEAR'

# ------------------ materials for mask ------------------
def hex_to_rgb01(hx):
    hx=hx.strip().lstrip("#")
    return (int(hx[0:2],16)/255.0, int(hx[2:4],16)/255.0, int(hx[4:6],16)/255.0)

def make_emission_material(name, rgb01):
    m=bpy.data.materials.new(name); m.use_nodes=True
    nt=m.node_tree
    for n in list(nt.nodes): nt.nodes.remove(n)
    e=nt.nodes.new("ShaderNodeEmission"); e.inputs["Color"].default_value=(rgb01[0],rgb01[1],rgb01[2],1.0); e.inputs["Strength"].default_value=1.0
    out=nt.nodes.new("ShaderNodeOutputMaterial"); nt.links.new(e.outputs["Emission"], out.inputs["Surface"])
    return m

def apply_mask_mats(objs, labels_map=None):
    stash={}
    if labels_map:
        hexes=list(labels_map.keys())
        name_by_hex={}
        for hx, meta in labels_map.items():
            nm = meta.get("name") if isinstance(meta, dict) else str(meta)
            name_by_hex[hx]=nm
        used=set()
        for hx,nm in name_by_hex.items():
            o=bpy.data.objects.get(nm)
            if o and o.type=='MESH':
                used.add(o)
                stash[o.name]=[slot for slot in o.data.materials]
                mm=make_emission_material(f"__MASK_{o.name}", hex_to_rgb01(hx))
                o.data.materials.clear(); o.data.materials.append(mm)
        rem_hex=[hx for hx in hexes if bpy.data.objects.get(name_by_hex[hx]) is None]
        rem_objs=[o for o in objs if o not in used]
        for hx,o in zip(rem_hex, rem_objs):
            stash[o.name]=[slot for slot in o.data.materials]
            mm=make_emission_material(f"__MASK_{o.name}", hex_to_rgb01(hx))
            o.data.materials.clear(); o.data.materials.append(mm)
    else:
        for o in objs:
            stash[o.name]=[slot for slot in o.data.materials]
            mm=make_emission_material(f"__MASK_{o.name}", (1,0,0))
            o.data.materials.clear(); o.data.materials.append(mm)
    return stash

def restore_mats(stash):
    for oname, mats in stash.items():
        o=bpy.data.objects.get(oname)
        if not o or o.type!='MESH': continue
        o.data.materials.clear()
        for m in mats:
            if m: o.data.materials.append(m)

# ------------------ naming helpers ------------------
ORDER = {
    "orbit":       ["deg","el","az","dist"],
    "spiral":      ["deg","el0","el1","az","dist"],
    "yaw_sweep":   ["az0","az1","el","dist"],
    "pitch_sweep": ["el0","el1","az","dist"],
    "dolly":       ["deg","az","el","dist0","dist1"],
}
def fmt_num(v):
    if isinstance(v, (int,)) or (isinstance(v, float) and abs(v - int(v)) < 1e-9):
        return str(int(round(v)))
    return f"{v:.3f}".rstrip("0").rstrip(".")

def build_path_tag(sat, name, params, defaults):
    keys = ORDER.get(name.lower(), sorted(params.keys()))
    parts = [sat, name]
    for k in keys:
        if k in params: parts.append(f"{k}{fmt_num(params[k])}")
        elif k in defaults: parts.append(f"{k}{fmt_num(defaults[k])}")
    return "_".join(parts)

def parse_preset_token(tok: str):
    m=re.match(r"^([A-Za-z_]\w*)\s*(?:\(\s*(.*?)\s*\))?$", tok)
    if not m: return tok.strip(), {}
    name, args = m.group(1), m.group(2)
    params={}
    if args:
        for kv in args.split(","):
            kv=kv.strip()
            if not kv: continue
            if "=" in kv:
                k,v=[t.strip() for t in kv.split("=",1)]
                try: params[k]=float(v)
                except: params[k]=v
    return name, params

def derive_sat_from_blend():
    stem = Path(bpy.data.filepath).stem
    sat = re.sub(r"^(sat_setup(_components)?_)?", "", stem)
    return sat or "SAT"

# ------------------ Depth (Compositor) ------------------
def ensure_z_pass_on():
    vl = bpy.context.view_layer
    try: vl.use_pass_z = True
    except: pass

def clear_depth_nodes(nt):
    for nm in ("__DEPTH_FILE__","__RGBD_FILE__","__MAPR__","__RL__","__SETA__","__MUL__"):
        n = nt.nodes.get(nm)
        if n: nt.nodes.remove(n)

def setup_depth_nodes_raw(depth_dir):
    """Prepass compositor: write raw masked depth (Z*Alpha, no normalization) as EXR to depth_dir/depth_####.exr."""
    scn=bpy.context.scene; scn.use_nodes=True
    nt=scn.node_tree; clear_depth_nodes(nt)

    n_rl = nt.nodes.new("CompositorNodeRLayers"); n_rl.name="__RL__"; n_rl.location=(-400, 100)
    # multiply Z by Alpha to zero the background
    n_mul = nt.nodes.new("CompositorNodeMath"); n_mul.name="__MUL__"; n_mul.operation='MULTIPLY'; n_mul.location=(-100, 100)

    # depth socket is "Depth" in newer Blender, "Z" in older
    if "Depth" in n_rl.outputs:
        nt.links.new(n_rl.outputs["Depth"], n_mul.inputs[0])
    else:
        nt.links.new(n_rl.outputs["Z"],     n_mul.inputs[0])
    nt.links.new(n_rl.outputs["Alpha"], n_mul.inputs[1])

    n_out = nt.nodes.new("CompositorNodeOutputFile"); n_out.name="__DEPTH_FILE__"
    n_out.base_path = depth_dir
    n_out.file_slots[0].path = "depth_"
    n_out.location = (160, 160)
    n_out.format.file_format='OPEN_EXR'
    n_out.format.color_mode='BW'
    n_out.format.color_depth='32'

    nt.links.new(n_mul.outputs[0], n_out.inputs[0])

def setup_depth_nodes_normalized(depth_dir, rgbd_dir=None, mode="exr", zmin=0.1, zmax=1000.0):
    """Final depth compositor: map [zmin,zmax] -> [0,1], clamp, mask out background.

    EXR/PNG16 write (DepthNorm*Alpha) to depth_dir/depth_####.ext; RGBA writes the
    image with alpha=DepthNorm to rgbd_dir/rgbd_####.png.
    """
    scn=bpy.context.scene; scn.use_nodes=True
    nt=scn.node_tree; clear_depth_nodes(nt)

    n_rl = nt.nodes.new("CompositorNodeRLayers"); n_rl.name="__RL__"; n_rl.location=(-500, 100)

    n_map = nt.nodes.new("CompositorNodeMapRange"); n_map.name="__MAPR__"; n_map.use_clamp=True; n_map.location=(-220, 100)
    n_map.inputs['From Min'].default_value = float(zmin)
    n_map.inputs['From Max'].default_value = float(zmax)
    n_map.inputs['To Min'].default_value   = 0.0
    n_map.inputs['To Max'].default_value   = 1.0

    if "Depth" in n_rl.outputs:
        src = n_rl.outputs["Depth"]
    else:
        src = n_rl.outputs["Z"]
    nt.links.new(src, n_map.inputs[0])

    # mask background via Alpha
    n_mul = nt.nodes.new("CompositorNodeMath"); n_mul.name="__MUL__"; n_mul.operation='MULTIPLY'; n_mul.location=(40, 100)
    nt.links.new(n_map.outputs[0], n_mul.inputs[0])
    nt.links.new(n_rl.outputs["Alpha"], n_mul.inputs[1])

    # depth file output
    n_out = nt.nodes.new("CompositorNodeOutputFile"); n_out.name="__DEPTH_FILE__"
    n_out.base_path = depth_dir
    n_out.file_slots[0].path = "depth_"
    n_out.location = (300, 160)
    if mode == "exr":
        n_out.format.file_format='OPEN_EXR'; n_out.format.color_mode='BW'; n_out.format.color_depth='32'
    elif mode == "png16":
        n_out.format.file_format='PNG'; n_out.format.color_mode='BW'; n_out.format.color_depth='16'
    else:
        n_out.mute = True
    nt.links.new(n_mul.outputs[0], n_out.inputs[0])

    # optional RGBD output (image with alpha=DepthNorm)
    if mode=="rgba" and rgbd_dir:
        n_seta = nt.nodes.new("CompositorNodeSetAlpha"); n_seta.name="__SETA__"; n_seta.location=(300, -60)
        nt.links.new(n_rl.outputs["Image"], n_seta.inputs["Image"])
        nt.links.new(n_map.outputs[0],      n_seta.inputs["Alpha"])

        n_f_rgbd = nt.nodes.new("CompositorNodeOutputFile"); n_f_rgbd.name="__RGBD_FILE__"
        n_f_rgbd.base_path = rgbd_dir
        n_f_rgbd.file_slots[0].path = "rgbd_"
        n_f_rgbd.location = (560, -60)
        n_f_rgbd.format.file_format='PNG'
        n_f_rgbd.format.color_mode  ='RGBA'
        n_f_rgbd.format.color_depth ='16'
        nt.links.new(n_seta.outputs["Image"], n_f_rgbd.inputs[0])

# Global min/max from EXR prepass (masked)
def compute_global_minmax_from_exr(dir_path):
    import numpy as np
    exrs = sorted(Path(dir_path).glob("depth_*.exr"))
    if not exrs: return None, None
    gmin = float("inf"); gmax = 0.0
    for fp in exrs:
        img = bpy.data.images.load(str(fp), check_existing=True)
        try:
            arr = list(img.pixels)
            ch  = getattr(img, "channels", 1)
            if ch > 1:
                arr = arr[0::ch]  # take first channel
            a = np.asarray(arr, dtype=np.float32)
            m = a > 1e-12
            if m.any():
                vmin = float(a[m].min()); vmax = float(a[m].max())
                if vmin < gmin: gmin = vmin
                if vmax > gmax: gmax = vmax
        finally:
            bpy.data.images.remove(img)
    if gmin == float("inf"): return None, None
    return gmin, gmax

# ------------------ Encoding helper ------------------
def encode_sequence_to_mp4(img_dir, prefix, out_mp4, fps, w, h):
    files=sorted([f for f in os.listdir(img_dir) if (f.startswith(prefix) and (f.endswith(".png") or f.endswith(".exr")))])
    if not files:
        print(f"[Encode] No frames for {prefix} in {img_dir}"); return
    scn=bpy.data.scenes.new("ENC_"+os.path.basename(img_dir))
    scn.render.engine='BLENDER_WORKBENCH'
    scn.view_settings.view_transform='Standard'
    scn.render.resolution_x=w; scn.render.resolution_y=h; scn.render.resolution_percentage=100
    scn.render.fps=fps; scn.frame_start=1; scn.frame_end=len(files)
    scn.render.image_settings.file_format='FFMPEG'; scn.render.image_settings.color_mode='RGB'
    scn.render.ffmpeg.format='MPEG4'; scn.render.ffmpeg.codec='H264'
    scn.render.ffmpeg.constant_rate_factor='MEDIUM'; scn.render.ffmpeg.gopsize=fps*2
    scn.render.ffmpeg.max_b_frames=2; scn.render.ffmpeg.use_max_b_frames=True
    scn.render.ffmpeg.audio_codec='NONE'; scn.render.filepath=out_mp4
    scn.sequence_editor_create()
    first = os.path.join(img_dir, files[0])
    seq=scn.sequence_editor.sequences.new_image("imgs", first, 1, 1)
    for f in files[1:]:
        seq.elements.append(os.path.join(img_dir, f))
    prev=bpy.context.window.scene if bpy.context.window else None
    if bpy.context.window: bpy.context.window.scene=scn
    try: bpy.ops.render.render(animation=True)
    finally:
        if bpy.context.window and prev: bpy.context.window.scene=prev
    print(f"[Encode] {out_mp4}")

# ------------------ main ------------------
def main():
    a=parse_args()
    scn=bpy.context.scene
    os.makedirs(a.out, exist_ok=True)

    sat = a.sat.strip() or derive_sat_from_blend()
    set_engine_and_res(a.res[0], a.res[1], a.engine)
    ensure_world_black()

    comps=bpy.data.collections.get(a.components)
    sat_coll=bpy.data.collections.get(a.satellite)
    if not comps: raise SystemExit(f"Missing '{a.components}' collection.")
    force_link(comps); ensure_in_viewlayer(comps)
    if sat_coll: force_link(sat_coll); ensure_in_viewlayer(sat_coll)

    comp_meshes=collect_meshes(comps); comp_meshes.sort(key=lambda o:o.name)
    sat_meshes=collect_meshes(sat_coll) if sat_coll else []
    for o in comp_meshes+sat_meshes: unhide(o)
    if not (comp_meshes or sat_meshes):
        raise SystemExit("No visible mesh geometry found.")

    # bounds + cam + lights
    center, size = bounds(comp_meshes + sat_meshes)
    cam, yaw, pitch, target = build_camera_rig(center, size, a.az, a.el, a.dist, perspective=a.persp)
    add_key_fill(parent_to=cam)

    # labels map: HEX -> dict/name
    labels_map=None
    if a.labels and os.path.exists(a.labels):
        labels_map={k.replace("#","").upper(): v for k,v in json.load(open(a.labels)).items()}
        print(f"[Labels] Loaded {len(labels_map)} entries")

    frames=max(1, int(round(a.seconds * a.fps)))
    scn.render.fps=a.fps
    scn.frame_start=1; scn.frame_end=frames

    for token in a.paths:
        name, p = parse_preset_token(token)
        pname=name.lower()

        # params, falling back to CLI defaults
        deg   = float(p.get("deg", 360.0))
        az    = float(p.get("az",  a.az))
        el    = float(p.get("el",  a.el))
        dist  = float(p.get("dist", a.dist))
        el0   = float(p.get("el0", el))
        el1   = float(p.get("el1", el + 40.0))
        az0   = float(p.get("az0", az - 90.0))
        az1   = float(p.get("az1", az + 90.0))
        dist0 = float(p.get("dist0", a.dist))
        dist1 = float(p.get("dist1", a.dist*1.5))

        # rebuild base pose per path
        cam, yaw, pitch, target = build_camera_rig(center, size, az, el, dist, perspective=a.persp)

        # output folders
        defaults_for_name = {"deg":deg,"az":az,"el":el,"dist":dist,
                             "el0":el0,"el1":el1,"az0":az0,"az1":az1,
                             "dist0":dist0,"dist1":dist1}
        tag = build_path_tag(sat, name, p, defaults_for_name)
        path_dir = os.path.join(a.out, tag)
        rgb_dir  = os.path.join(path_dir, "rgb")
        msk_dir  = os.path.join(path_dir, "mask_color")
        os.makedirs(rgb_dir, exist_ok=True)
        os.makedirs(msk_dir, exist_ok=True)
        print(f"[Path] {token} -> {path_dir}")

        # RGB pass shows the whole sat, components hidden
        if sat_meshes:
            for o in sat_meshes:   o.hide_render=False
            for o in comp_meshes:  o.hide_render=True
        else:
            for o in comp_meshes:  o.hide_render=False

        # animate by preset
        if pname=="orbit":
            anim_orbit(yaw, frames, az, deg)
        elif pname=="spiral":
            anim_spiral(yaw, pitch, frames, az, deg, el0, el1)
        elif pname in ("yaw","yaw_sweep"):
            anim_yaw(yaw, frames, az0, az1)
        elif pname in ("pitch","pitch_sweep"):
            anim_pitch(pitch, frames, el0, el1)
        elif pname=="dolly":
            anim_orbit(yaw, frames, az, deg)
            R0 = max(1.0, size*dist0); R1 = max(1.0, size*dist1)
            anim_dolly(cam, frames, R0, R1)
        else:
            print(f"[WARN] Unknown preset '{name}', skipping.")
            continue

        # --------- DEPTH PREPASS (raw masked EXR; background alpha=0) ---------
        zmin=zmax=None
        if a.depth != "none":
            ensure_z_pass_on()
            depth_raw_dir = os.path.join(path_dir, "depth_raw")
            os.makedirs(depth_raw_dir, exist_ok=True)

            set_mask_quality()
            hard_reset_renderer()
            bpy.context.scene.render.film_transparent = True  # alpha=0 on background
            setup_depth_nodes_raw(depth_raw_dir)
            bpy.context.scene.render.image_settings.file_format='PNG'  # actual depth goes out as EXR via compositor
            bpy.context.scene.render.filepath=os.path.join(depth_raw_dir, "dummy_")
            bpy.ops.render.render(animation=True)
            print(f"[DEPTH PREPASS] -> {depth_raw_dir}/depth_####.exr")

            # global min/max over object pixels (non-zero after masking)
            zmin, zmax = compute_global_minmax_from_exr(depth_raw_dir)
            if zmin is None or zmax is None or zmax <= zmin:
                camd = cam.data
                zmin = float(getattr(camd, "clip_start", 0.1))
                zmax = float(getattr(camd, "clip_end",   1000.0))
                print(f"[DEPTH PREPASS] fallback range [{zmin}, {zmax}]")
            else:
                print(f"[DEPTH PREPASS] global object depth range = [{zmin:.6f}, {zmax:.6f}]")

        # ---------- PASS 1: RGB (+ normalized depth write; background alpha=0) ----------
        set_rgb_quality()
        hard_reset_renderer()
        bpy.context.scene.render.film_transparent = True  # alpha=0 on background

        if a.depth != "none":
            os.makedirs(os.path.join(path_dir, "depth"), exist_ok=True)
            if a.depth == "rgba":
                os.makedirs(os.path.join(path_dir, "rgbd"), exist_ok=True)
            setup_depth_nodes_normalized(
                depth_dir = os.path.join(path_dir, "depth"),
                rgbd_dir  = os.path.join(path_dir, "rgbd") if a.depth=="rgba" else None,
                mode      = a.depth,
                zmin      = zmin if zmin is not None else float(cam.data.clip_start),
                zmax      = zmax if zmax is not None else float(cam.data.clip_end)
            )

        bpy.context.scene.render.image_settings.file_format='PNG'
        bpy.context.scene.render.image_settings.color_mode='RGB'
        bpy.context.scene.render.filepath=os.path.join(rgb_dir, "rgb_")
        bpy.ops.render.render(animation=True)
        print(f"[RGB:{name}] -> {rgb_dir}/rgb_####.png")

        # ---------- PASS 2: MASK (black bg, alpha=0) ----------
        if sat_meshes:
            for o in sat_meshes:  o.hide_render=True
        for o in comp_meshes:     o.hide_render=False

        stash = apply_mask_mats(comp_meshes, labels_map=labels_map)
        set_mask_quality()
        bpy.context.scene.render.film_transparent = True  # alpha=0 on background
        bpy.context.scene.render.image_settings.file_format='PNG'
        bpy.context.scene.render.image_settings.color_mode='RGB'
        bpy.context.scene.render.filepath=os.path.join(msk_dir, "mask_")
        bpy.ops.render.render(animation=True)
        print(f"[MASK:{name}] -> {msk_dir}/mask_####.png")
        restore_mats(stash)

        # reset visibility for next path
        for o in comp_meshes:  o.hide_render=True if sat_meshes else False
        if sat_meshes:
            for o in sat_meshes: o.hide_render=False
        hard_reset_renderer()

        # ---------- Encode (optional) ----------
        if a.encode:
            encode_sequence_to_mp4(rgb_dir, "rgb_", os.path.join(path_dir,"rgb.mp4"),      a.fps, a.res[0], a.res[1])
            encode_sequence_to_mp4(msk_dir,"mask_",os.path.join(path_dir,"mask_color.mp4"),a.fps, a.res[0], a.res[1])
            if a.depth in ("exr","png16"):
                encode_sequence_to_mp4(os.path.join(path_dir,"depth"), "depth_",
                                       os.path.join(path_dir,"depth.mp4"), a.fps, a.res[0], a.res[1])

    print(f"[Done] Outputs root: {a.out}")

if __name__=="__main__":
    main()
