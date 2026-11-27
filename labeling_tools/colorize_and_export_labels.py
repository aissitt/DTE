import bpy, sys, json, argparse

# --- args ---
argv = sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else []
ap = argparse.ArgumentParser()
ap.add_argument("--out", default="labels.json")
args = ap.parse_args(argv)

# --- Components meshes (real geometry only) ---
comps = bpy.data.collections.get("Components")
if not comps:
    raise SystemExit("No 'Components' collection.")
objs = [o for o in comps.all_objects if o.type=="MESH" and getattr(o.data,"polygons",None) and len(o.data.polygons)>0]
objs.sort(key=lambda o:o.name)  # deterministic

# --- well-spaced palette, one color per component (extend as needed) ---
HEX = [
    "FF0000","00FF00","0000FF","FFFF00","00FFFF","FF00FF",
    "FFA500","1E90FF","FF69B4","00FF7F","9400D3","FFD700",
    "DC143C","20B2AA","8A2BE2","7FFF00","FF7F50","00CED1",
    "808000","800080","008080","C04000","4000C0","00C040",
    "C0C000","C000C0","00C0C0","804020","408020","204080",
]
def hex01(h): h=h.strip().lstrip("#"); return (int(h[0:2],16)/255, int(h[2:4],16)/255, int(h[4:6],16)/255)

# --- build flat-emission mask materials + hex->label mapping ---
labels = {}
for i,o in enumerate(objs):
    hx = HEX[i % len(HEX)]
    labels[hx] = {"name": o.name, "supercategory": "component"}
    # flat emission so mask renders are exactly the palette color
    m = bpy.data.materials.new(f"__MASK_{o.name}")
    m.use_nodes=True
    nt=m.node_tree
    for n in list(nt.nodes): nt.nodes.remove(n)
    e=nt.nodes.new("ShaderNodeEmission"); e.inputs["Color"].default_value=(*hex01(hx),1.0); e.inputs["Strength"].default_value=1.0
    out=nt.nodes.new("ShaderNodeOutputMaterial"); nt.links.new(e.outputs["Emission"], out.inputs["Surface"])
    o.data.materials.clear(); o.data.materials.append(m)

# --- write labels.json ---
with open(args.out,"w") as f:
    json.dump(labels, f, indent=2)
print(f"[labels] wrote {args.out} with {len(labels)} entries")
