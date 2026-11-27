"""Verify the pointing-error geometry inside Blender, on both camera paths:
does a mis-point move the boresight by exactly the requested angle, and does the target
land at the predicted pixel offset?

Run: blender45 -b -P test_pointing.py
"""
import math
import sys

import bpy
from mathutils import Vector

import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ephemeris_mode as em  # noqa: E402
from camera_utils import PointingError  # noqa: E402

fails = []


def check(name, got, want, tol):
    ok = abs(got - want) <= tol
    print(f"  {'ok ' if ok else 'FAIL'} {name}: {got:.6f} (want {want:.6f} +/-{tol:g})")
    if not ok:
        fails.append(name)


# ---------------------------------------------------------------- wave model
print("\n== triangle wave ==")
pe = PointingError(enabled=True, rate_deg_s=0.002, amplitude_deg=0.05)
check("cycle_s", pe.cycle_s, 100.0, 1e-9)
check("t=0 offset", pe.state_at(0)["offset_deg"], 0.0, 1e-12)
check("t=25s offset (peak)", pe.state_at(25)["pan_deg"], 0.05, 1e-12)
check("t=75s offset (trough)", pe.state_at(75)["pan_deg"], -0.05, 1e-12)
check("t=100s offset (wrap)", pe.state_at(100)["pan_deg"], 0.0, 1e-12)
offs = [pe.state_at(t / 10.0)["pan_deg"] for t in range(20000)]
check("band max", max(offs), 0.05, 1e-9)
check("band min", min(offs), -0.05, 1e-9)
rates = {round(abs(pe.state_at(t / 10.0)["pan_rate_deg_s"]), 12) for t in range(20000)}
print(f"  {'ok ' if rates == {0.002} else 'FAIL'} rate magnitude constant: {rates}")
if rates != {0.002}:
    fails.append("rate magnitude")
# disabled instances must be inert
for bad in (PointingError(enabled=False), PointingError(enabled=True, rate_deg_s=0),
            PointingError(enabled=True, amplitude_deg=0)):
    if bool(bad) or any(bad.state_at(37.0).values()) or bad.as_dict() is not None:
        fails.append("disabled instance not inert")
print("  ok  disabled instances inert")

# ------------------------------------------------------------ SDA/HSI camera
print("\n== SDA camera (HyperScape100 4096x3072, 2.22 deg) ==")
scene = bpy.context.scene
cam = bpy.data.objects.new("C", bpy.data.cameras.new("C"))
scene.collection.objects.link(cam)
scene.camera = cam

cam_cfg = {"resolution_x": 4096, "resolution_y": 3072, "pixel_pitch_um": 5.5,
           "focal_length_mm": 580.0, "ffov_across_deg": 2.22}
em._set_sda_sensor(cam, cam_cfg)
deg_per_px = cam_cfg["ffov_across_deg"] / cam_cfg["resolution_x"]   # nominal, as the module uses
FX = cam_cfg["focal_length_mm"] / (cam_cfg["pixel_pitch_um"] / 1000.0)  # exact, from the detector
cam.location = Vector((5.0, 0.0, 0.0))   # target at origin, 50 km out (1 BU = 10 km)


def aimed_uv():
    em._aim_camera(cam, (0, 0, 0), None, "look_at")
    bpy.context.view_layer.update()
    return em._project_target(cam, scene, (0, 0, 0))[:2]


u_ref, v_ref = aimed_uv()   # where a perfectly-aimed camera puts the target
print(f"  perfectly aimed: u,v = ({u_ref:.3f}, {v_ref:.3f})")

for axis, off in (("pan", 0.05), ("tilt", 0.05), ("both", 0.05), ("pan", -0.05)):
    p = PointingError(enabled=True, rate_deg_s=0.002, amplitude_deg=abs(off), axis=axis)
    em._aim_camera(cam, (0, 0, 0), None, "look_at")
    bpy.context.view_layer.update()
    st = p.state_at(25.0 if off > 0 else 75.0)
    pan, tilt = st["pan_deg"], st["tilt_deg"]
    p.apply(cam, 25.0 if off > 0 else 75.0)   # peak / trough of the wave
    bpy.context.view_layer.update()
    u, v, in_front = em._project_target(cam, scene, (0, 0, 0))
    want_deg = math.degrees(math.acos(max(-1.0, min(1.0,
        math.cos(math.radians(pan)) * math.cos(math.radians(tilt))))))
    d_px = math.hypot(u - u_ref, v - v_ref)
    print(f" {axis} {off:+g} deg -> pan={pan:.5f} tilt={tilt:.5f}, "
          f"du={u-u_ref:+.2f} dv={v-v_ref:+.2f} px, in_front={in_front}")
    # recover the angle from the pixel offset: Vector.angle() is float32 and cannot
    # resolve 0.05 deg, but a ~92 px offset carries plenty of precision
    check(f"  {axis} boresight angle", math.degrees(math.atan(d_px / FX)), want_deg, 1e-5)
    check(f"  {axis} pixel offset", d_px, FX * math.tan(math.radians(want_deg)), 0.05)
    if not in_front:
        fails.append(f"{axis} target behind camera")

# the +/-0.05 deg band must keep the target on the detector
band_px = 0.05 / deg_per_px
print(f"  band = +/-{band_px:.1f} px on 4096x3072 -> "
      f"{'stays in frame' if band_px < scene.render.resolution_x / 2 else 'FALLS OFF FRAME'}")

# smear the exposure sees: rate * exposure, in px
for exp_s in (0.0008, 0.0127, 0.2010, 1.0):
    print(f"  exposure {exp_s*1000:8.2f} ms -> target smear "
          f"{0.002 / deg_per_px * exp_s:6.2f} px")

# --------------------------------------------------- regular inspection camera
print("\n== regular inspection camera (640x640, 50mm / 36mm sensor) ==")
scene.render.resolution_x = scene.render.resolution_y = 640
cam.data.lens, cam.data.sensor_width = 50.0, 36.0
FXI = 50.0 / (36.0 / 640.0)                       # px
insp_dpp = math.degrees(math.atan(1.0 / FXI))     # center scale, deg/px
print(f"  {insp_dpp:.6f} deg/px at the principal point "
      f"(FOV/res average is {math.degrees(2*math.atan(36/(2*50)))/640:.6f}, 4% coarser)")
print(f"  +/-0.05 deg = {FXI*math.tan(math.radians(0.05)):.2f} px")
u_ref, v_ref = aimed_uv()
p = PointingError(enabled=True, rate_deg_s=0.002, amplitude_deg=0.05, axis="pan")
em._aim_camera(cam, (0, 0, 0), None, "look_at")
bpy.context.view_layer.update()
p.apply(cam, 25.0)
bpy.context.view_layer.update()
u, v, _ = em._project_target(cam, scene, (0, 0, 0))
check("  pan pixel offset", math.hypot(u - u_ref, v - v_ref),
      FXI * math.tan(math.radians(0.05)), 0.02)

# a bigger budget, the realistic setting for this camera
p = PointingError(enabled=True, rate_deg_s=0.05, amplitude_deg=1.0, axis="both")
em._aim_camera(cam, (0, 0, 0), None, "look_at")
bpy.context.view_layer.update()
p.apply(cam, 20.0)   # 20 s * 0.05 deg/s = 1.0 deg = the peak
bpy.context.view_layer.update()
u, v, _ = em._project_target(cam, scene, (0, 0, 0))
check("  both-axis 1.0 deg offset", math.hypot(u - u_ref, v - v_ref),
      FXI * math.tan(math.radians(1.0)), 0.05)

# ------------------------------------------------------------------ 2D wander
print("\n== 2D wander ==")
w = PointingError(enabled=True, rate_deg_s=0.0017, amplitude_deg=0.5, axis="wander")
# continuous band: sample finely enough to actually hit the turning points
fine = [w.state_at(t / 4.0) for t in range(4 * 24000)]
check("  pan band max", max(s["pan_deg"] for s in fine), 0.5, 1e-3)
check("  pan band min", min(s["pan_deg"] for s in fine), -0.5, 1e-3)
check("  tilt band max", max(s["tilt_deg"] for s in fine), 0.5, 1e-3)
check("  tilt band min", min(s["tilt_deg"] for s in fine), -0.5, 1e-3)
# as actually sampled by the run: 1180 frames at 20 s (frame_step 2 over a 10 s CSV)
pts = [w.state_at(k * 20.0) for k in range(1180)]
pans = [s["pan_deg"] for s in pts]; tilts = [s["tilt_deg"] for s in pts]
# no aliasing: the cadence must not be commensurate with either cycle, or the offsets
# repeat on a fixed frame period and a detector can learn them
pairs = {(round(a, 9), round(b, 9)) for a, b in zip(pans, tilts)}
print(f"  {'ok ' if len(pairs) == len(pts) else 'FAIL'} no repeated (pan,tilt) over the run: "
      f"{len(pairs)}/{len(pts)} unique")
if len(pairs) != len(pts): fails.append("pointing aliases against the frame cadence")
print(f"  {'ok ' if len(set(round(p,9) for p in pans)) > 200 else 'FAIL'} pan not aliased: "
      f"{len(set(round(p,9) for p in pans))} distinct pan offsets "
      f"(0.002 deg/s at this cadence would give 25)")
# a diagonal line would put every sample on pan==tilt; wander must not
diag = sum(1 for a, b in zip(pans, tilts) if abs(a - b) < 1e-6)
print(f"  {'ok ' if diag < 5 else 'FAIL'} not a diagonal line: {diag}/{len(pts)} samples on pan==tilt")
if diag >= 5: fails.append("wander collapsed to a line")
# 2D coverage: how many cells of a 10x10 grid over the band get visited
cells = {(min(9, int((a + 0.5) / 1.0 * 10)), min(9, int((b + 0.5) / 1.0 * 10))) for a, b in zip(pans, tilts)}
print(f"  {'ok ' if len(cells) >= 60 else 'FAIL'} 2D coverage: {len(cells)}/100 grid cells visited")
if len(cells) < 60: fails.append("wander coverage too sparse")
# and it must stay deterministic
print(f"  {'ok ' if w.state_at(1234.5) == w.state_at(1234.5) else 'FAIL'} deterministic")
mx = max(s["offset_deg"] for s in pts)
print(f"  max total offset {mx:.4f} deg (pan and tilt peaks rarely coincide; "
      f"diagonal corner would be {math.degrees(math.acos(math.cos(math.radians(0.5))**2)):.4f})")

# ------------------------------------------------------------ config plumbing
print("\n== config resolution ==")
run_cfg = {"pointing_error": {"enabled": True, "amplitude_deg": 0.2, "axis": "tilt"}}
preset = {"pointing_error": {"enabled": False, "amplitude_deg": 0.05}}
a = PointingError.from_config(run_cfg, preset)
check("  run config wins", a.amplitude_deg, 0.2, 0)
print(f"  {'ok ' if a.axis == 'tilt' and bool(a) else 'FAIL'} run config axis/enabled")
b = PointingError.from_config({}, preset)
print(f"  {'ok ' if not b else 'FAIL'} preset fallback (disabled)")
c = PointingError.from_config({}, {})
print(f"  {'ok ' if not c and c.as_dict() is None else 'FAIL'} no block -> off")

print("\nFAILURES: " + (", ".join(fails) if fails else "none - PASS"))
