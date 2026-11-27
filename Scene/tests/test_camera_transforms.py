"""Camera intrinsics/extrinsics consistency test for the DTE scene.

Run inside Blender, e.g.:

    blender -b Scene/programmatic_setup.blend \
        -P Scene/tests/test_camera_transforms.py -- --chaser-name "Chaser Cam"

The test validates that:
  * Intrinsics computed by Scene.camera_utils match direct calculations.
  * The exported NeRF transform is the Blender camera-to-world matrix itself
    (nerf-synthetic convention, -Z forward), with the RSO on the camera's -Z axis.
  * OpenCV (world-to-camera) rotation/translation are orthonormal, right-handed,
    and reconstruct the original Blender matrix when converted back.
  * The RSO-at-origin convention yields positive Z in OpenCV space.
  * The HIL-MI rig definition is consistent (unique names and slugs, config keys
    honored) and any rig cameras present in the scene look at the RSO.

Exit status is non-zero on the first failure to integrate with CI/automation.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import tempfile
from dataclasses import dataclass, field
from typing import List, Sequence

import numpy as np

try:
    import bpy  # type: ignore
    from bpy.props import FloatProperty, IntProperty, StringProperty
except ImportError as exc:  # pragma: no cover - requires Blender
    raise SystemExit("This test must run inside Blender (bpy unavailable)") from exc


# Ensure Scene/ modules are importable when running via blender -P
SCENE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SCENE_DIR not in sys.path:
    sys.path.insert(0, SCENE_DIR)

from camera_utils import (  # noqa: E402
    R_B2CV,
    calculate_camera_parameters,
    export_hilmi_frame_pose,
    hilmi_folders,
    hilmi_rig,
    matrix_world_to_nerf,
    matrix_world_to_opencv,
)
try:
    # animation runner: builds keyframes/timeline before sampling
    import animation_and_lighting  # type: ignore
except Exception:
    animation_and_lighting = None  # type: ignore
try:
    import scene_setup  # type: ignore
except Exception:
    scene_setup = None  # type: ignore


def _test_run_config():
    """Config overlay that keeps the test out of the dataset directories.

    The repo config points at a production output path with save_frames on, so a run
    with the shipped config would rewrite the exports of whatever dataset is already
    there. The test only needs the keyframed timeline, so it renders nothing, exports
    nothing and writes to DTE_TEST_OUTPUT (or a fresh temporary directory).
    """
    out = os.environ.get("DTE_TEST_OUTPUT") or tempfile.mkdtemp(prefix="dte_test_")
    print(f"[INFO] Test output path: {out}")
    return {
        "output_path": out,
        "save_frames": False,
        "render_chaser": False,
        "plot_orbit": False,
        "plot_ellipsoid_coverage": False,
        "save_orbit_summary": False,
        "export_chaser_transforms": False,
        "export_object_transforms": False,
        "labeling": {"dte": {"enable": False}},
    }


def _manual_intrinsics(cam_obj):
    scene = bpy.context.scene
    cam_data = cam_obj.data
    width = scene.render.resolution_x
    height = scene.render.resolution_y
    sensor_width = cam_data.sensor_width
    sensor_height = getattr(cam_data, "sensor_height", sensor_width)
    lens = cam_data.lens
    fit = getattr(cam_data, "sensor_fit", "AUTO")
    if fit == "VERTICAL" or (fit == "AUTO" and height > width):
        fx = lens * height / sensor_height
    else:
        fx = lens * width / sensor_width
    fy = fx
    cx = (width - 1) * 0.5
    cy = (height - 1) * 0.5
    return {
        "fx": float(fx),
        "fy": float(fy),
        "cx": float(cx),
        "cy": float(cy),
        "w": int(width),
        "h": int(height),
    }


def _compute_poses(cam_obj):
    T_c2w = np.array(cam_obj.matrix_world, dtype=np.float64)
    if T_c2w.shape != (4, 4):
        raise ValueError(f"Camera matrix must be 4x4, got {T_c2w.shape}")

    T_gl = matrix_world_to_nerf(cam_obj.matrix_world)
    R_w2cv, t_w2cv = matrix_world_to_opencv(cam_obj.matrix_world)
    return T_c2w, T_gl, R_w2cv, t_w2cv


def _reconstruct_from_cv(R_w2cv, t_w2cv):
    R_b2cv = np.diag([1.0, -1.0, -1.0])
    R_w2b = R_b2cv @ R_w2cv
    R_b2w = R_w2b.T
    C_w = -R_b2w @ (R_b2cv @ t_w2cv)

    T = np.eye(4)
    T[0:3, 0:3] = R_b2w
    T[0:3, 3] = C_w
    return T


@dataclass
class TestAccumulator:
    tol_intrinsics: float = 1e-5
    tol_extrinsics: float = 1e-5
    failures: List[str] = field(default_factory=list)
    checks: int = 0

    def check(self, condition: bool, message: str):
        self.checks += 1
        if not condition:
            self.failures.append(message)

    def summarize(self):
        if not self.failures:
            print(f"[PASS] {self.checks} checks passed with tol_intri={self.tol_intrinsics} tol_extri={self.tol_extrinsics}")
            return
        print("[FAIL] Camera transform test failures:")
        for msg in self.failures:
            print(f"  - {msg}")
        raise SystemExit(1)


def _frame_samples(scene, explicit: Sequence[int] | None, step: int | None) -> List[int]:
    if explicit:
        valid = [f for f in explicit if scene.frame_start <= f <= scene.frame_end]
        return sorted(set(valid))
    if step and step > 0:
        frames = list(range(scene.frame_start, scene.frame_end + 1, step))
    else:
        span = max(1, scene.frame_end - scene.frame_start)
        step = max(1, span // 10)
        frames = list(range(scene.frame_start, scene.frame_end + 1, step))
    if scene.frame_end not in frames:
        frames.append(scene.frame_end)
    return sorted(set(frames))


def _run_single_frame(frame: int, cam_obj, acc: TestAccumulator):
    bpy.context.scene.frame_set(frame)
    params = calculate_camera_parameters(cam_obj)
    manual = _manual_intrinsics(cam_obj)

    acc.check(math.isclose(params["fl_x"], manual["fx"], rel_tol=1e-6, abs_tol=acc.tol_intrinsics),
              f"Frame {frame}: intrinsic fx mismatch (calc={params['fl_x']}, manual={manual['fx']})")
    acc.check(math.isclose(params["fl_y"], manual["fy"], rel_tol=1e-6, abs_tol=acc.tol_intrinsics),
              f"Frame {frame}: intrinsic fy mismatch (calc={params['fl_y']}, manual={manual['fy']})")
    acc.check(math.isclose(params["cx"], manual["cx"], rel_tol=1e-6, abs_tol=acc.tol_intrinsics),
              f"Frame {frame}: intrinsic cx mismatch (calc={params['cx']}, manual={manual['cx']})")
    acc.check(math.isclose(params["cy"], manual["cy"], rel_tol=1e-6, abs_tol=acc.tol_intrinsics),
              f"Frame {frame}: intrinsic cy mismatch (calc={params['cy']}, manual={manual['cy']})")
    acc.check(params["w"] == manual["w"], f"Frame {frame}: width mismatch")
    acc.check(params["h"] == manual["h"], f"Frame {frame}: height mismatch")
    K = np.array(params["K"], dtype=np.float64)
    acc.check(np.allclose(K, [[manual["fx"], 0.0, manual["cx"]],
                              [0.0, manual["fy"], manual["cy"]],
                              [0.0, 0.0, 1.0]], atol=acc.tol_intrinsics),
              f"Frame {frame}: K matrix mismatch")

    T_c2w, T_gl, R_w2cv, t_w2cv = _compute_poses(cam_obj)

    # Validate NeRF transform: identical to matrix_world, RSO on the camera's -Z axis
    acc.check(np.allclose(T_gl, T_c2w, atol=acc.tol_extrinsics),
              f"Frame {frame}: NeRF transform must equal Blender matrix_world")
    origin_gl = T_gl[0:3, 0:3].T @ (np.zeros(3) - T_gl[0:3, 3])
    acc.check(origin_gl[2] < 0.0 and abs(origin_gl[0]) < 1e-3 * abs(origin_gl[2]) and abs(origin_gl[1]) < 1e-3 * abs(origin_gl[2]),
              f"Frame {frame}: RSO not on the NeRF camera's -Z axis (cam coords {origin_gl})")

    # OpenCV rotation sanity
    acc.check(np.allclose(R_w2cv @ R_w2cv.T, np.eye(3), atol=acc.tol_extrinsics),
              f"Frame {frame}: R_w2cv not orthonormal")
    acc.check(abs(np.linalg.det(R_w2cv) - 1.0) < 5e-4,
              f"Frame {frame}: det(R_w2cv) != 1 ({np.linalg.det(R_w2cv):.6f})")

    # RSO-at-origin should appear in front of camera (+Z in OpenCV)
    origin_cam = R_w2cv @ np.zeros(3) + t_w2cv
    acc.check(origin_cam[2] > 0.0,
              f"Frame {frame}: origin not in front of camera in OpenCV space (z={origin_cam[2]:.6f})")

    # Reconstruct Blender matrix from OpenCV R|t and compare
    T_recon = _reconstruct_from_cv(R_w2cv, t_w2cv)
    acc.check(np.allclose(T_recon, T_c2w, atol=acc.tol_extrinsics),
              f"Frame {frame}: reconstructed matrix mismatch vs Blender matrix_world")


def run_test(chaser_name: str = "Chaser Cam", frames: Sequence[int] | None = None,
             frame_step: int | None = None, total_frames: int | None = None,
             tol_intrinsics: float = 1e-4, tol_extrinsics: float = 1e-4):
    cam = bpy.data.objects.get(chaser_name) or bpy.context.scene.camera
    if cam is None:
        raise SystemExit(f"Camera '{chaser_name}' not found and scene.camera is None")

    scene = bpy.context.scene
    # build the scene (RSO, Earth, cameras) so the animation and rig checks have real objects
    if scene_setup is None:
        raise SystemExit("scene_setup is not importable; the scene cannot be built")
    print("[INFO] Running scene_setup.main() to build the scene...")
    scene_setup.main(None)
    cam = bpy.data.objects.get(chaser_name) or bpy.context.scene.camera
    # build the animation timeline/keyframes; this mutates frame_start/frame_end
    if animation_and_lighting is None:
        raise SystemExit("animation_and_lighting is not importable; the timeline cannot be built")
    print("[INFO] Running animation_and_lighting.main() to build animation timeline and keyframes...")
    animation_and_lighting.main(_test_run_config())
    scene = bpy.context.scene  # may have changed context
    # sample total_frames evenly across the timeline (inclusive of end)
    if total_frames is not None and int(total_frames) > 0:
        start = int(scene.frame_start)
        end = int(scene.frame_end)
        if end < start:
            end = start
        # if the timeline is too short (e.g. 0..1), temporarily widen it using
        # config.json's `frames` so editor Play-button runs still sample sensibly
        span = max(1, end - start)
        requested = int(total_frames)
        temp_restore = None
        if span < requested:
            try:
                import json
                cfg_path = os.path.join(os.path.dirname(SCENE_DIR), "config.json")
                if os.path.exists(cfg_path):
                    with open(cfg_path, "r", encoding="utf-8") as fh:
                        cfg = json.load(fh)
                    cfg_frames = int(cfg.get("frames", -1))
                    if cfg_frames > 0:
                        orig_end = int(scene.frame_end)
                        temp_restore = orig_end
                        scene.frame_end = scene.frame_start + cfg_frames - 1
                        end = int(scene.frame_end)
                        print(f"[INFO] scene timeline was short; temporarily using config.json frames={cfg_frames} for sampling")
            except Exception:
                # config read failed; fall back to the default span
                temp_restore = None

        frame_list = list(np.linspace(start, end, num=requested, endpoint=True, dtype=int))
        frame_list = sorted({int(f) for f in frame_list})
        # restore the timeline we widened above
        if temp_restore is not None:
            try:
                scene.frame_end = temp_restore
            except Exception:
                pass
    else:
        frame_list = _frame_samples(scene, frames, frame_step)
    frame_list = [int(f) for f in frame_list]
    print(f"[TEST] validating camera '{cam.name}' for frames: {frame_list}")

    acc = TestAccumulator(tol_intrinsics=tol_intrinsics, tol_extrinsics=tol_extrinsics)
    for frame in frame_list:
        _run_single_frame(frame, cam, acc)
    _run_rig_checks(acc)

    acc.summarize()


def _repo_config():
    """The repo's default config as the pipeline merges it, for comparing against the scene."""
    import config_loader
    saved = dict(config_loader.RUN_CONFIG)
    merged = dict(config_loader.load_run_config(project_root=os.path.dirname(SCENE_DIR)))
    config_loader.RUN_CONFIG.clear()
    config_loader.RUN_CONFIG.update(saved)
    return merged


def _run_rig_checks(acc):
    default = hilmi_rig({})
    acc.check(len(default) == 4, f"default rig has {len(default)} cameras, expected 4")
    acc.check([c["slug"] for c in default] == ["vbar_fwd", "vbar_aft", "hbar_pos", "hbar_neg"],
              "default rig slugs changed")
    acc.check(default[0]["pos_m"] == (5.5, 0.0, 0.0) and default[2]["pos_m"] == (0.0, 4.5, 0.0),
              "default rig offsets changed")
    cfg = {"hilmi_cameras": {"vbar_offset_m": 20, "hbar_offset_m": 20, "rbar_offset_m": 20,
                             "extra": [{"name": "HILMI_X1", "slug": "diag1", "pos_m": [1, 2, 3]}]}}
    rig = hilmi_rig(cfg)
    acc.check(len(rig) == 7, f"extended rig has {len(rig)} cameras, expected 7")
    acc.check(len({c["name"] for c in rig}) == 7 and len({c["slug"] for c in rig}) == 7,
              "extended rig names or slugs are not unique")
    acc.check(rig[4]["pos_m"] == (0.0, 0.0, 20.0) and rig[5]["pos_m"] == (0.0, 0.0, -20.0),
              "rbar pair not at +/- rbar_offset_m on the LVLH Z axis")
    acc.check(rig[6]["pos_m"] == (1.0, 2.0, 3.0) and rig[6]["name"] == "HILMI_X1", "extra camera not honored")
    acc.check(rig[4]["up_lvlh"] == (1.0, 0.0, 0.0) and rig[0]["up_lvlh"] == (0.0, 0.0, -1.0),
              "up vectors: R-bar cameras must use +X, in-plane cameras -Z")
    acc.check(hilmi_folders(cfg, "images")[:2] == ["hilmi_vbar_fwd_images", "hilmi_vbar_aft_images"]
              and hilmi_folders(cfg, "depth")[6] == "hilmi_diag1_depth", "hilmi_folders naming")
    acc.check(len(hilmi_rig({"hilmi_cameras": {"rbar_offset_m": 0}})) == 4, "rbar_offset_m 0 must mean unset")
    try:
        hilmi_rig({"hilmi_cameras": {"extra": [{"name": "bad"}]}})
        acc.check(False, "extra entry without pos_m must raise")
    except ValueError:
        pass
    for mod in ("animation_core.py", "animation_and_lighting.py"):
        src = open(os.path.join(SCENE_DIR, mod)).read()
        acc.check("hilmi_vbar_fwd" not in src and "HILMI_C4" not in src,
                  f"{mod} still hardcodes rig camera names or folders")
    scene_rig = [o for o in bpy.data.objects if o.name.startswith("HILMI_") and o.type == "CAMERA"]
    acc.check(len(scene_rig) == len(hilmi_rig(_repo_config())),
              f"scene has {len(scene_rig)} rig cameras, config asks for {len(hilmi_rig(_repo_config()))}")
    for c in scene_rig:
        T = np.array(c.matrix_world, dtype=np.float64)
        p = T[0:3, 0:3].T @ (np.zeros(3) - T[0:3, 3])
        acc.check(p[2] < 0.0 and abs(p[0]) < 1e-3 * abs(p[2]) and abs(p[1]) < 1e-3 * abs(p[2]),
                  f"{c.name} does not look at the RSO (cam coords {p})")
    _check_body_pose_bases(acc, scene_rig)


def _check_body_pose_bases(acc, scene_rig):
    """hilmi_poses and transforms_body hold one pose in two bases; pin the relationship.

    transforms_body.json composes the camera-to-body rotation as R_rso^T R_c2w in Blender
    camera axes. hilmi_poses/pose_NNNNN.json is the same pose, in OpenCV axes when
    vision_convention is true. A reader combining the two files has to apply R_B2CV, so
    the difference between them must stay exactly that basis change.
    """
    rso = bpy.data.objects.get(_repo_config().get("RSO_name", "RSO"))
    if rso is None or not scene_rig:
        acc.check(False, "no RSO or no rig cameras for the body-pose check")
        return
    frame = int(bpy.context.scene.frame_current)
    blender_axes = export_hilmi_frame_pose(rso, frame, vision_convention=False)
    opencv_axes = export_hilmi_frame_pose(rso, frame, vision_convention=True)
    acc.check(bool(blender_axes) and set(blender_axes) == {c.name for c in scene_rig},
              "export_hilmi_frame_pose did not cover the rig cameras in the scene")
    R_rso = np.array(rso.matrix_world.decompose()[1].to_matrix(), dtype=np.float64)
    for name, pose in blender_axes.items():
        cam = bpy.data.objects.get(name)
        R_c2w = np.array(cam.matrix_world, dtype=np.float64)[0:3, 0:3]
        acc.check(np.allclose(np.array(pose["R_body_C"]), R_rso.T @ R_c2w, atol=1e-9),
                  f"{name}: hilmi_poses camera-to-body is not R_rso^T R_c2w")
        acc.check(np.allclose(np.array(opencv_axes[name]["R_body_C"]),
                              np.array(pose["R_body_C"]) @ R_B2CV, atol=1e-12),
                  f"{name}: vision_convention pose is not the Blender pose times R_B2CV")
        acc.check(np.allclose(np.array(opencv_axes[name]["t_body_C"]),
                              np.array(pose["t_body_C"]), atol=1e-12),
                  f"{name}: the basis change must not move the camera centre")


def main(argv: Sequence[str] | None = None):
    parser = argparse.ArgumentParser(description="Validate camera intrinsics/extrinsics conversions")
    parser.add_argument("--chaser-name", default="Chaser Cam", help="Camera object to validate")
    parser.add_argument("--frames", type=int, nargs="*", help="Explicit frame numbers to sample")
    parser.add_argument("--frame-step", type=int, default=None, help="Sample every N frames across the timeline")
    parser.add_argument("--total-frames", type=int, default=None, help="Sample this many frames evenly across the timeline")
    parser.add_argument("--tol-intrinsics", type=float, default=1e-4, help="Absolute tolerance for intrinsics")
    parser.add_argument("--tol-extrinsics", type=float, default=1e-4, help="Absolute tolerance for extrinsics")
    args, _ = parser.parse_known_args(argv)

    run_test(
        chaser_name=args.chaser_name,
        frames=args.frames,
        frame_step=args.frame_step,
        total_frames=args.total_frames,
        tol_intrinsics=args.tol_intrinsics,
        tol_extrinsics=args.tol_extrinsics,
    )


class SCENE_OT_run_camera_transform_test(bpy.types.Operator):
    """Run the camera transform validation"""

    bl_idname = "scene.run_camera_transform_test"
    bl_label = "Run Camera Transform Test"
    bl_description = "Validate camera intrinsics/extrinsics for the current scene"

    chaser_name: StringProperty(
        name="Camera",
        description="Camera object to validate",
        default="Chaser Cam"
    )
    frame_step: IntProperty(
        name="Frame Step",
        description="Sample every N frames (set 0 to sample 10 evenly spaced frames)",
        default=0,
        min=0
    )
    frames_csv: StringProperty(
        name="Specific Frames",
        description="Comma-separated frame numbers (overrides frame step if provided)",
        default=""
    )
    tol_intrinsics: FloatProperty(
        name="Tol Intrinsics",
        description="Absolute tolerance for intrinsics",
        default=1e-4,
        min=0.0
    )
    tol_extrinsics: FloatProperty(
        name="Tol Extrinsics",
        description="Absolute tolerance for extrinsics",
        default=1e-4,
        min=0.0
    )

    def invoke(self, context, event):  # pragma: no cover - Blender UI callback
        if context.scene.camera:
            self.chaser_name = context.scene.camera.name
        return context.window_manager.invoke_props_dialog(self, width=360)

    def draw(self, context):  # pragma: no cover - Blender UI callback
        layout = self.layout
        layout.prop(self, "chaser_name")
        layout.prop(self, "frame_step")
        layout.prop(self, "frames_csv")
        layout.prop(self, "tol_intrinsics")
        layout.prop(self, "tol_extrinsics")

    def execute(self, context):  # pragma: no cover - Blender UI callback
        frames = None
        if self.frames_csv.strip():
            try:
                frames = [int(f.strip()) for f in self.frames_csv.split(',') if f.strip()]
            except ValueError as exc:
                self.report({'ERROR'}, f"Invalid frames list: {exc}")
                return {'CANCELLED'}

        step = self.frame_step if self.frame_step > 0 else None
        try:
            run_test(
                chaser_name=self.chaser_name,
                frames=frames,
                frame_step=step,
                tol_intrinsics=self.tol_intrinsics,
                tol_extrinsics=self.tol_extrinsics,
            )
        except SystemExit as exc:
            code = int(getattr(exc, 'code', 1))
            if code != 0:
                self.report({'ERROR'}, f"Camera transform test failed (exit {code})")
                return {'CANCELLED'}
        except Exception as exc:  # pragma: no cover - Blender UI callback
            self.report({'ERROR'}, f"Camera transform test exception: {exc}")
            return {'CANCELLED'}

        self.report({'INFO'}, "Camera transform test passed")
        return {'FINISHED'}


class SCENE_PT_camera_transform_test(bpy.types.Panel):
    bl_idname = "SCENE_PT_camera_transform_test"
    bl_label = "Camera Transform Test"
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    bl_context = 'scene'

    def draw(self, context):  # pragma: no cover - Blender UI callback
        layout = self.layout
        layout.operator(SCENE_OT_run_camera_transform_test.bl_idname, icon='CAMERA_DATA')


CLASSES = (SCENE_OT_run_camera_transform_test, SCENE_PT_camera_transform_test)

_REGISTERED = False


def register():  # pragma: no cover - Blender UI callback
    global _REGISTERED
    if _REGISTERED:
        return
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    _REGISTERED = True


def unregister():  # pragma: no cover - Blender UI callback
    global _REGISTERED
    if not _REGISTERED:
        return
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
    _REGISTERED = False


if __name__ == "__main__":
    register()
    # when run from the editor Play button there are no CLI args; inject a
    # default. explicit frame flags are respected and not overridden.
    import sys
    explicit_flags = ("--total-frames", "--frames", "--frame-step")
    provided = any(arg in sys.argv for arg in explicit_flags)
    if provided:
        main()
    else:
        main(["--total-frames", "20"])  # type: ignore[arg-type]
else:  # register UI when loaded in the GUI
    register()
