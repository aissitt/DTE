#!/usr/bin/env python3
"""
Run HLOC on all datasets under a root, with retry on retrieval pairs (num_matched)
at 30 → 60 → 100 if reconstruction fails. Records wall, CPU, GPU, and IO bytes
for each step, and exports transforms.json + images upon success.
"""
from __future__ import annotations

import json
import os
import sys
import shutil
import time
import resource
import traceback
from pathlib import Path
from typing import Dict, Any, List

# Optional: enable autoreload in IPython
try:
    import importlib
    _ipy = importlib.import_module('IPython')
    _ip = _ipy.get_ipython()
    if _ip is not None:
        _ip.run_line_magic("load_ext", "autoreload")
        _ip.run_line_magic("autoreload", "2")
except Exception:
    pass

REPO_ROOT = Path(os.environ.get("HLOC_REPO") or Path(__file__).resolve().parents[1])
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hloc import extract_features, match_features, reconstruction, pairs_from_retrieval


def _write_sequential_pairs(images_dir: Path, pairs_path: Path, window: int) -> None:
    """Write pairs file by pairing each image with its window nearest temporal neighbors."""
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    imgs = sorted(p.name for p in images_dir.iterdir() if p.suffix.lower() in exts)
    pairs_path.parent.mkdir(parents=True, exist_ok=True)
    with open(pairs_path, "w") as f:
        for i, a in enumerate(imgs):
            for j in range(i + 1, min(i + window + 1, len(imgs))):
                f.write(f"{a} {imgs[j]}\n")
from hloc.utils.read_write_model import read_cameras_binary, read_images_binary
import pycolmap

try:
    import torch
    HAS_CUDA = torch.cuda.is_available()
except Exception:
    torch = None
    HAS_CUDA = False


def _cpu_time_seconds() -> float:
    try:
        ru = resource.getrusage(resource.RUSAGE_SELF)
        return float(ru.ru_utime + ru.ru_stime)
    except Exception:
        return 0.0


def _proc_io_bytes() -> Dict[str, int]:
    d = {"read_bytes": 0, "write_bytes": 0}
    try:
        with open("/proc/self/io", "r") as f:
            for line in f:
                if line.startswith("read_bytes:"):
                    d["read_bytes"] = int(line.split()[1])
                elif line.startswith("write_bytes:"):
                    d["write_bytes"] = int(line.split()[1])
    except Exception:
        pass
    return d


def find_largest_colmap_model(sfm_dir: Path) -> Path:
    images_bin_files = list(Path(sfm_dir).rglob("images.bin"))
    if not images_bin_files:
        raise FileNotFoundError("No images.bin found in sfm_dir or subfolders.")
    max_count = -1
    best_dir = None
    for img_bin in images_bin_files:
        try:
            images_bin = read_images_binary(str(img_bin))
            count = len(images_bin)
            if count > max_count:
                max_count = count
                best_dir = img_bin.parent
        except Exception as e:
            print(f"Error reading {img_bin}: {e}")
    if best_dir is None:
        raise RuntimeError("Could not find valid COLMAP model.")
    return best_dir


def has_colmap_model(sfm_dir: Path) -> bool:
    try:
        return any(p.name == "images.bin" for p in Path(sfm_dir).rglob("images.bin"))
    except Exception:
        return False


def export_transforms_json(images: Path, outputs: Path, sfm_sparse_dir: Path) -> None:
    cameras = read_cameras_binary(str(sfm_sparse_dir / "cameras.bin"))
    images_bin = read_images_binary(str(sfm_sparse_dir / "images.bin"))

    output_images_dir = outputs / "images"
    output_images_dir.mkdir(exist_ok=True, parents=True)

    import numpy as np

    frames = []
    for img in images_bin.values():
        src_img_path = images / img.name
        dst_img_path = output_images_dir / img.name
        if not dst_img_path.exists():
            shutil.copy2(src_img_path, dst_img_path)
        R = img.qvec2rotmat()
        t = img.tvec
        c2w = np.eye(4)
        c2w[:3, :3] = R.T
        c2w[:3, 3] = -R.T @ t
        c2w[0:3, 1:3] *= -1  # NeRF/3DGS convention
        frames.append({
            "file_path": f"images/{img.name}",
            "transform_matrix": c2w.tolist()
        })

    cam = list(cameras.values())[0]
    fx = cam.params[0]
    width = cam.width
    import math
    angle_x = 2 * math.atan(width / (2 * fx))

    out = {
        "camera_angle_x": float(angle_x),
        "frames": frames,
    }

    tf_path = outputs / "transforms.json"
    with open(tf_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote transforms.json and copied {len(frames)} images under {outputs}")


def load_json_if_exists(path: Path) -> Dict[str, Any]:
    if path.exists():
        try:
            with open(path, "r") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_json_atomic(data: Dict[str, Any], path: Path) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w") as f:
        json.dump(data, f, indent=2)
    tmp_path.replace(path)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run HLOC over datasets with fallback on num_matched")
    parser.add_argument("--root-dir", type=Path, default=Path("data"), help="Root folder of datasets (each with images/)")
    parser.add_argument("--outputs-root", type=Path, default=Path("outputs"), help="Where to write outputs per dataset")
    parser.add_argument("--extractor", type=str, default="superpoint_aachen", help="Extractor config name")
    parser.add_argument("--matcher", type=str, default="superpoint+lightglue", help="Matcher config name")
    parser.add_argument("--fallbacks", type=str, default="30,60,100", help="Comma-separated num_matched attempts")
    parser.add_argument("--mapper-options", type=str, default=None,
                        help='JSON string of COLMAP mapper options, e.g. \'{"init_max_error": 1}\'')
    parser.add_argument("--datasets", type=str, default=None,
                        help="Comma-separated dataset folder names to process (default: all)")
    parser.add_argument("--sequential-window", type=int, default=0,
                        help="If >0, use sequential pair selection with this window size instead of NetVLAD retrieval")
    parser.add_argument("--tuned", action="store_true",
                        help="Use tuned preset: NN-mutual matcher + COLMAP mapper overrides "
                             "(init_max_error=1, init_min_tri_angle=12, max_model_overlap=2, "
                             "ba_local_max_num_iterations=10)")
    args = parser.parse_args()

    # --tuned preset: override matcher and mapper options unless explicitly provided
    if args.tuned:
        if args.matcher == "superpoint+lightglue":
            args.matcher = "NN-mutual"
        if args.mapper_options is None:
            args.mapper_options = json.dumps({
                "init_max_error": 1,
                "init_min_tri_angle": 12,
                "max_model_overlap": 2,
                "ba_local_max_num_iterations": 10,
            })

    root_dir: Path = args.root_dir
    outputs_root: Path = args.outputs_root
    fallbacks: List[int] = [int(x) for x in str(args.fallbacks).split(',') if x]
    mapper_options: Dict[str, Any] = json.loads(args.mapper_options) if args.mapper_options else None
    dataset_filter = set(args.datasets.split(',')) if args.datasets else None

    sequential_window: int = args.sequential_window
    retrieval_conf = extract_features.confs["netvlad"]
    feature_conf = extract_features.confs[args.extractor]
    matcher_conf = match_features.confs[args.matcher]

    for dataset_dir in sorted(p for p in root_dir.iterdir() if p.is_dir()):
        if dataset_filter and dataset_dir.name not in dataset_filter:
            continue
        images = dataset_dir / "images"
        if not images.exists():
            continue

        # Skip datasets with too few images (gracefully)
        try:
            exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".ppm", ".pgm"}
            num_imgs = sum(1 for p in images.iterdir() if p.is_file() and p.suffix.lower() in exts)
        except Exception as e:
            print(f"{dataset_dir.name}: warning: failed to list images: {e}; skipping.")
            continue
        if num_imgs < 10:
            print(f"{dataset_dir.name}: skipping (only {num_imgs} images in images/; need >= 10).")
            continue

        dataset_name = dataset_dir.name
        outputs = outputs_root / dataset_name
        outputs.mkdir(parents=True, exist_ok=True)
        sfm_dir = outputs / "sparse" / "0"
        log_path = outputs / "timing_log.json"
        error_log_path = outputs / "error_log.txt"
        tf_json = outputs / "transforms.json"

        if tf_json.exists():
            print(f"{dataset_name}: transforms.json already exists, skipping.")
            continue

        print(f"{dataset_name}: processing...")
        timing: Dict[str, Any] = load_json_if_exists(log_path)

        # 1) Retrieval features (NetVLAD) – skipped in sequential mode
        if sequential_window > 0:
            retrieval_path = None
            print(f"{dataset_name}: sequential mode (window={sequential_window}), skipping NetVLAD retrieval.")
        elif "retrieval" not in timing:
            if HAS_CUDA:
                torch.cuda.synchronize()
                ev_s = torch.cuda.Event(enable_timing=True)
                ev_e = torch.cuda.Event(enable_timing=True)
                ev_s.record()
            w0 = time.perf_counter(); c0 = _cpu_time_seconds(); io0 = _proc_io_bytes()
            retrieval_path = extract_features.main(retrieval_conf, images, outputs)
            w1 = time.perf_counter(); c1 = _cpu_time_seconds(); io1 = _proc_io_bytes()
            gpu_t = None
            if HAS_CUDA:
                ev_e.record(); torch.cuda.synchronize(); gpu_t = ev_s.elapsed_time(ev_e) / 1000.0
            timing["retrieval"] = {
                "wall_time": w1 - w0,
                "cpu_time": c1 - c0,
                "gpu_time": gpu_t or 0.0,
                "io_read_bytes": max(0, io1["read_bytes"] - io0["read_bytes"]),
                "io_write_bytes": max(0, io1["write_bytes"] - io0["write_bytes"]),
            }
            save_json_atomic(timing, log_path)
        else:
            retrieval_path = outputs / f"{retrieval_conf['output']}.h5"
            print(f"{dataset_name}: retrieval already done.")

        # 2) Feature extraction – one time per dataset
        if "extraction" not in timing:
            if HAS_CUDA:
                torch.cuda.synchronize(); ev_s = torch.cuda.Event(enable_timing=True); ev_e = torch.cuda.Event(enable_timing=True); ev_s.record()
            w0 = time.perf_counter(); c0 = _cpu_time_seconds(); io0 = _proc_io_bytes()
            feature_path = extract_features.main(feature_conf, images, outputs)
            w1 = time.perf_counter(); c1 = _cpu_time_seconds(); io1 = _proc_io_bytes()
            gpu_t = None
            if HAS_CUDA:
                ev_e.record(); torch.cuda.synchronize(); gpu_t = ev_s.elapsed_time(ev_e) / 1000.0
            timing["extraction"] = {
                "wall_time": w1 - w0,
                "cpu_time": c1 - c0,
                "gpu_time": gpu_t or 0.0,
                "io_read_bytes": max(0, io1["read_bytes"] - io0["read_bytes"]),
                "io_write_bytes": max(0, io1["write_bytes"] - io0["write_bytes"]),
            }
            save_json_atomic(timing, log_path)
        else:
            feature_path = outputs / f"{feature_conf['output']}.h5"
            print(f"{dataset_name}: extraction already done.")

        # 3) Pairs + matching + reconstruction
        success = False
        last_err = None
        attempt_keys = [f"w{sequential_window}"] if sequential_window > 0 else [f"k{k}" for k in fallbacks]
        for attempt in attempt_keys:
            if sequential_window > 0:
                print(f"{dataset_name}: Sequential pairs (window={sequential_window})...")
                pairs_path = outputs / f"pairs-sequential-w{sequential_window}.txt"
            else:
                k = int(attempt[1:])
                print(f"{dataset_name}: Attempt with num_matched={k}...")
                pairs_path = outputs / f"pairs-netvlad-k{k}.txt"

            # 3.1) Pairs generation
            if HAS_CUDA:
                torch.cuda.synchronize(); ev_s = torch.cuda.Event(enable_timing=True); ev_e = torch.cuda.Event(enable_timing=True); ev_s.record()
            w0 = time.perf_counter(); c0 = _cpu_time_seconds(); io0 = _proc_io_bytes()
            if sequential_window > 0:
                _write_sequential_pairs(images, pairs_path, sequential_window)
            else:
                pairs_from_retrieval.main(retrieval_path, pairs_path, num_matched=k)
            w1 = time.perf_counter(); c1 = _cpu_time_seconds(); io1 = _proc_io_bytes()
            gpu_t = None
            if HAS_CUDA:
                ev_e.record(); torch.cuda.synchronize(); gpu_t = ev_s.elapsed_time(ev_e) / 1000.0
            timing[f"pairs_{attempt}"] = {
                "wall_time": w1 - w0,
                "cpu_time": c1 - c0,
                "gpu_time": gpu_t or 0.0,
                "io_read_bytes": max(0, io1["read_bytes"] - io0["read_bytes"]),
                "io_write_bytes": max(0, io1["write_bytes"] - io0["write_bytes"]),
            }
            save_json_atomic(timing, log_path)

            # 3.2) Matching (use features as name + export_dir to align with hloc API)
            if HAS_CUDA:
                torch.cuda.synchronize(); ev_s = torch.cuda.Event(enable_timing=True); ev_e = torch.cuda.Event(enable_timing=True); ev_s.record()
            w0 = time.perf_counter(); c0 = _cpu_time_seconds(); io0 = _proc_io_bytes()
            try:
                features_name = feature_conf["output"]
                match_path = match_features.main(matcher_conf, pairs_path, features_name, export_dir=outputs, overwrite=True)
            except Exception as e:
                last_err = e
                w1 = time.perf_counter(); c1 = _cpu_time_seconds(); io1 = _proc_io_bytes()
                if HAS_CUDA:
                    ev_e.record(); torch.cuda.synchronize()
                timing[f"matching_{attempt}"] = {
                    "wall_time": w1 - w0,
                    "cpu_time": c1 - c0,
                    "gpu_time": (ev_s.elapsed_time(ev_e) / 1000.0) if HAS_CUDA else 0.0,
                    "io_read_bytes": max(0, io1["read_bytes"] - io0["read_bytes"]),
                    "io_write_bytes": max(0, io1["write_bytes"] - io0["write_bytes"]),
                    "error": str(e),
                }
                save_json_atomic(timing, log_path)
                print(f"{dataset_name}: matching failed at {attempt}: {e}")
                continue
            # Record end CUDA event on success
            if HAS_CUDA:
                ev_e.record(); torch.cuda.synchronize()
            w1 = time.perf_counter(); c1 = _cpu_time_seconds(); io1 = _proc_io_bytes()
            gpu_t = (ev_s.elapsed_time(ev_e) / 1000.0) if HAS_CUDA else 0.0
            timing[f"matching_{attempt}"] = {
                "wall_time": w1 - w0,
                "cpu_time": c1 - c0,
                "gpu_time": gpu_t,
                "io_read_bytes": max(0, io1["read_bytes"] - io0["read_bytes"]),
                "io_write_bytes": max(0, io1["write_bytes"] - io0["write_bytes"]),
            }
            save_json_atomic(timing, log_path)

            # 3.3) Reconstruction
            if HAS_CUDA:
                torch.cuda.synchronize(); ev_s = torch.cuda.Event(enable_timing=True); ev_e = torch.cuda.Event(enable_timing=True); ev_s.record()
            w0 = time.perf_counter(); c0 = _cpu_time_seconds(); io0 = _proc_io_bytes()
            try:
                model = reconstruction.main(
                    sfm_dir,
                    images,
                    pairs_path,
                    feature_path,
                    match_path,
                    image_options={"camera_model": "PINHOLE"},
                    camera_mode=pycolmap.CameraMode.SINGLE,
                    mapper_options=mapper_options,
                )
                # Consider success only if a COLMAP model was actually written
                success = has_colmap_model(sfm_dir)
                if not success:
                    last_err = RuntimeError("Reconstruction finished but no COLMAP model was produced.")
            except Exception as e:
                last_err = e
                print(f"{dataset_name}: reconstruction failed at {attempt}: {e}")
            if HAS_CUDA:
                ev_e.record(); torch.cuda.synchronize()
            w1 = time.perf_counter(); c1 = _cpu_time_seconds(); io1 = _proc_io_bytes()
            gpu_t = (ev_s.elapsed_time(ev_e) / 1000.0) if HAS_CUDA else 0.0
            timing[f"reconstruction_{attempt}"] = {
                "wall_time": w1 - w0,
                "cpu_time": c1 - c0,
                "gpu_time": gpu_t,
                "io_read_bytes": max(0, io1["read_bytes"] - io0["read_bytes"]),
                "io_write_bytes": max(0, io1["write_bytes"] - io0["write_bytes"]),
                "success": success,
                "error": None if success else str(last_err),
            }
            save_json_atomic(timing, log_path)

            if success:
                break

        if not success:
            msg = f"{dataset_name}: all attempts failed; last error: {last_err}"
            print(msg)
            with open(error_log_path, "a") as ef:
                ef.write(msg + "\n")
            continue

        # Export transforms only when a model exists
        if has_colmap_model(sfm_dir):
            try:
                sfm_sparse_dir = find_largest_colmap_model(sfm_dir)
                export_transforms_json(images, outputs, sfm_sparse_dir)
            except Exception as e:
                msg = f"{dataset_name}: export_transforms_json failed: {e}\n{traceback.format_exc()}"
                print(msg)
                with open(error_log_path, "a") as ef:
                    ef.write(msg + "\n")
        else:
            msg = f"{dataset_name}: skipping export, no COLMAP model found after successful run."
            print(msg)
            with open(error_log_path, "a") as ef:
                ef.write(msg + "\n")


if __name__ == "__main__":
    main()
