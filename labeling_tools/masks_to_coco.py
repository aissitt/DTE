#!/usr/bin/env python3
"""COCO export from fixed-color component masks, with nearest-color fallback for edge pixels.

  - vectorized NumPy RLE encode
  - per-frame color presence filter (encode only labels present in that frame)
  - optional compressed RLE via pycocotools with --compressed_rle
  - nearest-color fallback for edge pixels within --color_tolerance (L1 distance)

Usage:
  python masks_to_coco.py \
    --mask_dir images/<SAT>/mask_color \
    --rgb_dir  images/<SAT>/rgb \
    --labels   labels_<SAT>.json \
    --out      images/<SAT>/annotations_coco_<SAT>.json \
    --fps 30 --video_name <SAT>
  # If you have pycocotools installed:
  # ... add --compressed_rle for even faster encode & smaller files
"""
import os, json, glob, argparse, datetime
from typing import Dict, Any, Tuple
from PIL import Image
import numpy as np

# ---------- RLE encoders ----------
def rle_encode_binary_mask_fast(mask_bool: np.ndarray) -> Dict[str, Any]:
    """Vectorized COCO uncompressed RLE (Fortran order).

    Counts alternate 0-runs / 1-runs, starting with the count of leading zeros;
    they sum to H*W.
    """
    H, W = mask_bool.shape
    v = np.asfortranarray(mask_bool.astype(np.uint8)).ravel(order='F')
    change_idx = np.flatnonzero(v[1:] != v[:-1]) + 1      # start of each new run
    run_starts = np.concatenate(([0], change_idx))
    run_lengths = np.diff(np.concatenate((run_starts, [len(v)])))
    # COCO RLE must start with a 0-count; prepend 0 if mask starts with 1
    if len(v) > 0 and v[0] == 1:
        run_lengths = np.concatenate(([0], run_lengths))
    return {"size": [H, W], "counts": run_lengths.tolist()}

def rle_encode_binary_mask_compressed(mask_bool: np.ndarray) -> Dict[str, Any]:
    """COCO compressed RLE via pycocotools (fast, compact)."""
    from pycocotools import mask as maskUtils
    m = np.asfortranarray(mask_bool.astype(np.uint8))
    rle = maskUtils.encode(m)                              # {'size':[H,W], 'counts': bytes}
    rle["counts"] = rle["counts"].decode("ascii")
    return rle

# ---------- utils ----------
def hex_to_rgb(hx: str) -> Tuple[int,int,int]:
    hx = hx.strip().lstrip("#").upper()
    return (int(hx[0:2],16), int(hx[2:4],16), int(hx[4:6],16))

def load_image_rgb(path: str) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"), dtype=np.uint8)

def rgb_to_code(img: np.ndarray) -> np.ndarray:
    """Pack RGB into 24-bit color codes uint32: (R<<16)|(G<<8)|B."""
    return (img[:,:,0].astype(np.uint32) << 16) | (img[:,:,1].astype(np.uint32) << 8) | img[:,:,2].astype(np.uint32)

# ---------- main ----------
def main():
    ap = argparse.ArgumentParser(description="COCO export from color masks (exact match + nearest-color fallback).")
    ap.add_argument("--mask_dir", required=True)
    ap.add_argument("--rgb_dir",  default="")
    ap.add_argument("--labels",   required=True, help="labels.json HEX -> {name, supercategory}")
    ap.add_argument("--out",      required=True)
    ap.add_argument("--pattern",  default="*.png")
    ap.add_argument("--bg",       default="000000", help="Background HEX to ignore")
    ap.add_argument("--fps",      type=float, default=30.0)
    ap.add_argument("--video_name", default="sequence_0001")
    ap.add_argument("--compressed_rle", action="store_true",
                    help="Use pycocotools compressed RLE (faster, smaller JSON)")
    ap.add_argument("--color_tolerance", type=int, default=10,
                    help="Max L1 distance for nearest-color fallback (0=exact only)")
    ap.add_argument("--mask_encoding", choices=["linear", "srgb"], default="linear",
                    help="srgb: the masks were written through the sRGB curve (inspection masks rendered "
                         "before the mask pass switched to the Raw view), so label colors are matched "
                         "after the same curve")
    ap.add_argument("--whole_object_name", default="",
                    help="If set, emit one extra annotation per frame whose mask is the union "
                         "of all per-component masks, under this category name (e.g. 'Jason-1').")
    ap.add_argument("--whole_object_supercategory", default="object",
                    help="Supercategory for the whole-object category (default: 'object').")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    # preserve file order unless explicit ids are provided
    labels_raw = json.load(open(args.labels, "r"))
    hex_order = [k.replace("#","").upper() for k in labels_raw.keys()]

    # build label entries, sorted by explicit id if present
    label_entries = []
    for idx, hx in enumerate(hex_order):
        info = labels_raw.get(hx, labels_raw.get(hx.lower(), {}))
        if not isinstance(info, dict): info = {}
        label_entries.append({
            "hex": hx,
            "name": info.get("name", f"color_{hx}"),
            "supercategory": info.get("supercategory", "component"),
            "order": idx,
            "id": info.get("id"),
            # kind / class / on_body / fused_group: lets coco_to_yolo_grouped.py choose a class set later without the labels file
            # target: which satellite in a multi-target frame, so each keeps its own body box
            "meta": {k: info[k] for k in ("kind", "class", "on_body", "fused_group", "target") if k in info},
        })

    has_explicit_ids = any(e.get("id") is not None for e in label_entries)
    if has_explicit_ids:
        # sort by explicit id, original order as tie-breaker
        label_entries.sort(key=lambda e: (int(e["id"]) if e["id"] is not None else 1_000_000, e["order"]))

    categories = []
    label_rgbs = []
    for i, ent in enumerate(label_entries, start=1):
        cat_id = int(ent["id"]) if ent["id"] is not None else i
        categories.append({"id": cat_id, "name": ent["name"], "supercategory": ent["supercategory"], **ent["meta"]})
        label_rgbs.append(hex_to_rgb(ent["hex"]))
    label_rgbs = np.array(label_rgbs, dtype=np.uint16)  # Kx3
    if args.mask_encoding == "srgb":
        x = label_rgbs.astype(np.float64) / 255.0
        y = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)
        label_rgbs = np.clip(np.rint(y * 255.0), 0, 255).astype(np.uint16)

    whole_object_cat_id = None
    if args.whole_object_name:
        existing_ids = [c["id"] for c in categories]
        whole_object_cat_id = (max(existing_ids) + 1) if existing_ids else 1
        categories.append({
            "id": whole_object_cat_id,
            "name": args.whole_object_name,
            "supercategory": args.whole_object_supercategory,
        })

    # packed 24-bit color codes + code->category-id lookup
    label_codes = (label_rgbs[:,0].astype(np.uint32) << 16) | (label_rgbs[:,1].astype(np.uint32) << 8) | label_rgbs[:,2].astype(np.uint32)
    code_to_catid = {int(code): categories[idx]["id"] for idx, code in enumerate(label_codes)}

    bg_code = int((hex_to_rgb(args.bg)[0] << 16) | (hex_to_rgb(args.bg)[1] << 8) | hex_to_rgb(args.bg)[2])
    bg_rgb = np.array(hex_to_rgb(args.bg), dtype=np.int16)
    color_tol = args.color_tolerance
    _label_rgbs_i16 = label_rgbs.astype(np.int16)  # K×3, for nearest-color fallback

    # frame lists
    mask_paths = sorted(glob.glob(os.path.join(args.mask_dir, args.pattern)))
    if not mask_paths:
        raise SystemExit(f"No masks in {args.mask_dir} matching {args.pattern}")

    if args.rgb_dir:
        rgb_paths = sorted(glob.glob(os.path.join(args.rgb_dir, args.pattern)))
        if rgb_paths:
            n = min(len(mask_paths), len(rgb_paths))
            mask_paths = mask_paths[:n]
            rgb_paths  = rgb_paths[:n]
        else:
            rgb_paths = []
    else:
        rgb_paths = []

    # COCO root
    now = datetime.datetime.utcnow().isoformat()
    coco = {
        "info": {
            "year": datetime.datetime.utcnow().year,
            "version": "1.0",
            "description": "COCO from fixed-color masks (fast exact match)",
            "date_created": now,
            "contributor": "masks_to_coco.py",
            "url": ""
        },
        "licenses": [],
        "categories": categories,
        "images": [],
        "annotations": [],
        # fps is the real capture cadence, which for a subsampled ephemeris run is
        # well below 1 (e.g. 0.05 = one frame per 20 s) - keep it a float
        "videos": [{"id": 1, "name": args.video_name, "fps": args.fps}],
    }

    # choose encoder
    if args.compressed_rle:
        try:
            encode = rle_encode_binary_mask_compressed
            print("[RLE] Using pycocotools compressed RLE")
        except Exception:
            print("[RLE] pycocotools not available; falling back to vectorized uncompressed RLE")
            encode = rle_encode_binary_mask_fast
    else:
        encode = rle_encode_binary_mask_fast

    next_ann_id = 1

    total_snapped = 0

    for idx, mpath in enumerate(mask_paths, start=1):
        m = load_image_rgb(mpath)
        H, W = m.shape[:2]
        codes = rgb_to_code(m)

        # --- nearest-color fallback for edge pixels ---
        if color_tol > 0:
            label_code_set = set(code_to_catid.keys()) | {bg_code}
            unknown_mask = np.ones((H, W), dtype=bool)
            for lc in label_code_set:
                unknown_mask &= (codes != lc)
            n_unknown = int(unknown_mask.sum())
            if n_unknown > 0:
                unk_pixels = m[unknown_mask].astype(np.int16)  # N×3
                # L1 distance to each label color: N×K
                dists = np.abs(unk_pixels[:, None, :] - _label_rgbs_i16[None, :, :]).sum(axis=2)
                best_idx = dists.argmin(axis=1)  # N
                best_dist = dists[np.arange(len(best_idx)), best_idx]  # N
                within_tol = best_dist <= color_tol
                if within_tol.any():
                    bg_dist = np.abs(unk_pixels - bg_rgb[None, :]).sum(axis=1)
                    # only snap if closer to a label than to background
                    closer_to_label = best_dist <= bg_dist
                    snap = within_tol & closer_to_label
                    if snap.any():
                        snap_codes = label_codes[best_idx[snap]]
                        unk_positions = np.where(unknown_mask)
                        snap_rows = unk_positions[0][snap]
                        snap_cols = unk_positions[1][snap]
                        codes[snap_rows, snap_cols] = snap_codes
                        total_snapped += int(snap.sum())

        # prefer the RGB filename when available
        if rgb_paths:
            file_name = os.path.relpath(rgb_paths[idx-1], start=os.path.dirname(args.out) or ".")
        else:
            file_name = os.path.relpath(mpath, start=os.path.dirname(args.out) or ".")

        coco["images"].append({
            "id": idx, "file_name": file_name.replace("\\","/"),
            "width": int(W), "height": int(H),
            "video_id": 1, "frame_id": idx
        })

        # which label colors are actually present this frame (drop bg and unknowns)
        present_codes = np.unique(codes)
        present_label_codes = [int(c) for c in present_codes if (c != bg_code) and (int(c) in code_to_catid)]

        union_bool = (
            np.zeros((H, W), dtype=bool)
            if whole_object_cat_id is not None
            else None
        )
        for code in present_label_codes:
            cat_id = code_to_catid[code]
            mask_bool = (codes == code)
            rle  = encode(mask_bool)
            area = int(mask_bool.sum())
            if area == 0:
                continue
            ys, xs = np.where(mask_bool)
            x0, x1 = int(xs.min()), int(xs.max())
            y0, y1 = int(ys.min()), int(ys.max())
            bbox = [x0, y0, x1 - x0 + 1, y1 - y0 + 1]

            coco["annotations"].append({
                "id": next_ann_id,
                "image_id": idx,
                "category_id": cat_id,
                "segmentation": rle,
                "area": area,
                "bbox": bbox,
                "iscrowd": 0,
                "track_id": cat_id,  # stable per label
                "video_id": 1
            })
            next_ann_id += 1
            if union_bool is not None:
                union_bool |= mask_bool

        if union_bool is not None and union_bool.any():
            u_rle  = encode(union_bool)
            u_area = int(union_bool.sum())
            u_ys, u_xs = np.where(union_bool)
            u_x0, u_x1 = int(u_xs.min()), int(u_xs.max())
            u_y0, u_y1 = int(u_ys.min()), int(u_ys.max())
            u_bbox = [u_x0, u_y0, u_x1 - u_x0 + 1, u_y1 - u_y0 + 1]
            coco["annotations"].append({
                "id": next_ann_id,
                "image_id": idx,
                "category_id": whole_object_cat_id,
                "segmentation": u_rle,
                "area": u_area,
                "bbox": u_bbox,
                "iscrowd": 0,
                "track_id": whole_object_cat_id,
                "video_id": 1
            })
            next_ann_id += 1

        if idx % 50 == 0 or idx == len(mask_paths):
            print(f"  - processed frame {idx}/{len(mask_paths)}")

    with open(args.out, "w") as f:
        json.dump(coco, f, indent=2)
    print(f"[DONE] Wrote COCO: {args.out}")
    print(f"  images: {len(coco['images'])}, annotations: {len(coco['annotations'])}, categories: {len(coco['categories'])}")
    print(f"  encoder: {'compressed' if args.compressed_rle else 'uncompressed (vectorized)'}")
    if color_tol > 0:
        print(f"  nearest-color snapped: {total_snapped} pixels (tolerance={color_tol})")

if __name__ == "__main__":
    main()
