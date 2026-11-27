#!/usr/bin/env python3
"""Pool multiple sequences from images/<SEQ>/ into one train/val/test YOLO dataset.

Expected per sequence:
  images/<SEQ>/rgb/                  # source images
  images/<SEQ>/labels_det_grouped/   # YOLO bbox labels with merged classes
  images/<SEQ>/classes_grouped.txt   # one name per merged class index (required)

Output (under --out):
  <out>/
    images/{train,val,test}/
    labels/{train,val,test}/
    dataset.yaml

Frames without a label file get an empty .txt (valid negative). A trailing
track_id on a label line is harmless; YOLO trainers ignore it.
"""

import argparse
import random
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

def read_class_names(seq_dir: Path) -> List[str]:
    p = seq_dir / "classes_grouped.txt"
    if not p.exists():
        raise FileNotFoundError(f"Missing classes_grouped.txt in {seq_dir}")
    names = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip() != ""]
    if not names:
        raise ValueError(f"classes_grouped.txt in {seq_dir} is empty")
    return names

def verify_consistent_names(all_names: List[List[str]]) -> List[str]:
    """Return the shared class-name list, raising if sequences disagree."""
    base = all_names[0]
    for i, names in enumerate(all_names[1:], start=2):
        if names != base:
            raise ValueError(
                "Inconsistent classes_grouped.txt across sequences.\n"
                f"Sequence #{i} names differ.\n"
                "Make sure your grouping rules produce the same class list everywhere."
            )
    return base

def collect_pairs(seq_dir: Path) -> List[Tuple[Path, Path]]:
    """Return list of (image_path, label_path) for this sequence."""
    rgb_dir = seq_dir / "rgb"
    lab_dir = seq_dir / "labels_det_grouped"
    pairs: List[Tuple[Path, Path]] = []
    if not rgb_dir.is_dir():
        return pairs
    if not lab_dir.is_dir():
        print(f"[WARN] {seq_dir} has no labels_det_grouped/, treating all as negatives.")
    label_map = {p.stem.lower(): p for p in (lab_dir.glob("*.txt") if lab_dir.is_dir() else [])}
    for img in sorted(rgb_dir.rglob("*")):
        if img.suffix.lower() in IMG_EXTS and img.is_file():
            lab = label_map.get(img.stem.lower(), None)
            pairs.append((img, lab))
    return pairs

def split_items(items: List, splits: Tuple[float,float,float], by_sequence: bool, seed: int) -> Dict[str, List]:
    """Split items into train/val/test. If by_sequence, items is a list of per-seq lists."""
    random.seed(seed)
    if by_sequence:
        # items: List[List[pairs]]
        random.shuffle(items)
        n = len(items)
        n_train = int(round(splits[0] * n))
        n_val   = int(round(splits[1] * n))
        train_seqs = items[:n_train]
        val_seqs   = items[n_train:n_train+n_val]
        test_seqs  = items[n_train+n_val:]
        return {
            "train": [p for seq in train_seqs for p in seq],
            "val":   [p for seq in val_seqs for p in seq],
            "test":  [p for seq in test_seqs for p in seq],
        }
    else:
        # items: List[pairs]
        items = items[:]
        random.shuffle(items)
        n = len(items)
        n_train = int(round(splits[0] * n))
        n_val   = int(round(splits[1] * n))
        return {
            "train": items[:n_train],
            "val":   items[n_train:n_train+n_val],
            "test":  items[n_train+n_val:],
        }

def ensure_empty_label(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text("", encoding="utf-8")

def place_pair(img: Path, lab: Path, out_img: Path, out_lab: Path, symlink: bool):
    out_img.parent.mkdir(parents=True, exist_ok=True)
    out_lab.parent.mkdir(parents=True, exist_ok=True)
    if symlink:
        try:
            if out_img.exists():
                out_img.unlink()
            out_img.symlink_to(img.resolve())
        except Exception:
            shutil.copy2(img, out_img)
    else:
        shutil.copy2(img, out_img)

    if lab and lab.exists():
        if symlink:
            try:
                if out_lab.exists():
                    out_lab.unlink()
                out_lab.symlink_to(lab.resolve())
            except Exception:
                shutil.copy2(lab, out_lab)
        else:
            shutil.copy2(lab, out_lab)
    else:
        # create empty label for negatives
        ensure_empty_label(out_lab)

def write_dataset_yaml(out_root: Path, names: List[str], rel: bool):
    data = []
    data.append(f"path: {out_root.resolve()}")
    images_dir = "images"
    data.append(f"train: {images_dir}/train")
    data.append(f"val: {images_dir}/val")
    if (out_root / "images/test").exists():
        data.append(f"test: {images_dir}/test")
    data.append(f"nc: {len(names)}")
    data.append("names:")
    for i, n in enumerate(names):
        safe = n.replace("'", "\\'")
        data.append(f"  {i}: '{safe}'")
    (out_root / "dataset.yaml").write_text("\n".join(data) + "\n", encoding="utf-8")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, default="images", help="Parent folder with sequence subfolders.")
    ap.add_argument("--out", type=str, default="dataset", help="Output dataset root.")
    ap.add_argument("--split", type=float, nargs=3, default=[0.9, 0.1, 0.0],
                    help="Train/Val/Test fractions (sum≈1.0).")
    ap.add_argument("--by-sequence", action="store_true",
                    help="Split by whole sequences (keep frames from a seq in one split).")
    ap.add_argument("--seed", type=int, default=42, help="Random seed.")
    ap.add_argument("--symlink", action="store_true",
                    help="Symlink instead of copy (falls back to copy on unsupported FS).")
    args = ap.parse_args()

    root = Path(args.root)
    out_root = Path(args.out)
    (out_root / "images/train").mkdir(parents=True, exist_ok=True)
    (out_root / "labels/train").mkdir(parents=True, exist_ok=True)
    (out_root / "images/val").mkdir(parents=True, exist_ok=True)
    (out_root / "labels/val").mkdir(parents=True, exist_ok=True)
    if args.split[2] > 0:
        (out_root / "images/test").mkdir(parents=True, exist_ok=True)
        (out_root / "labels/test").mkdir(parents=True, exist_ok=True)

    # read & verify class names
    all_names_lists: List[List[str]] = []
    seq_dirs = [p for p in root.iterdir() if p.is_dir()]
    for sd in sorted(seq_dirs):
        try:
            all_names_lists.append(read_class_names(sd))
        except Exception as e:
            # no classes_grouped.txt -> sequence not converted yet, skip it
            print(f"[SKIP] {sd.name}: {e}")
    if not all_names_lists:
        raise RuntimeError("No sequences with classes_grouped.txt found.")
    names = verify_consistent_names(all_names_lists)

    # collect pairs
    per_seq_pairs: List[List[Tuple[Path, Path]]] = []
    flat_pairs: List[Tuple[Path, Path]] = []
    for sd in sorted(seq_dirs):
        pairs = collect_pairs(sd)
        if not pairs:
            print(f"[WARN] {sd.name}: no images found under rgb/")
            continue
        per_seq_pairs.append(pairs)
        flat_pairs.extend(pairs)

    if not flat_pairs:
        raise RuntimeError("No images discovered across sequences.")

    # split
    if args.by_sequence:
        split = split_items(per_seq_pairs, tuple(args.split), by_sequence=True, seed=args.seed)
    else:
        split = split_items(flat_pairs, tuple(args.split), by_sequence=False, seed=args.seed)

    # place files
    for split_name, items in split.items():
        for img, lab in items:
            rel_name = f"{img.parent.parent.name}_{img.name}"  # prefix with seq name to keep filenames unique
            out_img = out_root / "images" / split_name / rel_name
            out_lab = out_root / "labels" / split_name / (Path(rel_name).with_suffix(".txt").name)
            place_pair(img, lab, out_img, out_lab, symlink=args.symlink)

    # dataset.yaml
    write_dataset_yaml(out_root, names, rel=True)
    print(f"\n✅ Done. YOLO dataset at: {out_root.resolve()}")
    print(f"  - images/train, labels/train: {len(split['train'])} items")
    print(f"  - images/val,   labels/val:   {len(split['val'])} items")
    if 'test' in split:
        print(f"  - images/test,  labels/test:  {len(split['test'])} items")
    print(f"  - dataset.yaml with nc={len(names)}")


if __name__ == "__main__":
    main()
