"""
Split COLMAP sparse reconstruction into train/test sets.
Every 8th registered image goes to test (sorted by name).

Usage:
    python split_colmap.py --scene_dir <hloc output>/<regime>/<scene>

Creates:
    {scene_dir}/sparse/0/train_images.txt
    {scene_dir}/sparse/0/test_images.txt

These lists can be used to verify consistency across all 5 splatting
methods (each of which implements its own every-8th-frame split via --eval).
"""
import argparse
import struct
from pathlib import Path


def read_images_binary(path):
    """Read COLMAP images.bin -> dict of {image_id: image_name}."""
    images = {}
    with open(path, "rb") as f:
        num_images = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_images):
            image_id = struct.unpack("<I", f.read(4))[0]
            f.read(7 * 8)  # skip pose (qw, qx, qy, qz, tx, ty, tz)
            camera_id = struct.unpack("<I", f.read(4))[0]
            name_chars = []
            while True:
                c = f.read(1)
                if c == b"\x00":
                    break
                name_chars.append(c.decode("utf-8"))
            name = "".join(name_chars)
            num_points2D = struct.unpack("<Q", f.read(8))[0]
            f.read(num_points2D * (8 + 8 + 8))  # x, y, point3D_id
            images[image_id] = name
    return images


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene_dir", type=str, required=True)
    parser.add_argument("--test_every", type=int, default=8)
    args = parser.parse_args()

    scene = Path(args.scene_dir)
    images_bin = scene / "sparse" / "0" / "images.bin"
    assert images_bin.exists(), f"Not found: {images_bin}"

    images = read_images_binary(images_bin)
    sorted_names = sorted(images.values())

    train_names = []
    test_names = []
    for i, name in enumerate(sorted_names):
        if i % args.test_every == 0:
            test_names.append(name)
        else:
            train_names.append(name)

    out_dir = scene / "sparse" / "0"
    (out_dir / "train_images.txt").write_text("\n".join(train_names) + "\n")
    (out_dir / "test_images.txt").write_text("\n".join(test_names) + "\n")

    print(f"Total registered: {len(sorted_names)}")
    print(f"Split: {len(train_names)} train, {len(test_names)} test "
          f"(every {args.test_every}th frame)")
    print(f"Written to: {out_dir}")


if __name__ == "__main__":
    main()
