#!/usr/bin/env python3
"""Contact sheet for a render_earth_lookdev.py output dir: EPIC photo beside each
render, then the far and low-orbit views. Writes <dir>/sheet.png."""
import sys
import glob
import os
from PIL import Image, ImageDraw

out = sys.argv[1]
ref_dir = sys.argv[2]
tile = 320
tiles = []
for p in sorted(glob.glob(os.path.join(out, "epic", "dte_lookdev_*.png"))):
    ident = os.path.basename(p)[len("dte_lookdev_"):-4]
    ref = glob.glob(os.path.join(ref_dir, f"*{ident}*"))
    if ref:
        tiles.append(("EPIC " + ident, ref[0]))
    tiles.append(("DTE " + ident, p))
for p in sorted(glob.glob(os.path.join(out, "views", "*.png"))):
    tiles.append((os.path.basename(p)[:-4], p))
cols = 4
rows = (len(tiles) + cols - 1) // cols
sheet = Image.new("RGB", (cols * tile, rows * tile))
draw = ImageDraw.Draw(sheet)
for i, (label, p) in enumerate(tiles):
    im = Image.open(p).convert("RGB")
    im.thumbnail((tile, tile))
    x, y = (i % cols) * tile, (i // cols) * tile
    sheet.paste(im, (x + (tile - im.width) // 2, y + (tile - im.height) // 2))
    draw.text((x + 4, y + 4), label, fill=(255, 255, 0))
sheet.save(os.path.join(out, "sheet.png"))
print("sheet", os.path.join(out, "sheet.png"))
