"""Contact sheets of night candidates sorted by luma (brightest first) for manual verification.
  python tools_contact_by_luma.py ../splits/VD-Night-Real 0.20
"""
import csv
import sys
from pathlib import Path

from PIL import Image, ImageDraw

root, tau = Path(sys.argv[1]), float(sys.argv[2])
rows = sorted(((p, float(l)) for p, l in csv.reader(open(root / "luma.csv")) if float(l) < tau), key=lambda r: -r[1])
cols, tw, th = 8, 220, 124
for k in range(0, len(rows), 64):
    chunk = rows[k:k + 64]
    sheet = Image.new("RGB", (cols * tw, ((len(chunk) + cols - 1) // cols) * (th + 14)), "white")
    d = ImageDraw.Draw(sheet)
    for j, (p, l) in enumerate(chunk):
        im = Image.open(p).convert("RGB").resize((tw, th))
        x, y = (j % cols) * tw, (j // cols) * (th + 14)
        sheet.paste(im, (x, y)); d.text((x + 2, y + th), f"{k + j}: {Path(p).stem[-12:]} L={l:.3f}", fill="black")
    sheet.save(root / f"byluma_{k // 64:02d}.jpg", quality=85)
print(len(rows), "candidates")
