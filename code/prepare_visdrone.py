"""Unzip VisDrone2019-DET archives and convert annotations to YOLO format.

  python prepare_visdrone.py ../datasets/VisDrone

Annotation rows: left,top,width,height,score,category,truncation,occlusion.
score == 0 marks 'ignored regions' (skipped); categories 1..10 map to classes 0..9;
category 11 ('others') lies outside the 10 benchmark classes and is skipped.
Writes ../datasets/VisDrone/VisDrone.yaml.
"""
import sys
import zipfile
from pathlib import Path

import yaml
from PIL import Image

NAMES = ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"]


def convert(split_dir):
    ann_dir, img_dir, lab_dir = split_dir / "annotations", split_dir / "images", split_dir / "labels"
    lab_dir.mkdir(exist_ok=True)
    n_img = n_box = 0
    for ann in sorted(ann_dir.glob("*.txt")):
        img = img_dir / (ann.stem + ".jpg")
        w, h = Image.open(img).size
        lines = []
        for row in ann.read_text().strip().splitlines():
            r = [x for x in row.strip().split(",") if x != ""]
            if len(r) < 6 or r[4] == "0":
                continue
            cat = int(r[5])
            if not 1 <= cat <= 10:
                continue
            x, y, bw, bh = map(float, r[:4])
            if bw <= 0 or bh <= 0:
                continue
            lines.append(f"{cat - 1} {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}")
        (lab_dir / ann.name).write_text("\n".join(lines) + ("\n" if lines else ""))
        n_img += 1; n_box += len(lines)
    return n_img, n_box


def main():
    root = Path(sys.argv[1]).resolve()
    stats = {}
    for z in sorted(root.glob("VisDrone2019-DET-*.zip")):
        target = root / z.stem
        if not (target / "images").exists():
            print("unzipping", z.name)
            zipfile.ZipFile(z).extractall(root)
        stats[z.stem] = convert(target)
        print(z.stem, "images=%d boxes=%d" % stats[z.stem])
    cfg = {"path": str(root), "train": "VisDrone2019-DET-train/images", "val": "VisDrone2019-DET-val/images",
           "test": "VisDrone2019-DET-test-dev/images", "names": {i: n for i, n in enumerate(NAMES)}}
    yaml.safe_dump(cfg, open(root / "VisDrone.yaml", "w"), sort_keys=False)
    yaml.safe_dump({k: {"images": v[0], "boxes": v[1]} for k, v in stats.items()},
                   open(root / "stats.yaml", "w"))


if __name__ == "__main__":
    main()
