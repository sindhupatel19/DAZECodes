"""Helpers for writing YOLO-format evaluation splits + Ultralytics dataset yaml."""
import shutil
from pathlib import Path

import yaml

VISDRONE_NAMES = ["pedestrian", "people", "bicycle", "car", "van", "truck",
                  "tricycle", "awning-tricycle", "bus", "motor"]


def copy_label(src_img, dst_img):
    from daze.data import label_path
    src, dst = label_path(src_img), label_path(dst_img)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.exists():
        shutil.copy(src, dst)
    else:
        dst.write_text("")


def write_yaml(split_root, names=VISDRONE_NAMES, yaml_path=None):
    """Dataset yaml whose train and val both point at <split_root>/images
    (only val is used for evaluation)."""
    split_root = Path(split_root).resolve()
    cfg = {"path": str(split_root), "train": "images", "val": "images",
           "names": {i: n for i, n in enumerate(names)}}
    yaml_path = Path(yaml_path or split_root / "data.yaml")
    yaml.safe_dump(cfg, open(yaml_path, "w"), sort_keys=False)
    return yaml_path
