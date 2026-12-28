"""YOLO-format image/label loading for enhancer training.

Expects the Ultralytics layout produced by its VisDrone.yaml auto-download:
  <root>/images/*.jpg  and  <root>/labels/*.txt  (class cx cy w h, normalised)
"""
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def mean_luma(img_np):
    """BT.601 mean luma of an RGB uint8 image, in [0,1]."""
    f = img_np.astype(np.float32) / 255.0
    return float((0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]).mean())


def label_path(img_path):
    p = Path(img_path)
    parts = list(p.parts)
    idx = len(parts) - 1 - parts[::-1].index("images")
    parts[idx] = "labels"
    return Path(*parts).with_suffix(".txt")


def read_labels(img_path):
    lp = label_path(img_path)
    if not lp.exists() or lp.stat().st_size == 0:
        return np.zeros((0, 5), np.float32)
    return np.loadtxt(lp, ndmin=2, dtype=np.float32)


def list_images(root):
    return sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in IMG_EXT)


class DaytimeCrops(Dataset):
    """Random crops of clean daytime images + their box masks and boxes.

    Images with mean luma < min_luma are excluded (paper Sec. 4.1) so the
    clean feature targets are genuinely well exposed.
    """

    def __init__(self, img_dir, crop=640, min_luma=0.20, file_list=None, cache_luma=None):
        paths = [Path(p) for p in open(file_list).read().split()] if file_list else list_images(img_dir)
        self.crop = crop
        if min_luma > 0:
            luma = cache_luma or {}
            keep = []
            for p in paths:
                l = luma.get(str(p))
                if l is None:
                    l = mean_luma(np.asarray(Image.open(p).convert("RGB").reduce(4)))
                if l >= min_luma:
                    keep.append(p)
            print(f"[DaytimeCrops] kept {len(keep)}/{len(paths)} images with luma >= {min_luma}")
            paths = keep
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        p = self.paths[i]
        img = np.asarray(Image.open(p).convert("RGB"))
        h, w = img.shape[:2]
        lab = read_labels(p)  # (N,5) cls cx cy bw bh normalised
        boxes = np.zeros((len(lab), 4), np.float32)
        if len(lab):
            boxes[:, 0] = (lab[:, 1] - lab[:, 3] / 2) * w
            boxes[:, 1] = (lab[:, 2] - lab[:, 4] / 2) * h
            boxes[:, 2] = (lab[:, 1] + lab[:, 3] / 2) * w
            boxes[:, 3] = (lab[:, 2] + lab[:, 4] / 2) * h

        c = self.crop
        if h < c or w < c:  # pad small images
            pad = np.zeros((max(h, c), max(w, c), 3), np.uint8)
            pad[:h, :w] = img
            img, h, w = pad, pad.shape[0], pad.shape[1]
        y0, x0 = random.randint(0, h - c), random.randint(0, w - c)
        img = img[y0:y0 + c, x0:x0 + c]
        if random.random() < 0.5:
            img = img[:, ::-1]
            boxes[:, [0, 2]] = w - boxes[:, [2, 0]]
            x0 = w - x0 - c

        boxes[:, [0, 2]] -= x0
        boxes[:, [1, 3]] -= y0
        boxes = boxes.clip(0, c)
        valid = (boxes[:, 2] - boxes[:, 0] > 1) & (boxes[:, 3] - boxes[:, 1] > 1)
        boxes, cls = boxes[valid], lab[valid, 0] if len(lab) else np.zeros(0, np.float32)

        mask = np.zeros((1, c, c), np.float32)
        for x1, y1, x2, y2 in boxes.astype(int):
            mask[0, y1:y2 + 1, x1:x2 + 1] = 1.0

        xywhn = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2 / c, (boxes[:, 1] + boxes[:, 3]) / 2 / c,
                          (boxes[:, 2] - boxes[:, 0]) / c, (boxes[:, 3] - boxes[:, 1]) / c], 1) \
            if len(boxes) else np.zeros((0, 4), np.float32)
        x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0
        return x, torch.from_numpy(mask), torch.from_numpy(cls.astype(np.float32)), \
            torch.from_numpy(xywhn.astype(np.float32))


def collate(batch):
    xs, masks, clss, boxes = zip(*batch)
    idx = torch.cat([torch.full((len(c),), i, dtype=torch.float32) for i, c in enumerate(clss)])
    return torch.stack(xs), torch.stack(masks), idx, torch.cat(clss), torch.cat(boxes)
