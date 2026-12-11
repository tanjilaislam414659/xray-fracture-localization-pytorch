import hashlib
import json
import random

import numpy as np
import torch
from torch.utils.data import Dataset

from .imaging import Letterbox


def read_manifest(index):
    raw = (index / "manifest.json").read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


class FractureSet(Dataset):
    def __init__(self, manifest, index, split, mode, limit=None):
        self.size = manifest["size"]
        rows = [row for row in manifest["records"] if row["split"] == split]
        if limit is not None:
            random.Random(138).shuffle(rows)
            positives = [row for row in rows if row["fractured"]]
            negatives = [row for row in rows if not row["fractured"]]
            rows = positives[:limit // 2] + negatives[:limit - limit // 2]
        self.rows = rows
        self.cache = np.load(index / f"{mode}.npy", mmap_mode="r")
        if self.cache.shape[1:] != (self.size, self.size):
            raise ValueError("Cache dimensions and manifest disagree. Run fracture.prepare.")
        self.training = split == "train"
        self.mappings = [Letterbox.fit(row["width"], row["height"], self.size) for row in rows]
        self.boxes = [mapping.forward(row["boxes"]).astype(np.float32)
                      for mapping, row in zip(self.mappings, rows, strict=True)]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row, mapping = self.rows[index], self.mappings[index]
        gray = self.cache[row["cache_index"]]
        boxes = self.boxes[index]
        if self.training and torch.rand(()).item() < 0.5:
            gray = gray[:, ::-1]
            boxes = boxes.copy()
            boxes[:, [0, 2]] = self.size - boxes[:, [2, 0]]
        return gray, boxes, mapping, row["image_id"]


def collate(batch):
    images, boxes, mappings, ids = zip(*batch, strict=True)
    return torch.from_numpy(np.stack(images))[:, None], boxes, mappings, ids
