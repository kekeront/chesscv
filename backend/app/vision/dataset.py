"""YOLO-format dataset loader for chess pieces.

Expected layout:

    data/chess/
      images/train/IMG_0001.jpg
      images/val/IMG_0050.jpg
      labels/train/IMG_0001.txt   # one row per box: "<cls> <cx> <cy> <w> <h>" (normalized)
      labels/val/IMG_0050.txt

Class IDs in the label files MUST match `app.vision.classes.PIECE_CLASSES` ordering.
"""

from __future__ import annotations

import random
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

from .model import INPUT_SIZE, GroundTruth

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


class ChessYoloDataset(Dataset[tuple[Tensor, GroundTruth]]):
    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        input_size: int = INPUT_SIZE,
        augment: bool = True,
    ) -> None:
        root_path = Path(root)
        self.img_dir = root_path / "images" / split
        self.lbl_dir = root_path / "labels" / split
        if not self.img_dir.is_dir():
            raise FileNotFoundError(f"Missing image dir: {self.img_dir}")
        self.images = sorted(
            p for p in self.img_dir.iterdir() if p.suffix.lower() in IMG_EXTS
        )
        self.input_size = input_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[Tensor, GroundTruth]:
        img_path = self.images[idx]
        lbl_path = self.lbl_dir / (img_path.stem + ".txt")

        img = Image.open(img_path).convert("RGB")
        boxes = _read_yolo_label(lbl_path)

        if self.augment and random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            if boxes.size:
                boxes[:, 1] = 1.0 - boxes[:, 1]  # flip cx

        img = img.resize((self.input_size, self.input_size), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()

        if boxes.size:
            cls_t = torch.from_numpy(boxes[:, 0].astype(np.int64))
            box_t = torch.from_numpy(boxes[:, 1:5].astype(np.float32))
        else:
            cls_t = torch.zeros(0, dtype=torch.long)
            box_t = torch.zeros(0, 4, dtype=torch.float32)
        return tensor, GroundTruth(cls=cls_t, cxcywh=box_t)


def _read_yolo_label(path: Path) -> np.ndarray:
    if not path.is_file():
        return np.zeros((0, 5), dtype=np.float32)
    rows: list[list[float]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            rows.append([float(p) for p in parts])
    return np.asarray(rows, dtype=np.float32) if rows else np.zeros((0, 5), dtype=np.float32)


def collate_detection(
    batch: list[tuple[Tensor, GroundTruth]],
) -> tuple[Tensor, list[GroundTruth]]:
    imgs = torch.stack([b[0] for b in batch], dim=0)
    gts = [b[1] for b in batch]
    return imgs, gts


def iterate_batches(
    dataset: Dataset[tuple[Tensor, GroundTruth]],
    batch_size: int,
    shuffle: bool = True,
) -> Iterator[tuple[Tensor, list[GroundTruth]]]:
    n = len(dataset)  # type: ignore[arg-type]
    indices = list(range(n))
    if shuffle:
        random.shuffle(indices)
    for start in range(0, n, batch_size):
        batch_idx = indices[start : start + batch_size]
        batch = [dataset[i] for i in batch_idx]
        yield collate_detection(batch)
