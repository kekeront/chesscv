"""Dataset loader for board-corner keypoint regression.

Expected layout:

    data/board/
      images/train/IMG_0001.jpg
      images/val/IMG_0050.jpg
      labels/train/IMG_0001.txt   # one line: "tl_x tl_y tr_x tr_y br_x br_y bl_x bl_y" normalized
      labels/val/IMG_0050.txt

All coordinates are in normalized [0, 1] image space, ordered TL, TR, BR, BL.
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

from .board_cnn import INPUT_SIZE, NUM_OUTPUTS

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


class BoardCornerDataset(Dataset[tuple[Tensor, Tensor]]):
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

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor]:
        img_path = self.images[idx]
        lbl_path = self.lbl_dir / (img_path.stem + ".txt")

        img = Image.open(img_path).convert("RGB")
        corners = _read_corners(lbl_path)
        if corners.size != NUM_OUTPUTS:
            raise ValueError(
                f"Expected {NUM_OUTPUTS} values in {lbl_path}, got {corners.size}"
            )

        # --- Augmentation ---
        if self.augment:
            # Horizontal flip: x -> 1-x; swap TL/TR and BL/BR.
            if random.random() < 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
                corners = _flip_h(corners)
            # Photometric: small color jitter (no geometric change).
            img = _color_jitter(img)

        img = img.resize((self.input_size, self.input_size), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        x = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
        y = torch.from_numpy(corners.astype(np.float32))
        return x, y


def _read_corners(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Missing label: {path}")
    nums: list[float] = []
    with path.open("r", encoding="utf-8") as fh:
        for token in fh.read().split():
            nums.append(float(token))
    return np.asarray(nums, dtype=np.float32)


def _flip_h(corners: np.ndarray) -> np.ndarray:
    pts = corners.reshape(4, 2).copy()
    pts[:, 0] = 1.0 - pts[:, 0]
    # Re-order: original TL,TR,BR,BL becomes TR,TL,BL,BR after flip; rename:
    tl, tr, br, bl = pts[0], pts[1], pts[2], pts[3]
    return np.stack([tr, tl, bl, br], axis=0).reshape(-1)


def _color_jitter(img: Image.Image) -> Image.Image:
    from PIL import ImageEnhance

    if random.random() < 0.5:
        img = ImageEnhance.Brightness(img).enhance(random.uniform(0.7, 1.3))
    if random.random() < 0.5:
        img = ImageEnhance.Contrast(img).enhance(random.uniform(0.7, 1.3))
    if random.random() < 0.5:
        img = ImageEnhance.Color(img).enhance(random.uniform(0.7, 1.3))
    return img


def collate(batch: list[tuple[Tensor, Tensor]]) -> tuple[Tensor, Tensor]:
    xs = torch.stack([b[0] for b in batch], dim=0)
    ys = torch.stack([b[1] for b in batch], dim=0)
    return xs, ys


def iterate_batches(
    dataset: Dataset[tuple[Tensor, Tensor]],
    batch_size: int,
    shuffle: bool = True,
) -> Iterator[tuple[Tensor, Tensor]]:
    n = len(dataset)  # type: ignore[arg-type]
    indices = list(range(n))
    if shuffle:
        random.shuffle(indices)
    for start in range(0, n, batch_size):
        idx = indices[start : start + batch_size]
        yield collate([dataset[i] for i in idx])
