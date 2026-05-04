"""Faster R-CNN ResNet50 FPN piece-detection inference.

Loads the fine-tuned weights produced by chess_piece_cnn.ipynb. Runs on the
warped 800×800 board image and returns FrameDetection objects compatible with
the rest of the pipeline.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import torchvision
from PIL import Image
from torch import Tensor
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms.functional import to_tensor

from .inference import FrameDetection

log = logging.getLogger(__name__)

# Maps dataset class index (0-12) → FEN piece symbol.
# Class 0 is the generic "bishop" — ambiguous, skipped at inference time.
_DATASET_TO_FEN: dict[int, str | None] = {
    0:  None,   # bishop (ambiguous)
    1:  "b",    # black-bishop
    2:  "k",    # black-king
    3:  "n",    # black-knight
    4:  "p",    # black-pawn
    5:  "q",    # black-queen
    6:  "r",    # black-rook
    7:  "B",    # white-bishop
    8:  "K",    # white-king
    9:  "N",    # white-knight
    10: "P",    # white-pawn
    11: "Q",    # white-queen
    12: "R",    # white-rook
}


@dataclass
class _LoadedModel:
    model: torch.nn.Module
    device: Any  # torch.device — typed Any to dodge pyright's private-import nag


class FasterRCNNInference:
    """Drop-in replacement for ChessInference using fine-tuned Faster R-CNN."""

    def __init__(
        self,
        weights_path: Path,
        device: str = "cpu",
        score_threshold: float = 0.5,
    ) -> None:
        self.score_threshold = score_threshold
        dev_str = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.device: Any = torch.device(dev_str)  # type: ignore[attr-defined]
        if not weights_path.is_file():
            self.loaded = False
            self._loaded: _LoadedModel | None = None
            log.warning("FasterRCNN weights missing at %s — running in degraded mode.", weights_path)
            return

        # 14 classes = background + 13 dataset classes
        model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=None)
        in_features = cast(int, model.roi_heads.box_predictor.cls_score.in_features)  # type: ignore[attr-defined]
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 14)

        ckpt = torch.load(weights_path, map_location=self.device)
        state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
        model.load_state_dict(state)
        model.to(self.device)
        model.eval()
        self._loaded = _LoadedModel(model=model, device=self.device)
        self.loaded = True
        log.info("FasterRCNNInference loaded from %s (device=%s)", weights_path, self.device)

    @torch.no_grad()
    def infer(self, image_bgr: np.ndarray, is_bgr: bool = True) -> list[FrameDetection]:
        if not self.loaded or self._loaded is None:
            return []
        rgb = image_bgr[:, :, ::-1] if is_bgr else image_bgr
        img_t: Tensor = to_tensor(Image.fromarray(rgb.copy())).to(self._loaded.device)
        pred = self._loaded.model([img_t])[0]

        H, W = rgb.shape[:2]
        boxes: Tensor = pred["boxes"].cpu()
        scores: Tensor = pred["scores"].cpu()
        labels: Tensor = pred["labels"].cpu()

        # Pre-compute per-square base colors (gray, normalized 0-1) for the
        # 8×8 board so we can sanity-check each detection against the wood.
        square_base = _per_square_base(rgb)  # shape (8, 8) in [0, 1]

        out: list[FrameDetection] = []
        for box, score, lbl in zip(boxes, scores, labels):
            s = float(score.item())
            if s < self.score_threshold:
                continue
            dataset_cls = int(lbl.item()) - 1
            fen_sym = _DATASET_TO_FEN.get(dataset_cls)
            if fen_sym is None:
                continue
            x1, y1, x2, y2 = box.tolist()
            nx1, ny1 = x1 / W, y1 / H
            nx2, ny2 = x2 / W, y2 / H
            bw, bh = nx2 - nx1, ny2 - ny1

            # Size filter — pieces don't span more than ~1.8 squares.
            if bw > 0.22 or bh > 0.28 or bw < 0.04 or bh < 0.05:
                continue

            # Aspect — pieces are taller than wide; reject extreme widescreens.
            if bw / max(bh, 1e-6) > 1.6:
                continue

            # Per-square occupancy check — does the square pixel content actually
            # differ from the bare wood color? If the patch matches the base
            # square color (mean abs diff < 0.04 on 0-1 scale), the model is
            # hallucinating on empty wood / a hand passing through.
            cx = (nx1 + nx2) / 2.0
            cy_foot = ny2 - 0.15 * bh
            file_idx = int(min(7, max(0, cx * 8)))
            rank_idx = int(min(7, max(0, cy_foot * 8)))
            if not _square_looks_occupied(rgb, file_idx, rank_idx, square_base):
                continue

            out.append(FrameDetection(
                label=fen_sym,
                score=s,
                box_xyxy=(
                    float(np.clip(nx1, 0.0, 1.0)),
                    float(np.clip(ny1, 0.0, 1.0)),
                    float(np.clip(nx2, 0.0, 1.0)),
                    float(np.clip(ny2, 0.0, 1.0)),
                ),
            ))
        return out


# ---------------------------------------------------------------------------
# Per-square colour helpers
# ---------------------------------------------------------------------------

_OCCUPANCY_DIFF_THRESHOLD = 0.045  # mean abs pixel diff (0-1) above this = piece present


def _per_square_base(rgb: np.ndarray) -> np.ndarray:
    """Estimate the 'bare wood' grayscale value for each of the 64 squares.

    We use the median of a small central patch — robust to a piece sitting on
    the square (the median ignores the piece if it covers <50% of the patch).
    Returns shape (8, 8), values in [0, 1].
    """
    H, W = rgb.shape[:2]
    sh, sw = H / 8, W / 8
    gray = rgb.mean(axis=2) / 255.0  # (H, W) in [0, 1]
    out = np.zeros((8, 8), dtype=np.float32)
    for r in range(8):
        for f in range(8):
            y0 = int(r * sh + sh * 0.35)
            y1 = int(r * sh + sh * 0.65)
            x0 = int(f * sw + sw * 0.35)
            x1 = int(f * sw + sw * 0.65)
            out[r, f] = float(np.median(gray[y0:y1, x0:x1]))
    return out


def _square_looks_occupied(
    rgb: np.ndarray,
    file_idx: int,
    rank_idx: int,
    square_base: np.ndarray,
) -> bool:
    """Sample the square interior; return True if it differs from bare wood."""
    H, W = rgb.shape[:2]
    sh, sw = H / 8, W / 8
    # rank_idx is from the bottom (white perspective); the warped image has a8
    # at the top, so row index from the top = 7 - rank_idx.
    row_top = 7 - rank_idx
    y0 = int(row_top * sh + sh * 0.20)
    y1 = int(row_top * sh + sh * 0.80)
    x0 = int(file_idx * sw + sw * 0.20)
    x1 = int(file_idx * sw + sw * 0.80)
    if y1 <= y0 or x1 <= x0:
        return False
    patch_gray = rgb[y0:y1, x0:x1].mean(axis=2) / 255.0
    base = float(square_base[row_top, file_idx])
    diff = float(np.abs(patch_gray - base).mean())
    return diff >= _OCCUPANCY_DIFF_THRESHOLD
