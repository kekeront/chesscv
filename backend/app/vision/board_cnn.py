"""Custom CNN for board-corner detection (keypoint regression).

This is a single-stage CNN that directly predicts the 4 outer board corners
of a chessboard, given a frame. Architecturally it sits between YOLO-pose
(single object, with keypoints) and a plain keypoint regressor — we know
there is at most ONE board per frame, so we skip multi-object grids and
output 8 keypoint coordinates directly from a global-average-pooled feature.

  Input:  (B, 3, 416, 416), RGB in [0, 1].
  Output: (B, 8) sigmoided floats in [0, 1] — TL.x, TL.y, TR.x, TR.y,
                                               BR.x, BR.y, BL.x, BL.y.

The backbone mirrors the piece detector (Conv-BN-SiLU + residuals) so the two
models share design language and can be optimized with the same recipes.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812

INPUT_SIZE = 416
NUM_CORNERS = 4
NUM_OUTPUTS = NUM_CORNERS * 2  # (x, y) per corner


def _conv_block(in_ch: int, out_ch: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.SiLU(inplace=True),
    )


class _Residual(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            _conv_block(channels, channels // 2),
            nn.Conv2d(channels // 2, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.act(x + self.block(x))


class BoardKeypointCNN(nn.Module):
    """Compact CNN that regresses 4 board corners as normalized [0, 1] coords."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = _conv_block(3, 32, stride=1)            # 416
        self.down1 = _conv_block(32, 64, stride=2)          # 208
        self.res1 = _Residual(64)
        self.down2 = _conv_block(64, 128, stride=2)         # 104
        self.res2 = _Residual(128)
        self.down3 = _conv_block(128, 256, stride=2)        # 52
        self.res3 = _Residual(256)
        self.down4 = _conv_block(256, 384, stride=2)        # 26
        self.res4 = _Residual(384)
        self.down5 = _conv_block(384, 512, stride=2)        # 13
        self.res5 = _Residual(512)

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Linear(512, 256),
            nn.SiLU(inplace=True),
            nn.Dropout(p=0.1),
            nn.Linear(256, NUM_OUTPUTS),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self.stem(x)
        x = self.res1(self.down1(x))
        x = self.res2(self.down2(x))
        x = self.res3(self.down3(x))
        x = self.res4(self.down4(x))
        x = self.res5(self.down5(x))
        x = self.pool(x).flatten(1)                          # (B, 512)
        x = self.head(x)                                     # (B, 8) raw
        return x.sigmoid()                                   # in [0, 1]


@dataclass
class CornerPrediction:
    """Predicted corners on a single frame, in normalized [0, 1] coords."""
    corners: tuple[
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
    ]
    score: float  # heuristic confidence (geometric sanity); 1.0 = pristine


def keypoint_loss(pred: Tensor, target: Tensor) -> Tensor:
    """Smooth-L1 over the 8 keypoint coordinates (averaged over batch)."""
    return F.smooth_l1_loss(pred, target, reduction="mean")


def geometric_score(corners: Tensor) -> float:
    """Heuristic [0, 1] score: how 'board-shaped' the predicted quad is.

    A perfect board should be:
      * convex,
      * non-self-intersecting,
      * with two pairs of roughly equal opposite sides,
      * with internal angles near 90 deg (in the un-warped projection,
        sides may be skewed, but the polygon should still be convex).
    """
    # corners: (8,) flat — TL, TR, BR, BL
    pts = corners.detach().cpu().reshape(4, 2).numpy()
    # Cross-product sign for each consecutive triple — must all share sign for convex.
    import numpy as np

    signs = []
    for i in range(4):
        a = pts[i]
        b = pts[(i + 1) % 4]
        c = pts[(i + 2) % 4]
        ab = b - a
        bc = c - b
        cross = float(ab[0] * bc[1] - ab[1] * bc[0])
        signs.append(1.0 if cross > 0 else -1.0 if cross < 0 else 0.0)
    convex = all(s == signs[0] and s != 0 for s in signs)
    if not convex:
        return 0.0
    # Side lengths.
    sides = [float(np.linalg.norm(pts[(i + 1) % 4] - pts[i])) for i in range(4)]
    if min(sides) < 0.05:
        return 0.0
    # Opposite-side similarity: top vs bottom, left vs right.
    top, right, bot, left = sides
    sym1 = min(top, bot) / max(top, bot)
    sym2 = min(left, right) / max(left, right)
    return max(0.0, min(1.0, 0.5 * (sym1 + sym2)))
