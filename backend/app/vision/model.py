"""Custom CNN object detector for chess pieces.

This is a from-scratch YOLO-lite architecture:

  * Backbone:  6 down-sampling stages of Conv-BN-SiLU blocks (416 -> 13).
  * Head:      one 1x1 conv producing per-cell predictions on a 13x13 grid.
  * Targets:   anchor-free; each ground-truth box is assigned to the cell
               containing its center.
  * Outputs:   objectness (1) + bbox cx,cy,w,h (4) + class logits (NUM_CLASSES).

The model is intentionally compact (~3M params) so it can be trained on a
modest GPU and shipped as a small `chess.pt` file.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812

from .classes import NUM_CLASSES

INPUT_SIZE = 416
GRID_SIZE = 13
STRIDE = INPUT_SIZE // GRID_SIZE
NUM_BBOX_PARAMS = 4
NUM_OBJ = 1
PREDS_PER_CELL = NUM_OBJ + NUM_BBOX_PARAMS + NUM_CLASSES


def _conv_block(in_ch: int, out_ch: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.SiLU(inplace=True),
    )


class Residual(nn.Module):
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


class ChessDetector(nn.Module):
    """Backbone + detection head.

    Input:  (B, 3, 416, 416) in [0, 1].
    Output: (B, GRID*GRID, PREDS_PER_CELL) raw logits / box params.
    """

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.num_classes = num_classes

        self.stem = _conv_block(3, 32, stride=1)            # 416
        self.down1 = _conv_block(32, 64, stride=2)          # 208
        self.res1 = Residual(64)
        self.down2 = _conv_block(64, 128, stride=2)         # 104
        self.res2 = Residual(128)
        self.down3 = _conv_block(128, 256, stride=2)        # 52
        self.res3 = Residual(256)
        self.down4 = _conv_block(256, 384, stride=2)        # 26
        self.res4 = Residual(384)
        self.down5 = _conv_block(384, 512, stride=2)        # 13
        self.res5 = Residual(512)

        self.head = nn.Sequential(
            _conv_block(512, 256),
            nn.Conv2d(256, PREDS_PER_CELL, kernel_size=1),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self.stem(x)
        x = self.res1(self.down1(x))
        x = self.res2(self.down2(x))
        x = self.res3(self.down3(x))
        x = self.res4(self.down4(x))
        x = self.res5(self.down5(x))
        out = self.head(x)                                  # (B, C, 13, 13)
        b, c, h, w = out.shape
        return out.permute(0, 2, 3, 1).reshape(b, h * w, c)


# ---------------------------------------------------------------------------
# Targets / loss
# ---------------------------------------------------------------------------


@dataclass
class GroundTruth:
    """Ground-truth boxes for one image, in normalized [0, 1] image coords."""

    cls: Tensor   # (N,) int64
    cxcywh: Tensor  # (N, 4) float


def build_targets(
    gts: list[GroundTruth],
    grid_size: int = GRID_SIZE,
    num_classes: int = NUM_CLASSES,
    device: torch.device | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Build per-cell target tensors.

    Returns:
        obj_mask:   (B, G*G)        1 where a box's center falls in this cell.
        box_target: (B, G*G, 4)     normalized cx, cy (relative to cell), w, h (image-relative).
        cls_target: (B, G*G)        int64 class id (only meaningful where obj_mask==1).
    """
    batch = len(gts)
    cells = grid_size * grid_size
    obj = torch.zeros(batch, cells, device=device)
    box = torch.zeros(batch, cells, 4, device=device)
    cls = torch.zeros(batch, cells, dtype=torch.long, device=device)

    for b, gt in enumerate(gts):
        if gt.cxcywh.numel() == 0:
            continue
        # Cell index per box.
        gx = (gt.cxcywh[:, 0] * grid_size).clamp(0, grid_size - 1e-6)
        gy = (gt.cxcywh[:, 1] * grid_size).clamp(0, grid_size - 1e-6)
        ix = gx.floor().long()
        iy = gy.floor().long()
        cell = iy * grid_size + ix

        # If two boxes land in the same cell, the later one wins. For real
        # training this is rare on chess boards (pieces are well-separated).
        obj[b, cell] = 1.0
        # Center offset within the cell (sigmoid target later).
        box[b, cell, 0] = gx - ix.float()
        box[b, cell, 1] = gy - iy.float()
        box[b, cell, 2] = gt.cxcywh[:, 2]
        box[b, cell, 3] = gt.cxcywh[:, 3]
        cls[b, cell] = gt.cls.clamp(0, num_classes - 1)

    return obj, box, cls


class DetectorLoss(nn.Module):
    """YOLO-style multi-task loss with BCE objectness, MSE box, CE class."""

    def __init__(
        self,
        lambda_obj: float = 1.0,
        lambda_noobj: float = 0.5,
        lambda_box: float = 5.0,
        lambda_cls: float = 1.0,
    ) -> None:
        super().__init__()
        self.lambda_obj = lambda_obj
        self.lambda_noobj = lambda_noobj
        self.lambda_box = lambda_box
        self.lambda_cls = lambda_cls

    def forward(
        self,
        preds: Tensor,
        obj_mask: Tensor,
        box_target: Tensor,
        cls_target: Tensor,
    ) -> tuple[Tensor, dict[str, float]]:
        # preds: (B, G*G, 1+4+C)
        obj_logit = preds[..., 0]
        box_pred = preds[..., 1:5]
        cls_logit = preds[..., 5:]

        # Objectness — BCE with weighted positive/negative.
        obj_loss_pos = F.binary_cross_entropy_with_logits(
            obj_logit, obj_mask, reduction="none"
        )
        loss_obj = (obj_loss_pos * obj_mask).sum() * self.lambda_obj
        loss_noobj = (obj_loss_pos * (1.0 - obj_mask)).sum() * self.lambda_noobj

        # Box — only at positive cells. Predicted (cx, cy) go through sigmoid;
        # (w, h) through sigmoid (capped to image-relative size).
        pos = obj_mask > 0
        if pos.any():
            pred_xy = box_pred[..., :2].sigmoid()
            pred_wh = box_pred[..., 2:].sigmoid()
            tgt = box_target
            loss_box = F.mse_loss(
                torch.cat([pred_xy[pos], pred_wh[pos]], dim=-1),
                tgt[pos],
                reduction="sum",
            ) * self.lambda_box
            loss_cls = F.cross_entropy(
                cls_logit[pos], cls_target[pos], reduction="sum"
            ) * self.lambda_cls
        else:
            loss_box = preds.sum() * 0.0
            loss_cls = preds.sum() * 0.0

        n = max(int(pos.sum().item()), 1)
        total = (loss_obj + loss_noobj + loss_box + loss_cls) / n
        return total, {
            "obj": float(loss_obj.item() / n),
            "noobj": float(loss_noobj.item() / n),
            "box": float(loss_box.item() / n),
            "cls": float(loss_cls.item() / n),
        }


# ---------------------------------------------------------------------------
# Decoding (inference)
# ---------------------------------------------------------------------------


def decode_predictions(
    preds: Tensor,
    grid_size: int = GRID_SIZE,
    score_threshold: float = 0.35,
) -> list[dict[str, Tensor]]:
    """Convert raw model outputs to per-image detections in normalized coords.

    Returns a list (length B) of dicts with keys:
        boxes:  (K, 4) xyxy normalized to [0, 1]
        scores: (K,)
        labels: (K,) int64
    """
    b, _, _ = preds.shape
    obj = preds[..., 0].sigmoid()
    xy = preds[..., 1:3].sigmoid()
    wh = preds[..., 3:5].sigmoid()
    cls_prob = preds[..., 5:].softmax(dim=-1)

    cls_score, cls_id = cls_prob.max(dim=-1)
    score = obj * cls_score                                  # (B, G*G)

    # Cell coordinates.
    yy, xx = torch.meshgrid(
        torch.arange(grid_size, device=preds.device, dtype=preds.dtype),
        torch.arange(grid_size, device=preds.device, dtype=preds.dtype),
        indexing="ij",
    )
    cell_xy = torch.stack([xx, yy], dim=-1).reshape(-1, 2)   # (G*G, 2)
    abs_cx = (xy[..., 0] + cell_xy[:, 0]) / grid_size
    abs_cy = (xy[..., 1] + cell_xy[:, 1]) / grid_size
    w = wh[..., 0]
    h = wh[..., 1]

    x1 = (abs_cx - w / 2).clamp(0.0, 1.0)
    y1 = (abs_cy - h / 2).clamp(0.0, 1.0)
    x2 = (abs_cx + w / 2).clamp(0.0, 1.0)
    y2 = (abs_cy + h / 2).clamp(0.0, 1.0)
    boxes = torch.stack([x1, y1, x2, y2], dim=-1)            # (B, G*G, 4)

    out: list[dict[str, Tensor]] = []
    for i in range(b):
        keep = score[i] >= score_threshold
        out.append(
            {
                "boxes": boxes[i, keep],
                "scores": score[i, keep],
                "labels": cls_id[i, keep],
            }
        )
    return out
