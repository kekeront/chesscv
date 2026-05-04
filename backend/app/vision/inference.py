"""Piece detection inference via ONNX (NAKSTStudio/yolov8m-chess-piece-detection).

Downloads the YOLOv8m model from HuggingFace on first use. Runs inference on
the perspective-warped board image (800×800) and returns per-piece detections
in normalized [0,1] coordinates.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import cv2
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download

log = logging.getLogger(__name__)

_REPO_ID = "NAKSTStudio/yolov8m-chess-piece-detection"
_FILENAME = "best.onnx"
_INPUT_SIZE = 640

# NAKSTStudio class index → FEN piece symbol. Class 0 is "board" — skipped.
_IDX_TO_PIECE: dict[int, str] = {
    1: "K", 2: "Q", 3: "R", 4: "B", 5: "N", 6: "P",
    7: "k", 8: "q", 9: "r", 10: "b", 11: "n", 12: "p",
}


@dataclass
class FrameDetection:
    label: str                                        # FEN symbol e.g. "P", "k"
    score: float
    box_xyxy: tuple[float, float, float, float]       # normalized [0, 1]


class ChessInference:
    """YOLOv8m piece detector running via onnxruntime."""

    def __init__(
        self,
        model_path: Path | None = None,
        score_threshold: float = 0.35,
        nms_iou: float = 0.45,
    ) -> None:
        self.score_threshold = score_threshold
        self.nms_iou = nms_iou
        path = model_path or _download_model()
        self.session = ort.InferenceSession(
            str(path), providers=["CPUExecutionProvider"]
        )
        self._input_name = self.session.get_inputs()[0].name
        self.loaded = True
        log.info("ChessInference loaded from %s", path)

    def infer(self, image_bgr: np.ndarray, is_bgr: bool = True) -> list[FrameDetection]:
        inp = _preprocess(image_bgr, is_bgr)
        raw = cast(np.ndarray, self.session.run(None, {self._input_name: inp})[0])
        return _postprocess(raw, self.score_threshold, self.nms_iou)


# ---------------------------------------------------------------------------
# Pre/post-processing
# ---------------------------------------------------------------------------

def _preprocess(image: np.ndarray, is_bgr: bool) -> np.ndarray:
    if is_bgr:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    # The board warp is 800×800 (square), so a direct resize to 640×640 has no
    # padding distortion — aspect ratio is preserved exactly.
    img = cv2.resize(image, (_INPUT_SIZE, _INPUT_SIZE)).astype(np.float32) / 255.0
    return np.transpose(img, (2, 0, 1))[np.newaxis]  # (1,3,640,640)


def _postprocess(
    raw: np.ndarray,
    score_threshold: float,
    nms_iou: float,
) -> list[FrameDetection]:
    # YOLOv8 standard ONNX export: (1, 4+num_classes, num_preds).
    # Transpose to (num_preds, 4+num_classes) for row-per-prediction layout.
    out = raw[0]
    preds = out.T if out.shape[0] < out.shape[1] else out  # (8400, 17)

    boxes_cxcywh = preds[:, :4]   # cx cy w h — in input-pixel units
    class_scores = preds[:, 4:]   # (8400, 13)

    class_ids = class_scores.argmax(axis=1)
    confs = class_scores.max(axis=1)

    mask = confs >= score_threshold
    if not mask.any():
        return []

    boxes_cxcywh = boxes_cxcywh[mask]
    class_ids = class_ids[mask]
    confs = confs[mask]

    # NAKSTStudio exports cx cy w h already normalized to [0,1] — no division needed.
    cx, cy, w, h = (boxes_cxcywh[:, i] for i in range(4))
    x1 = np.clip(cx - w / 2, 0.0, 1.0)
    y1 = np.clip(cy - h / 2, 0.0, 1.0)
    x2 = np.clip(cx + w / 2, 0.0, 1.0)
    y2 = np.clip(cy + h / 2, 0.0, 1.0)
    boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)

    keep = _nms(boxes_xyxy, confs, nms_iou)

    out_list: list[FrameDetection] = []
    for i in keep:
        label = _IDX_TO_PIECE.get(int(class_ids[i]))
        if label is None:  # class 0 = "board", skip
            continue
        out_list.append(FrameDetection(
            label=label,
            score=float(confs[i]),
            box_xyxy=(float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i])),
        ))
    return out_list


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """Pure-numpy greedy NMS. boxes are xyxy normalized."""
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        ix1 = np.maximum(x1[i], x1[rest])
        iy1 = np.maximum(y1[i], y1[rest])
        ix2 = np.minimum(x2[i], x2[rest])
        iy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
        union = areas[i] + areas[rest] - inter
        iou = inter / np.maximum(union, 1e-6)
        order = rest[iou <= iou_threshold]
    return keep


def _download_model() -> Path:
    log.info("Downloading piece detection model from HuggingFace (%s)…", _REPO_ID)
    path = hf_hub_download(repo_id=_REPO_ID, filename=_FILENAME)
    return Path(path)
