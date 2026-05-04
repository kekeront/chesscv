"""Board segmentation inference via ONNX (yamero999/ultimate-v2-chess-onnx).

Downloads the model from HuggingFace on first use and caches it locally via
huggingface_hub. The model outputs a 256×256 binary mask; we extract the
largest convex quad to get the 4 board corners in original-frame pixel coords.
"""

from __future__ import annotations

import logging
from pathlib import Path

from typing import cast

import cv2
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download

log = logging.getLogger(__name__)

_REPO_ID = "yamero999/ultimate-v2-chess-onnx"
_FILENAME = "ultimate_v2_breakthrough_accurate.onnx"
_INPUT_SIZE = 256


class BoardSegInference:
    """Chessboard segmentation: frame → binary mask → 4 corner pixel coords."""

    def __init__(self, model_path: Path | None = None) -> None:
        path = model_path or _download_model()
        self.session = ort.InferenceSession(
            str(path), providers=["CPUExecutionProvider"]
        )
        self._input_name = self.session.get_inputs()[0].name
        self.loaded = True
        log.info("BoardSegInference loaded from %s", path)

    def predict(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, float] | None:
        """Return (corners_4x2_float32, score) in original frame pixel coords, or None.

        corners are ordered arbitrarily — make_warp re-orders them to TL/TR/BR/BL.
        score is a [0,1] proxy for how board-like the mask looks.
        """
        orig_h, orig_w = frame_bgr.shape[:2]
        inp = _preprocess(frame_bgr)
        logits = cast(np.ndarray, self.session.run(None, {self._input_name: inp})[0])  # (1,1,256,256)
        mask = (1.0 / (1.0 + np.exp(-logits))).squeeze() > 0.5      # (256,256) bool
        mask_u8 = mask.astype(np.uint8) * 255

        corners_256 = _mask_to_corners(mask_u8)
        if corners_256 is None:
            return None

        # Scale corners from 256×256 space back to original frame resolution.
        corners = corners_256.copy()
        corners[:, 0] *= orig_w / _INPUT_SIZE
        corners[:, 1] *= orig_h / _INPUT_SIZE
        corners = corners.astype(np.float32)

        if not _is_plausible_board(corners, orig_w, orig_h):
            return None

        score = float(np.clip(mask.mean() * 4.0, 0.0, 1.0))
        return corners, score


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _preprocess(frame_bgr: np.ndarray) -> np.ndarray:
    img = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (_INPUT_SIZE, _INPUT_SIZE)).astype(np.float32) / 255.0
    return np.transpose(img, (2, 0, 1))[np.newaxis]  # (1,3,256,256)


def _mask_to_corners(mask_u8: np.ndarray) -> np.ndarray | None:
    """Extract 4 corner points (float32, shape 4×2) from a binary mask.

    Applies morphological close+open to remove noise before contouring, then
    adaptively increases the polygon approximation epsilon until the hull reduces
    to exactly 4 vertices (broadcast footage produces jagged masks that need a
    larger epsilon than the typical 0.02 default).
    """
    kernel = np.ones((5, 5), np.uint8)
    cleaned = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    cnt = max(contours, key=cv2.contourArea)
    # Reject tiny blobs (< 2% of 256×256 = ~1300 px).
    if cv2.contourArea(cnt) < 0.02 * mask_u8.size:
        return None
    hull = cv2.convexHull(cnt)
    arc_len = cv2.arcLength(hull, True)

    # Increase epsilon until we get exactly 4 vertices (up to 30% of arc length).
    for factor in [0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30]:
        approx = cv2.approxPolyDP(hull, factor * arc_len, True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype(np.float32)
    return None


def _is_plausible_board(corners: np.ndarray, frame_w: int, frame_h: int) -> bool:
    """Reject quads that clearly aren't a chess board.

    Filters out detections on hands, faces, bodies — anything that isn't a
    roughly-square region covering 2–40% of the frame area.
    """
    frame_area = frame_w * frame_h

    # Shoelace formula for quad area.
    x, y = corners[:, 0], corners[:, 1]
    quad_area = 0.5 * abs(
        x[0]*y[1] - x[1]*y[0] +
        x[1]*y[2] - x[2]*y[1] +
        x[2]*y[3] - x[3]*y[2] +
        x[3]*y[0] - x[0]*y[3]
    )
    area_frac = quad_area / frame_area
    if not (0.02 <= area_frac <= 0.40):
        return False

    # Bounding box aspect ratio — a chess board should be roughly square.
    bx1, by1 = corners[:, 0].min(), corners[:, 1].min()
    bx2, by2 = corners[:, 0].max(), corners[:, 1].max()
    bw, bh = max(bx2 - bx1, 1.0), max(by2 - by1, 1.0)
    if max(bw, bh) / min(bw, bh) > 2.5:
        return False

    return True


def _download_model() -> Path:
    log.info("Downloading board segmentation model from HuggingFace (%s)…", _REPO_ID)
    path = hf_hub_download(repo_id=_REPO_ID, filename=_FILENAME)
    return Path(path)
