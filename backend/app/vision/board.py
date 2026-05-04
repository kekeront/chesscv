"""Auto-detect the four outer corners of a chessboard and warp to a canonical view.

Pipeline:

  1. **Primary**: `cv2.findChessboardCornersSB` (sector-based) on the gray frame at
     a downscaled resolution, looking for the 7x7 grid of inner board corners.
     This is OpenCV's chess-specific detector, robust to pieces partially
     occluding corners and to mild perspective.
  2. **Fallback**: classical contour heuristic — adaptive threshold + largest
     convex 4-vertex polygon. Brittle, but catches stylized graphics where SB
     fails (e.g. screen recordings, 2D analysis boards).

Both paths produce 4 outer corners ordered TL/TR/BR/BL, which are then
perspective-warped to a `WARPED_SIZE x WARPED_SIZE` canonical image.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np

log = logging.getLogger(__name__)

WARPED_SIZE = 800
SQUARE_SIZE = WARPED_SIZE // 8

# Inner corners of the 8x8 board form a 7x7 grid (where the squares meet).
INNER_GRID = (7, 7)


@dataclass
class BoardWarp:
    warped: np.ndarray              # (WARPED_SIZE, WARPED_SIZE, 3) BGR
    src_corners: np.ndarray         # (4, 2) float32 corners in original frame, TL/TR/BR/BL
    homography: np.ndarray          # (3, 3) frame -> warped
    method: str                     # "sb" | "contour"


def detect_board(frame_bgr: np.ndarray) -> BoardWarp | None:
    h, w = frame_bgr.shape[:2]
    scale = 720.0 / max(h, w)
    if scale < 1.0:
        small = cv2.resize(frame_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    else:
        small = frame_bgr
        scale = 1.0
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    # ---- Primary: findChessboardCornersSB on inner 7x7 corners. ----
    sb_corners = _detect_sb(gray)
    if sb_corners is not None:
        outer = _expand_inner_to_outer(sb_corners)
        src = (outer / scale).astype(np.float32)
        return make_warp(frame_bgr, src, method="sb")

    # ---- Fallback: contour heuristic. ----
    quad = _detect_contour_quad(small)
    if quad is not None:
        src = (quad / scale).astype(np.float32)
        return make_warp(frame_bgr, src, method="contour")

    return None


def _detect_sb(gray: np.ndarray) -> np.ndarray | None:
    """Return (49, 2) inner corners ordered row-major, or None."""
    flags = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY | cv2.CALIB_CB_NORMALIZE_IMAGE
    found, corners = cv2.findChessboardCornersSB(gray, INNER_GRID, flags=flags)
    if not found or corners is None:
        return None
    return corners.reshape(-1, 2).astype(np.float32)


def _expand_inner_to_outer(inner: np.ndarray) -> np.ndarray:
    """Extrapolate the 4 outer board corners from the 7x7 inner grid.

    inner[0]   = top-left inner corner (between squares a8-b8 and a7-b7).
    inner[6]   = top-right inner corner.
    inner[42]  = bottom-left inner corner.
    inner[48]  = bottom-right inner corner.

    Each side of the 7x7 grid spans 6 squares; the outer board edge is one
    square farther out. So extend each row/column by one square width.
    """
    pts = inner.reshape(7, 7, 2)
    tl_in = pts[0, 0]
    tr_in = pts[0, 6]
    bl_in = pts[6, 0]
    br_in = pts[6, 6]

    # Step vectors: from inner edge to next inner row/col, then go one more out.
    top_step_x = (tr_in - tl_in) / 6.0
    bot_step_x = (br_in - bl_in) / 6.0
    left_step_y = (bl_in - tl_in) / 6.0
    right_step_y = (br_in - tr_in) / 6.0

    tl = tl_in - top_step_x - left_step_y
    tr = tr_in + top_step_x - right_step_y
    bl = bl_in - bot_step_x + left_step_y
    br = br_in + bot_step_x + right_step_y
    return np.stack([tl, tr, br, bl], axis=0).astype(np.float32)


def _detect_contour_quad(bgr_small: np.ndarray) -> np.ndarray | None:
    gray = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 5
    )
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    h, w = bgr_small.shape[:2]
    frame_area = float(h * w)
    best: np.ndarray | None = None
    best_score = 0.0
    for c in contours:
        area = cv2.contourArea(c)
        # Real chess boards are typically 5-50% of the frame area; tighter than
        # before to avoid grabbing the whole stage as a "quad".
        if area < 0.05 * frame_area or area > 0.50 * frame_area:
            continue
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        pts = approx.reshape(4, 2).astype(np.float32)
        # Reject quads whose bounding box is wildly non-square (boards from
        # near-overhead are square-ish; very tilted angles still keep aspect <2.5).
        bbox = cv2.boundingRect(approx)
        bw, bh = bbox[2], bbox[3]
        if bh == 0:
            continue
        aspect = max(bw, bh) / max(1.0, min(bw, bh))
        if aspect > 2.5:
            continue
        bbox_area = float(bw * bh) or 1.0
        score = area * (area / bbox_area)
        if score > best_score:
            best_score = score
            best = pts
    return best


def chessboard_score(warped_bgr: np.ndarray) -> float:
    """Score [0, 1] how chess-board-like a warped WARPED_SIZE×WARPED_SIZE image is.

    Splits the image into an 8×8 grid and measures how strongly cell brightness
    alternates in a checkerboard pattern.  A clean board scores ≥ 0.3; a face,
    hands, or random background scores near 0.
    """
    gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    margin = SQUARE_SIZE // 5  # ignore piece edges at cell border
    cell_means = np.zeros((8, 8), dtype=np.float32)
    for r in range(8):
        for f in range(8):
            y0 = r * SQUARE_SIZE + margin
            y1 = (r + 1) * SQUARE_SIZE - margin
            x0 = f * SQUARE_SIZE + margin
            x1 = (f + 1) * SQUARE_SIZE - margin
            cell_means[r, f] = gray[y0:y1, x0:x1].mean()

    mn, mx = cell_means.min(), cell_means.max()
    if mx - mn < 0.08:  # no meaningful contrast at all
        return 0.0
    normed = (cell_means - mn) / (mx - mn) * 2.0 - 1.0  # [-1, +1]

    checker = np.array([[(r + f) % 2 for f in range(8)] for r in range(8)],
                       dtype=np.float32) * 2.0 - 1.0
    score_a = float(np.mean(checker * normed))
    score_b = float(np.mean(-checker * normed))  # handles flipped orientation
    return max(score_a, score_b)


def warp_from_corners(
    frame_bgr: np.ndarray,
    corners_normalized: list[tuple[float, float]],
) -> BoardWarp:
    """Build a BoardWarp from manually-supplied corners in normalized [0,1] coords.

    Caller is responsible for ordering (TL, TR, BR, BL); we re-order defensively.
    """
    h, w = frame_bgr.shape[:2]
    src = np.array(
        [(x * w, y * h) for x, y in corners_normalized],
        dtype=np.float32,
    )
    return make_warp(frame_bgr, src, method="manual")


def make_warp(frame_bgr: np.ndarray, src: np.ndarray, method: str) -> BoardWarp:
    src = _order_corners(src)
    dst = np.array(
        [[0, 0], [WARPED_SIZE - 1, 0], [WARPED_SIZE - 1, WARPED_SIZE - 1], [0, WARPED_SIZE - 1]],
        dtype=np.float32,
    )
    homography = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(frame_bgr, homography, (WARPED_SIZE, WARPED_SIZE))
    return BoardWarp(warped=warped, src_corners=src, homography=homography, method=method)


def _order_corners(pts: np.ndarray) -> np.ndarray:
    """Return corners ordered TL, TR, BR, BL."""
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).ravel()
    tl = pts[int(np.argmin(s))]
    br = pts[int(np.argmax(s))]
    tr = pts[int(np.argmin(diff))]
    bl = pts[int(np.argmax(diff))]
    return np.stack([tl, tr, br, bl], axis=0).astype(np.float32)
