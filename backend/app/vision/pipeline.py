"""Video processing pipeline: decode frames, detect, emit FEN updates."""

from __future__ import annotations

import asyncio
import base64
import logging
from pathlib import Path

import cv2
import numpy as np

from ..core.config import settings
from ..core.game import detections_to_squares
from ..core.jobs import JobState
from .board import BoardWarp, detect_board, make_warp
from .board_inference import BoardSegInference
from .fasterrcnn_inference import FasterRCNNInference
from .inference import FrameDetection
from .squares import detections_to_board

log = logging.getLogger(__name__)

# Emit a heartbeat (annotated frame) every Nth sampled frame even when nothing changed,
# so the user sees the detector is alive.
HEARTBEAT_EVERY = 5


# Re-run board detection every N sampled frames in case the camera moves.
_REDETECT_EVERY = 30

class VideoPipeline:
    def __init__(
        self,
        inference: FasterRCNNInference,
        board_inference: BoardSegInference,
    ) -> None:
        self.inference = inference
        self.board_inference = board_inference

    async def run(self, job: JobState) -> None:
        loop = asyncio.get_running_loop()
        try:
            job.state = "running"
            await loop.run_in_executor(None, self._process_blocking, job)
            job.state = "completed"
        except Exception as exc:  # noqa: BLE001
            log.exception("pipeline failed for %s", job.job_id)
            job.state = "failed"
            job.error = repr(exc)
        finally:
            await job.queue.put(None)

    def _process_blocking(self, job: JobState) -> None:
        cap = cv2.VideoCapture(str(job.video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {job.video_path}")
        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None
            fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
            job.frames_total = total
            job.fps = fps if fps > 0 else None

            stride = max(1, settings.sample_every_n_frames)
            frame_idx = 0
            sampled = 0
            last_key: tuple[str, bool] | None = None
            seg_success = 0
            cv_success = 0
            failures = 0
            cached_warp: BoardWarp | None = None
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame_idx % stride == 0:
                    # Manual corners override everything — apply them per frame.
                    if job.manual_corners is not None:
                        h, w = frame.shape[:2]
                        pts = np.array(
                            [(x * w, y * h) for x, y in job.manual_corners],
                            dtype=np.float32,
                        )
                        cached_warp = make_warp(frame, pts, method="manual")
                    update = self._process_frame(frame, frame_idx, fps, sampled, cached_warp, job)
                    if update["board_detected"]:
                        cached_warp = update.pop("_warp")
                    job.frames_processed = frame_idx + 1
                    sampled += 1
                    if update["board_detected"]:
                        if update.get("_method") == "seg":
                            seg_success += 1
                        else:
                            cv_success += 1
                    else:
                        failures += 1

                    key = (update["fen"], update["board_detected"])
                    is_change = key != last_key
                    is_heartbeat = sampled % HEARTBEAT_EVERY == 0
                    if is_change or is_heartbeat:
                        last_key = key
                        log.info(
                            "job=%s frame=%d board=%s method=%s det=%d (seg=%d cv=%d miss=%d)",
                            job.job_id,
                            frame_idx,
                            update["board_detected"],
                            update.get("_method", "-"),
                            len(update["detections"]),
                            seg_success,
                            cv_success,
                            failures,
                        )
                        # Strip private fields before sending.
                        public = {k: v for k, v in update.items() if not k.startswith("_")}
                        asyncio.run_coroutine_threadsafe(
                            job.queue.put(public),
                            _loop_for(job),
                        )
                frame_idx += 1
            log.info(
                "job=%s done: %d frames total, %d sampled, seg=%d cv=%d miss=%d",
                job.job_id, frame_idx, sampled, seg_success, cv_success, failures,
            )
        finally:
            cap.release()

    def _process_frame(
        self,
        frame_bgr: np.ndarray,
        frame_idx: int,
        fps: float,
        sampled: int,
        cached_warp: BoardWarp | None,
        job: JobState,
    ) -> dict:
        warp = self._detect_board(frame_bgr, sampled, cached_warp)
        timestamp = frame_idx / fps if fps else 0.0
        if warp is None:
            return {
                "frame_index": frame_idx,
                "timestamp_s": timestamp,
                "fen": "8/8/8/8/8/8/8/8 w - - 0 1",
                "board_detected": False,
                "detections": [],
                "annotated_b64": _annotate_failure(frame_bgr, frame_idx),
                "_method": "none",
            }
        # Re-apply the warp corners to the current frame so the warped image is fresh.
        current_warp = make_warp(frame_bgr, warp.src_corners, method=warp.method)
        dets = self.inference.infer(current_warp.warped, is_bgr=True)
        board, _ = detections_to_board(dets)
        annotated_b64 = _annotate_success(frame_bgr, current_warp, dets)

        # ---- INITIAL POSITION SEED (camera-driven, mid-game support) -----
        # On the first sampled frame after corners are locked, take whatever
        # the piece classifier sees as the literal starting board. From now
        # on, legal-move enumeration runs against THIS position rather than
        # the standard chess opening.
        if job.needs_init_position and dets:
            per_square = detections_to_squares(dets)
            if per_square:
                job.tracker.set_initial_position(per_square)
                job.needs_init_position = False

        # ---- DIFF-BASED MOVE DETECTION (source of truth) -----------------
        # We don't trust the piece classifier for game logic — it hallucinates
        # under perspective. Instead we ask: did any squares' contents change
        # from the previous *stable* warp? If yes, find the legal move whose
        # affected-square set matches the diff. The piece detector remains
        # only for the "annotated frame" visualisation above.
        new_move_dict = None
        if job.move_detector is not None:
            detected_move = job.move_detector.feed_frame(current_warp.warped)
            if detected_move is not None:
                # Re-apply on the tracker's board to also produce SAN + PGN.
                # Pop the detector's push first so the tracker pushes it itself.
                job.move_detector.board.pop()
                rec = job.tracker.apply_external_move(detected_move, timestamp, frame_idx)
                if rec is not None:
                    new_move_dict = {
                        "ply": rec.ply,
                        "san": rec.san,
                        "uci": rec.uci,
                        "fen_after": rec.fen_after,
                        "timestamp_s": rec.timestamp_s,
                        "frame_index": rec.frame_index,
                    }
                else:
                    # Tracker rejected (shouldn't happen — detector verified
                    # legality). Re-push to keep boards in sync.
                    job.move_detector.board.push(detected_move)

        return {
            "frame_index": frame_idx,
            "timestamp_s": timestamp,
            "fen": board.fen(),
            "board_detected": True,
            "detections": [
                {"label": d.label, "score": d.score, "box_xyxy": list(d.box_xyxy)}
                for d in dets
            ],
            "annotated_b64": annotated_b64,
            "game_fen": job.tracker.board.fen(),
            "game_ply": job.tracker.board.ply(),
            "game_started": job.tracker.started,
            "new_move": new_move_dict,
            "_method": warp.method,
            "_warp": warp,
        }

    def _detect_board(
        self,
        frame_bgr: np.ndarray,
        sampled: int,
        cached_warp: BoardWarp | None,
    ) -> BoardWarp | None:
        """Return a BoardWarp for this frame.

        Once a warp is locked, reuse its corners on every frame — the camera
        is steady. Re-detect only if we've never had one.
        """
        if cached_warp is not None:
            return cached_warp

        result = self.board_inference.predict(frame_bgr)
        if result is not None:
            corners, _score = result
            return make_warp(frame_bgr, corners, method="seg")
        fresh = detect_board(frame_bgr)
        if fresh is not None:
            return fresh
        return cached_warp


# ---------------------------------------------------------------------------
# Annotation
# ---------------------------------------------------------------------------


def _annotate_success(
    frame_bgr: np.ndarray,
    warp: BoardWarp,
    dets: list[FrameDetection],
) -> str:
    """Side-by-side: source frame with detected corners highlighted, warped frame
    with 8x8 grid + bbox overlays. Encoded as one JPEG to keep payload simple."""
    src_panel = _draw_corners_on_source(frame_bgr, warp)
    warped_panel = _draw_grid_and_boxes(warp.warped, dets)

    # Resize both to the same height for a clean side-by-side.
    target_h = 420
    src_panel = _resize_to_height(src_panel, target_h)
    warped_panel = _resize_to_height(warped_panel, target_h)
    panel = np.concatenate([src_panel, warped_panel], axis=1)
    _stamp(panel, f"method={warp.method}  detections={len(dets)}")
    return _encode_jpeg(panel)


def _annotate_failure(frame_bgr: np.ndarray, frame_idx: int) -> str:
    img = _resize_to_height(frame_bgr.copy(), 420)
    _stamp(img, f"NO BOARD FOUND  (frame {frame_idx})", bg=(0, 0, 200))
    return _encode_jpeg(img)


def _draw_corners_on_source(frame_bgr: np.ndarray, warp: BoardWarp) -> np.ndarray:
    img = frame_bgr.copy()
    pts = warp.src_corners.astype(int)
    # Quad outline.
    cv2.polylines(img, [pts.reshape(-1, 1, 2)], isClosed=True, color=(0, 255, 0), thickness=3)
    # Corner labels.
    for label, pt in zip(("TL", "TR", "BR", "BL"), pts):
        cv2.circle(img, tuple(pt), 6, (0, 255, 0), -1)
        cv2.putText(
            img, label, (int(pt[0]) + 8, int(pt[1]) - 8),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA,
        )
    return img


# Per-piece-TYPE colors (BGR). The 6 piece types each get a distinct hue so the
# user can see at a glance that the detector is producing fine-grained
# multi-class predictions, not just a binary "any piece" signal.
PIECE_TYPE_COLORS: dict[str, tuple[int, int, int]] = {
    "P": (255, 200, 0),    # pawn: cyan
    "N": (0, 165, 255),    # knight: orange
    "B": (0, 255, 255),    # bishop: yellow
    "R": (255, 80, 255),   # rook: magenta
    "Q": (200, 80, 200),   # queen: purple
    "K": (0, 50, 255),     # king: red
}


def _draw_grid_and_boxes(warped_bgr: np.ndarray, dets: list[FrameDetection]) -> np.ndarray:
    img = warped_bgr.copy()
    h, w = img.shape[:2]
    overlay = img.copy()
    step_x = w / 8
    step_y = h / 8
    for i in range(1, 8):
        x = int(round(i * step_x))
        y = int(round(i * step_y))
        cv2.line(overlay, (x, 0), (x, h), (90, 200, 90), 1)
        cv2.line(overlay, (0, y), (w, y), (90, 200, 90), 1)
    cv2.addWeighted(overlay, 0.35, img, 0.65, 0, img)

    for det in dets:
        x1, y1, x2, y2 = det.box_xyxy
        x1i, y1i = int(round(x1 * w)), int(round(y1 * h))
        x2i, y2i = int(round(x2 * w)), int(round(y2 * h))
        piece_type = det.label.upper()
        side = "W" if det.label.isupper() else "B"
        color = PIECE_TYPE_COLORS.get(piece_type, (200, 200, 200))
        # Thicker border for white pieces, thinner for black — keeps color = type.
        thickness = 3 if det.label.isupper() else 2
        cv2.rectangle(img, (x1i, y1i), (x2i, y2i), color, thickness)
        text = f"{side}{piece_type} {det.score:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1i, y1i - th - 6), (x1i + tw + 4, y1i), color, -1)
        cv2.putText(
            img, text, (x1i + 2, y1i - 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA,
        )
    return img


def _resize_to_height(img: np.ndarray, target_h: int) -> np.ndarray:
    h, w = img.shape[:2]
    if h == target_h:
        return img
    scale = target_h / h
    return cv2.resize(img, (max(1, int(w * scale)), target_h), interpolation=cv2.INTER_AREA)


def _stamp(img: np.ndarray, text: str, bg: tuple[int, int, int] = (40, 40, 40)) -> None:
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.rectangle(img, (8, 8), (8 + tw + 10, 8 + th + 10), bg, -1)
    cv2.putText(
        img, text, (13, 8 + th + 4),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA,
    )


def _encode_jpeg(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


# ---------------------------------------------------------------------------
# Job-loop registry (cross-thread asyncio plumbing)
# ---------------------------------------------------------------------------


_LOOPS: dict[str, asyncio.AbstractEventLoop] = {}


def register_loop(job: JobState, loop: asyncio.AbstractEventLoop) -> None:
    _LOOPS[job.job_id] = loop


def _loop_for(job: JobState) -> asyncio.AbstractEventLoop:
    return _LOOPS[job.job_id]


__all__ = ["VideoPipeline", "register_loop"]


def video_path_from_upload(upload_dir: Path, filename: str) -> Path:
    safe = Path(filename).name
    return upload_dir / safe
