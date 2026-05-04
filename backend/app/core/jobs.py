from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .game import GameTracker, MoveDetector


@dataclass
class JobState:
    job_id: str
    video_path: Path
    state: str = "pending"  # pending | running | completed | failed
    frames_processed: int = 0
    frames_total: int | None = None
    fps: float | None = None
    error: str | None = None
    # Manual board corners in normalized [0,1] coords on the source frame, ordered
    # TL, TR, BR, BL. When set, the pipeline skips auto-detection.
    manual_corners: list[tuple[float, float]] | None = None
    # Cached source frame (BGR) for the preview endpoint, so we don't reopen the
    # file on every request.
    preview_frame_jpeg: bytes | None = None
    queue: asyncio.Queue[dict[str, Any] | None] = field(default_factory=asyncio.Queue)
    # Authoritative game state (legal moves, PGN export).
    tracker: GameTracker = field(default_factory=GameTracker)
    # Slice-based diff detector — populated lazily once we have a tracker board.
    move_detector: MoveDetector | None = None
    # When True, the next sampled frame's piece classifier output will be used
    # to SEED the engine's starting board (so the legal-move filter has a real
    # mid-game basis instead of the standard chess opening). Cleared after seed.
    needs_init_position: bool = True
    # Bumped whenever manual_corners changes; pipeline drops cached_warp.
    corners_revision: int = 0

    def __post_init__(self) -> None:
        # Wire the detector to the tracker's board so they share state.
        if self.move_detector is None:
            self.move_detector = MoveDetector(board=self.tracker.board)

    def reset_move_detector(self) -> None:
        """Drop the stable reference and re-arm the initial-position seed.
        Called when manual_corners changes — the previous warp is invalid."""
        self.move_detector = MoveDetector(board=self.tracker.board)
        self.corners_revision += 1
        self.needs_init_position = True


class JobRegistry:
    """In-memory registry of video processing jobs.

    For production, swap this for Redis + a real worker. This is intentionally
    minimal so a single uvicorn process can demo end-to-end.
    """

    def __init__(self) -> None:
        self._jobs: dict[str, JobState] = {}

    def create(self, video_path: Path) -> JobState:
        job_id = uuid.uuid4().hex[:12]
        job = JobState(job_id=job_id, video_path=video_path)
        self._jobs[job_id] = job
        return job

    def get(self, job_id: str) -> JobState | None:
        return self._jobs.get(job_id)


registry = JobRegistry()
