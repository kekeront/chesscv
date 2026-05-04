from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

PieceCode = Literal[
    "P", "N", "B", "R", "Q", "K",
    "p", "n", "b", "r", "q", "k",
]


class JobCreated(BaseModel):
    job_id: str
    filename: str
    bytes: int


class JobStatus(BaseModel):
    job_id: str
    state: Literal["pending", "running", "completed", "failed"]
    frames_processed: int = 0
    frames_total: int | None = None
    fps: float | None = None
    error: str | None = None


class Detection(BaseModel):
    label: PieceCode
    score: float
    box_xyxy: tuple[float, float, float, float] = Field(
        ..., description="Bounding box on the warped 8x8 canonical view, normalized to [0,1]."
    )


class PositionUpdate(BaseModel):
    job_id: str
    frame_index: int
    timestamp_s: float
    fen: str
    board_detected: bool
    detections: list[Detection]
    annotated_b64: str | None = Field(
        default=None,
        description="Base64 JPEG of the warped board with detection boxes drawn (None when no board detected).",
    )
