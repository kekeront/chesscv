"""POST /upload — accept an MP4 and start a processing job."""

from __future__ import annotations

import asyncio
import uuid

import cv2
from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field

from ..core.config import settings
from ..core.jobs import registry
from ..schemas import JobCreated, JobStatus
from ..vision.pipeline import register_loop


class CornersPayload(BaseModel):
    corners: list[tuple[float, float]] = Field(
        ...,
        description="Four (x, y) points in normalized [0,1] frame coords, ordered TL, TR, BR, BL.",
        min_length=4,
        max_length=4,
    )

router = APIRouter(tags=["upload"])

ALLOWED_TYPES = {"video/mp4", "video/quicktime", "video/x-matroska", "video/webm"}


@router.post("/upload", response_model=JobCreated)
async def upload_video(request: Request, file: UploadFile = File(...)) -> JobCreated:
    if file.content_type and file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported content-type {file.content_type!r}; expected an MP4-like video.",
        )
    suffix = ""
    if file.filename:
        dot = file.filename.rfind(".")
        if dot != -1:
            suffix = file.filename[dot:]
    out_path = settings.upload_dir / f"{uuid.uuid4().hex}{suffix or '.mp4'}"

    bytes_written = 0
    with out_path.open("wb") as out:
        while chunk := await file.read(1024 * 1024):
            out.write(chunk)
            bytes_written += len(chunk)
    if bytes_written == 0:
        out_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Empty file")

    job = registry.create(out_path)

    pipeline = request.app.state.pipeline
    loop = asyncio.get_running_loop()
    register_loop(job, loop)
    asyncio.create_task(pipeline.run(job))

    return JobCreated(job_id=job.job_id, filename=file.filename or out_path.name, bytes=bytes_written)


@router.get("/jobs/{job_id}", response_model=JobStatus)
async def get_job(job_id: str) -> JobStatus:
    job = registry.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown job")
    state = job.state
    if state not in {"pending", "running", "completed", "failed"}:
        state = "pending"
    return JobStatus(
        job_id=job.job_id,
        state=state,  # type: ignore[arg-type]
        frames_processed=job.frames_processed,
        frames_total=job.frames_total,
        fps=job.fps,
        error=job.error,
    )


@router.get("/jobs/{job_id}/preview")
async def get_preview(job_id: str) -> Response:
    """Return the first frame of the uploaded video as a JPEG.

    Frontend uses this to show the user a still they can click 4 corners on.
    """
    job = registry.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown job")
    if job.preview_frame_jpeg is None:
        cap = cv2.VideoCapture(str(job.video_path))
        ok, frame = cap.read()
        cap.release()
        if not ok:
            raise HTTPException(status_code=500, detail="Could not decode first frame")
        success, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not success:
            raise HTTPException(status_code=500, detail="JPEG encode failed")
        job.preview_frame_jpeg = buf.tobytes()
    return Response(content=job.preview_frame_jpeg, media_type="image/jpeg")


@router.post("/jobs/{job_id}/corners")
async def set_corners(job_id: str, payload: CornersPayload) -> dict[str, bool]:
    """Lock board corners for a job. The pipeline uses these on every frame.

    Resets the move detector and re-arms the camera-driven initial-position
    seed — any state acquired against the prior (auto-detected) warp is now
    invalid.
    """
    job = registry.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown job")
    job.manual_corners = list(payload.corners)
    job.reset_move_detector()
    return {"ok": True}
