"""GET /stream/{job_id} — Server-Sent Events stream of FEN updates."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

from fastapi import APIRouter, HTTPException, Request
from sse_starlette.sse import EventSourceResponse

from ..core.jobs import registry

router = APIRouter(tags=["stream"])


@router.get("/stream/{job_id}")
async def stream_job(job_id: str, request: Request) -> EventSourceResponse:
    job = registry.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown job")

    async def event_source() -> AsyncIterator[dict[str, str]]:
        # Replay nothing — clients should subscribe immediately after upload.
        # Live updates only.
        while True:
            if await request.is_disconnected():
                break
            update = await job.queue.get()
            if update is None:
                yield {
                    "event": "done",
                    "data": json.dumps({"job_id": job.job_id, "state": job.state, "error": job.error}),
                }
                break
            payload = {"job_id": job.job_id, **update}
            yield {"event": "position", "data": json.dumps(payload)}

    return EventSourceResponse(event_source())
