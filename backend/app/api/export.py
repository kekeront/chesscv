"""Export endpoints — PGN download and game state JSON."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from fastapi.responses import PlainTextResponse

from ..core.jobs import registry

router = APIRouter(tags=["export"])


@router.get("/games/{job_id}/pgn", response_class=PlainTextResponse)
async def get_pgn(job_id: str) -> PlainTextResponse:
    job = registry.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown job")
    pgn = job.tracker.to_pgn()
    return PlainTextResponse(
        pgn,
        media_type="application/x-chess-pgn",
        headers={"Content-Disposition": f'attachment; filename="{job_id}.pgn"'},
    )


@router.get("/games/{job_id}")
async def get_game(job_id: str) -> dict:
    job = registry.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown job")
    return job.tracker.to_dict()
