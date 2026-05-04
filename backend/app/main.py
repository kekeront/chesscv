"""FastAPI application entry point."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .api.export import router as export_router
from .api.stream import router as stream_router
from .api.upload import router as upload_router
from .core.config import settings
from .vision.board_inference import BoardSegInference
from .vision.fasterrcnn_inference import FasterRCNNInference
from .vision.pipeline import VideoPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("chess_vision")

FASTERRCNN_WEIGHTS = Path(__file__).resolve().parents[1] / "weights" / "chess_fasterrcnn.pt"


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Loading board segmentation model…")
    board_inference = BoardSegInference(model_path=settings.board_model_path)

    log.info("Loading Faster R-CNN piece detector…")
    weights = settings.piece_model_path or FASTERRCNN_WEIGHTS
    device = "cuda"
    inference = FasterRCNNInference(
        weights_path=weights,
        device=device,
        score_threshold=settings.score_threshold,
    )

    app.state.inference = inference
    app.state.board_inference = board_inference
    app.state.pipeline = VideoPipeline(inference, board_inference)
    yield


app = FastAPI(title="Chess Vision API", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(upload_router)
app.include_router(stream_router)
app.include_router(export_router)


@app.get("/health")
async def health() -> dict[str, object]:
    return {
        "ok": True,
        "board_model_loaded": app.state.board_inference.loaded,
        "piece_model_loaded": app.state.inference.loaded,
    }
