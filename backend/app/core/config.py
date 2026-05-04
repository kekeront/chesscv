from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CV_", env_file=".env", extra="ignore")

    # Optional local paths to override the HuggingFace-cached ONNX models.
    # Leave unset to auto-download from HuggingFace on first startup.
    piece_model_path: Path | None = Field(default=None)
    board_model_path: Path | None = Field(default=None)

    upload_dir: Path = Field(default=ROOT / "data" / "uploads")
    sample_every_n_frames: int = Field(default=6, description="Process 1 in every N frames")
    score_threshold: float = Field(default=0.35)
    nms_iou_threshold: float = Field(default=0.45)
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:3000"])


settings = Settings()
settings.upload_dir.mkdir(parents=True, exist_ok=True)
