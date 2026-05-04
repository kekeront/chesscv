"""Download a YouTube video and dump frames to a directory for labeling.

Usage:

    cd backend
    uv run python -m scripts.fetch_yt_frames \
        --url "https://www.youtube.com/watch?v=XXXXXXXXXXX" \
        --out ./data/board/raw \
        --every 3.0 \
        --max-frames 200

Notes:
  * Requires `ffmpeg` on PATH (yt-dlp uses it for muxing).
  * Frames are saved as `<video_id>_<frame_idx:06d>.jpg` so multiple videos
    can share the same raw directory without name collisions.
  * The downloaded mp4 is kept under `<out>/_videos/` for reuse; delete that
    subdir if you want to re-download.
"""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path

import cv2

log = logging.getLogger("fetch_yt_frames")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--url", required=True, help="YouTube URL")
    p.add_argument("--out", type=Path, required=True, help="Output directory for raw frames")
    p.add_argument("--every", type=float, default=3.0, help="Sample one frame every N seconds")
    p.add_argument("--max-frames", type=int, default=200, help="Cap on frames per video")
    p.add_argument(
        "--format",
        default="best[ext=mp4][height<=720]/best[height<=720]/best",
        help="yt-dlp format selector (default: <=720p mp4)",
    )
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    video_dir = args.out / "_videos"
    video_dir.mkdir(parents=True, exist_ok=True)

    video_path, video_id = _download(args.url, video_dir, args.format)
    log.info("downloaded %s -> %s", video_id, video_path)

    saved = _extract_frames(
        video_path=video_path,
        out_dir=args.out,
        video_id=video_id,
        every_seconds=args.every,
        max_frames=args.max_frames,
    )
    log.info("saved %d frames to %s", saved, args.out)


def _download(url: str, video_dir: Path, fmt: str) -> tuple[Path, str]:
    """Download via yt-dlp; return (path, video_id)."""
    from yt_dlp import YoutubeDL

    out_template = str(video_dir / "%(id)s.%(ext)s")
    opts = {
        "format": fmt,
        "outtmpl": out_template,
        "quiet": True,
        "noprogress": True,
        "merge_output_format": "mp4",
    }
    with YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        if info is None:
            raise RuntimeError(f"yt-dlp returned no info for {url}")
        video_id = info["id"]
        ext = info.get("ext", "mp4")
        # `prepare_filename` is the canonical way but post-merge we typically
        # land on .mp4 regardless; build the path defensively.
        path = video_dir / f"{video_id}.{ext}"
        if not path.is_file():
            # Fallback: try .mp4 (post-merge).
            alt = video_dir / f"{video_id}.mp4"
            if alt.is_file():
                path = alt
            else:
                raise FileNotFoundError(f"Downloaded file not found: tried {path}, {alt}")
    return path, _safe_id(video_id)


def _safe_id(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", s)


def _extract_frames(
    video_path: Path,
    out_dir: Path,
    video_id: str,
    every_seconds: float,
    max_frames: int,
) -> int:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open: {video_path}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        stride = max(1, int(round(fps * every_seconds)))
        log.info("fps=%.2f stride=%d (one frame every %.2fs)", fps, stride, every_seconds)

        idx = 0
        saved = 0
        while saved < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % stride == 0:
                out_path = out_dir / f"{video_id}_{idx:06d}.jpg"
                cv2.imwrite(str(out_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
                saved += 1
            idx += 1
        return saved
    finally:
        cap.release()


if __name__ == "__main__":
    main()
