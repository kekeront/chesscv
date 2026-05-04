# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

### Start both services (single command from project root)
```bash
npm run dev          # Turborepo starts backend (port 8001) + frontend (port 3000) in parallel
```

### Individual services
```bash
# Backend only (from backend/)
uv run uvicorn app.main:app --reload --host 127.0.0.1 --port 8001

# Frontend only (from frontend/)
npm run dev
```

### Type-checking (never run a build to verify)
```bash
npm run typecheck                        # both workspaces via Turborepo
cd backend && uv run pyright app/        # backend only
cd frontend && npx tsc --noEmit          # frontend only
```

### Linting
```bash
cd backend && uv run ruff check app/
cd frontend && npm run lint
```

### Kill a port
```bash
fuser -k <port>/tcp
```

### Install dependencies
```bash
npm run setup     # uv sync for backend + npm install for frontend
```

### Training (must run from `backend/` — the `app` module won't resolve from project root)
```bash
cd backend
uv run python -m app.vision.train \
    --data ./data/chess --epochs 60 --batch-size 16 --device cuda --output ./weights/chess.pt

uv run python -m app.vision.train_board \
    --data ./data/board --epochs 80 --batch-size 32 --device cuda --output ./weights/board.pt
```

## Architecture

### Monorepo layout
Turborepo + npm workspaces. `backend/` is Python (uv), `frontend/` is TypeScript (npm). Both are driven together via root `package.json` scripts.

### Backend (FastAPI, port 8001)

**Inference pipeline per frame:**
1. `BoardSegInference` (`board_inference.py`) — ONNX segmentation model (`yamero999/ultimate-v2-chess-onnx`, 256×256 input) outputs a binary mask → contour → 4 corners. Falls back to classical CV in `board.py` (`findChessboardCornersSB` → contour heuristic) if mask can't be reduced to 4 points.
2. `board.py:make_warp` — perspective-warps the frame to a canonical 800×800 image using the 4 corners.
3. `ChessInference` (`inference.py`) — YOLOv8m ONNX model (`NAKSTStudio/yolov8m-chess-piece-detection`, 640×640 input, 13 classes: `board` + 12 pieces). Returns `FrameDetection` list with normalized [0,1] box coords.
4. `squares.py:detections_to_board` — maps detection centers (foot-biased for tall pieces) to the 8×8 grid. Top-left of warped image = a8; x grows a→h, y grows rank8→rank1. Builds a `chess.Board`, emits FEN.

**Both ONNX models auto-download from HuggingFace on first startup** and cache to `~/.cache/huggingface/hub/`. Override with env vars `CV_PIECE_MODEL_PATH` / `CV_BOARD_MODEL_PATH`.

**API layer** (`app/api/`): `upload.py` handles `POST /upload` (saves MP4, spawns `VideoPipeline` in a thread executor, returns `job_id`). `stream.py` handles `GET /stream/{job_id}` (SSE; emits `position` events with FEN + annotated JPEG, then a `done` event). Jobs are in-memory (`core/jobs.py`) — no database.

**Config** (`core/config.py`): all env vars use the `CV_` prefix. Key ones: `CV_DEVICE`, `CV_SAMPLE_EVERY_N_FRAMES` (default 6), `CV_SCORE_THRESHOLD` (default 0.35).

**Training scripts** (`vision/train.py`, `vision/train_board.py`) and the custom model definitions (`model.py` — `ChessDetector`, `board_cnn.py` — `BoardKeypointCNN`) are kept for potential fine-tuning but are not in the active inference path. The live inference path is ONNX-only.

### Frontend (Next.js 15 App Router, port 3000)

Single page (`app/page.tsx`) owns all state: upload → stream → display. It's a client component that manages `StreamState`, the list of `PositionUpdate`s, and the "follow live vs. pinned frame" mode.

- `lib/api.ts` — `uploadVideo()` (POST), `subscribePositions()` (EventSource wrapper returning an unsubscribe fn)
- `lib/types.ts` — shared TypeScript types mirroring the SSE payload
- Components (`components/`) are pure display: `LiveBoard` (react-chessboard), `AnnotatedFrame` (base64 JPEG + detection overlay), `VideoPreview`, `VideoUpload`, `PositionTimeline`
- `NEXT_PUBLIC_API_BASE_URL` controls the backend URL (defaults to `http://127.0.0.1:8001`)

### Key invariants
- Detection boxes from `ChessInference.infer()` are always normalized [0,1] relative to the **warped** 800×800 image, not the original frame.
- `_order_corners` in `board.py` re-orders any 4 points to TL/TR/BR/BL using sum/diff heuristic (reliable for boards tilted <45°).
- The SSE stream strips keys prefixed with `_` (private pipeline metadata) before sending to the frontend.
