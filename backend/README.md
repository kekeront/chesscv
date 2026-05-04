# Chess Vision — Backend

FastAPI service that accepts an MP4 upload, runs a custom CNN object detector
(PyTorch, anchor-free YOLO-lite) on each sampled frame, auto-detects the
chessboard, maps detections to squares, and streams FEN updates over SSE.

## Stack

- **FastAPI + sse-starlette** — HTTP + Server-Sent Events
- **PyTorch** — `app.vision.model.ChessDetector` (custom, ~3M params)
- **OpenCV** — board corner detection + perspective warp
- **python-chess** — board state + FEN encoding

## Layout

```
app/
  main.py                 FastAPI app + lifespan
  api/upload.py           POST /upload, GET /jobs/{id}
  api/stream.py           GET /stream/{id}  (SSE)
  core/config.py          Settings (env-prefix: CV_)
  core/jobs.py            In-memory job registry
  vision/
    classes.py            12 piece classes (P,N,B,R,Q,K,p,n,b,r,q,k)
    model.py              ChessDetector (backbone + head), DetectorLoss, decode
    dataset.py            YOLO-format dataset loader
    train.py              Training entry point
    inference.py          Load weights + per-frame inference
    board.py              Auto-detect 4 corners + perspective warp (OpenCV)
    squares.py            Detection -> 8x8 grid -> chess.Board -> FEN
    pipeline.py           Frame loop + queue updates
weights/                  Drop trained chess.pt here
data/
  uploads/                User-uploaded MP4s
  chess/                  (Optional) training dataset root
```

## Install

```bash
cd backend
uv sync
```

## Run

```bash
uv run uvicorn app.main:app --reload --host 127.0.0.1 --port 8001
```

If `weights/chess.pt` is missing the server logs a warning and runs in
**degraded mode** — uploads succeed and the SSE stream emits empty boards.

## Train

The detector consumes YOLO-format labels:

```
data/chess/
  images/train/*.jpg       images (any size)
  images/val/*.jpg
  labels/train/*.txt       per-image: "<cls_id> <cx> <cy> <w> <h>" normalized
  labels/val/*.txt
```

Class IDs must match the order in `app/vision/classes.py` (P=0, N=1, … k=11).

```bash
uv run python -m app.vision.train \
    --data ./data/chess \
    --epochs 60 \
    --batch-size 16 \
    --device cuda \
    --output ./weights/chess.pt
```

## API

| Method | Path                  | Purpose                                  |
| ------ | --------------------- | ---------------------------------------- |
| GET    | `/health`             | liveness + weights-loaded flag           |
| POST   | `/upload`             | upload MP4, returns `{ job_id, … }`      |
| GET    | `/jobs/{job_id}`      | poll job status (frames processed, etc.) |
| GET    | `/stream/{job_id}`    | SSE stream of `position` events + `done` |

### SSE event payload (`event: position`)

```json
{
  "job_id": "ab12cd34",
  "frame_index": 144,
  "timestamp_s": 6.0,
  "fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
  "board_detected": true,
  "detections": [
    {"label": "P", "score": 0.94, "box_xyxy": [0.12, 0.78, 0.20, 0.93]}
  ]
}
```

## Configuration (env vars)

All env vars use the `CV_` prefix:

| Var                         | Default                    | Description                          |
| --------------------------- | -------------------------- | ------------------------------------ |
| `CV_DEVICE`                 | `cpu`                      | `cpu` / `cuda` / `mps`               |
| `CV_INPUT_SIZE`             | `416`                      | square edge fed to detector          |
| `CV_SAMPLE_EVERY_N_FRAMES`  | `6`                        | process 1 frame in N                 |
| `CV_SCORE_THRESHOLD`        | `0.35`                     | min confidence to emit a detection   |
| `CV_NMS_IOU_THRESHOLD`      | `0.45`                     | IoU threshold for NMS                |
| `CV_CORS_ORIGINS`           | `["http://localhost:3000"]`| allowed CORS origins (JSON list)     |
| `CV_WEIGHTS_PATH`           | `weights/chess.pt`         | trained model weights                |
