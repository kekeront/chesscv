# Chess Vision

Computer-vision app that watches an MP4 of a chess game and live-transcribes the
position into FEN. Custom CNN (PyTorch, anchor-free YOLO-lite) on the backend,
Next.js + react-chessboard on the frontend, Turborepo to drive them with a
single command.

```
project/
├── backend/      FastAPI + custom PyTorch detector (uv-managed)
├── frontend/     Next.js 15 (App Router) + Tailwind + react-chessboard
├── turbo.json    Pipeline config
└── package.json  npm workspaces + turbo scripts
```

## How it works

Two custom CNNs run per sampled frame:

1. **Board CNN** (`app/vision/board_cnn.py` — `BoardKeypointCNN`): a YOLO-style
   keypoint regressor that directly outputs the 4 outer board corners
   (TL, TR, BR, BL) in normalized image coords. Single object per frame, anchor-free,
   ~3M params. Robust to broadcast footage where pieces obscure inner corners.
   Falls back to classical CV (`findChessboardCornersSB` + contour heuristic) when
   weights are missing.
2. **Piece CNN** (`app/vision/model.py` — `ChessDetector`): a custom YOLO-lite
   anchor-free detector with **12 distinct classes** — pawn, knight, bishop,
   rook, queen, king for both colors. Each detection emits `(label, score, bbox)`.

Pipeline:

1. **Upload.** Frontend POSTs an MP4 to `/upload`; FastAPI saves it and registers a job.
2. **Decode.** Backend loops frames with OpenCV, sampling every Nth frame.
3. **Board CNN** predicts 4 corners on the source frame → perspective-warp to 800×800.
4. **Piece CNN** runs on the warped image → 12-class detections.
5. **Map to squares.** Detection centers (foot-biased) → 8×8 grid → `chess.Board` → FEN.
6. **Stream.** SSE pushes per-frame `position` events with FEN, per-type detection list, and an annotated JPEG.
7. **Visualize.** Frontend renders the digital board live + a validation panel with the warped frame, color-coded boxes per piece type, and per-type counts.

## One-time setup

You need:

* Node 20.11+ and npm
* Python 3.11+ and [`uv`](https://docs.astral.sh/uv/)

```bash
git clone <this repo>
cd project
npm install            # installs turbo and frontend deps
npm run setup          # runs `uv sync` for backend + `npm install` for frontend
```

Then drop your trained weights at:
* `backend/weights/board.pt` — `BoardKeypointCNN` (board-corner detection)
* `backend/weights/chess.pt` — `ChessDetector` (12-class piece detection)

Without weights the backend boots in **degraded mode**: the board path falls
back to classical CV (works only on simple, top-down footage), and no piece
detections are produced. Useful for verifying the plumbing before training.

## Run dev (single command)

```bash
npm run dev
```

Turborepo starts both services in parallel:

* `http://127.0.0.1:8001` — FastAPI (with `--reload`)
* `http://localhost:3000` — Next.js (with HMR)

Stop with `Ctrl-C` once and Turborepo tears both down.

## Type-check both workspaces

```bash
npm run typecheck      # runs pyright on backend + tsc on frontend
```

## Train the detectors

### Piece detector (12 classes, YOLO-format)

```bash
cd backend
uv run python -m app.vision.train \
    --data ./data/chess \
    --epochs 60 \
    --batch-size 16 \
    --device cuda \
    --output ./weights/chess.pt
```

Dataset layout (per-image label rows: `<cls> <cx> <cy> <w> <h>` normalized).
Class IDs match `app/vision/classes.py`: P=0, N=1, B=2, R=3, Q=4, K=5,
p=6, n=7, b=8, r=9, q=10, k=11.

### Board-corner CNN (4 keypoints)

```bash
uv run python -m app.vision.train_board \
    --data ./data/board \
    --epochs 80 \
    --batch-size 32 \
    --device cuda \
    --output ./weights/board.pt
```

Dataset layout — one label file per image with 8 numbers on a single line:

```
tl_x tl_y tr_x tr_y br_x br_y bl_x bl_y
```

All values normalized to `[0, 1]` over the source image, ordered TL, TR, BR, BL
(top-left, top-right, bottom-right, bottom-left of the playing surface).

## API surface

| Method | Path                  | Purpose                                 |
| ------ | --------------------- | --------------------------------------- |
| GET    | `/health`             | liveness + `weights_loaded` flag        |
| POST   | `/upload`             | multipart MP4, returns `{ job_id, … }`  |
| GET    | `/jobs/{job_id}`      | job state + frames processed            |
| GET    | `/stream/{job_id}`    | SSE — `position` events, `done` on end  |

## Configuration

Backend reads env vars with the `CV_` prefix (see `backend/README.md`). The
frontend reads `NEXT_PUBLIC_API_BASE_URL` (defaults to `http://127.0.0.1:8001`).

## Limitations / next steps

* The board-corner detector is a classical OpenCV heuristic — works for steady
  cameras with the whole board visible. For arbitrary footage, swap in a
  segmentation model.
* The square-mapping step is greedy (highest-confidence box wins each square).
  A Hungarian assignment over multiple frames would reject piece-on-piece flicker.
* No tracking across frames yet — each frame is decoded independently. Adding a
  Kalman filter on detections would smooth jitter.
* Side-to-move and castling rights are not inferred from the video; FEN uses
  defaults. Move legality could be enforced via `python-chess` to reject impossible jumps.
