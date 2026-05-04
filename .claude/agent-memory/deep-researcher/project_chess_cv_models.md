---
name: Chess CV Pretrained Models Research
description: Concrete pretrained models found for chessboard detection and chess piece detection — URLs, formats, classes, and load code
type: project
---

Research conducted 2026-05-04. Key verified model downloads for two chess CV tasks.

## Task 1: Chessboard Detection

**Best option — Board segmentation (ONNX, no account needed):**
- Model: `yamero999/ultimate-v2-chess-onnx` on HuggingFace
- File: `ultimate_v2_breakthrough_accurate.onnx` (2.19 MB)
- Direct URL: `https://huggingface.co/yamero999/ultimate-v2-chess-onnx/resolve/main/ultimate_v2_breakthrough_accurate.onnx`
- Output: 256x256 binary segmentation mask, Dice=1.0 on test set
- Runtime: onnxruntime, ~15ms CPU
- License: Apache 2.0

**Roboflow Universe corner detection models (require API key for .pt download, use roboflow inference SDK):**
- `chessreff/chessboard-corner-detection` — 117 images, 4 corner classes
- `chicco94/chessboard-corners-detection` — 31 images
- `mouadworkspace/chess-board-corners-detection` — 75 images
- Roboflow Universe model downloads require at minimum a Basic subscription ($49/mo) for .pt/.onnx export. Free tier: API inference only.

**Whole-board bounding box:**
- `chessboarddetection/chessboard-detection-x5kxd` on Roboflow — single class "chessboard", YOLOv8, API only free tier

## Task 2: Chess Piece Detection (all 12 classes)

**Best options (direct .pt download, no account needed):**

1. `NAKSTStudio/yolov8m-chess-piece-detection` — HuggingFace
   - Files: `best.pt` (52.1 MB), `best.onnx` (104 MB)
   - Direct URLs:
     - PT: `https://huggingface.co/NAKSTStudio/yolov8m-chess-piece-detection/resolve/main/best.pt`
     - ONNX: `https://huggingface.co/NAKSTStudio/yolov8m-chess-piece-detection/resolve/main/best.onnx`
   - 13 classes: board + 12 pieces (white/black × king/queen/rook/bishop/knight/pawn)
   - Trained: 50,000+ images, 120 epochs
   - License: AGPL-3.0
   - Load: `YOLO("NAKSTStudio/yolov8m-chess-piece-detection")` or direct URL

2. `KanisornPutta/chess-model-yolov8m` — HuggingFace (originally by siromermer)
   - Direct URL: `https://huggingface.co/KanisornPutta/chess-model-yolov8m/resolve/main/chess-model-yolov8m.pt`
   - 12 classes: black-bishop, black-king, black-knight, black-pawn, black-queen, black-rook, white-bishop, white-king, white-knight, white-pawn, white-queen, white-rook
   - License: MIT
   - No mAP published

3. `acapitani/chesspiece-detection-yolo` — HuggingFace, YOLOv10n
   - File: `chesspiece-detection-model.pt` (5.77 MB)
   - Direct URL: `https://huggingface.co/acapitani/chesspiece-detection-yolo/resolve/main/chesspiece-detection-model.pt`
   - 12 classes, 4,420 training images
   - License: MIT (model), GPL-3.0 (YOLOv10 runtime)

4. `yamero999/chess-piece-detection-yolo11n` — HuggingFace, YOLO11n
   - 12 classes, input 416x416
   - License: Apache 2.0
   - Load: `YOLO("yamero999/chess-piece-detection-yolo11n")`

**Pip dependencies:**
- `uv add ultralytics` — for YOLOv8/v10/v11 .pt models
- `uv add onnxruntime` — for ONNX inference
- `uv add huggingface-hub` — for programmatic download

**Why:** user needs concrete downloadable models for a chess CV pipeline in FastAPI + Python 3.11.
**How to apply:** When suggesting chess CV models in this project, cite these specific URLs and avoid Roboflow models that require paid subscriptions for weight download.
