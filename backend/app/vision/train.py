"""Training entry point for the custom chess detector.

Usage:

    uv run python -m app.vision.train \
        --data ./data/chess \
        --epochs 60 \
        --batch-size 16 \
        --device cuda \
        --output ./weights/chess.pt
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from .dataset import ChessYoloDataset, iterate_batches
from .model import ChessDetector, DetectorLoss, build_targets


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True, help="Dataset root (with images/ and labels/)")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--output", type=Path, default=Path("weights/chess.pt"))
    p.add_argument("--resume", type=Path, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    train_ds = ChessYoloDataset(args.data, split="train", augment=True)
    val_ds = ChessYoloDataset(args.data, split="val", augment=False)
    print(f"train={len(train_ds)} val={len(val_ds)} device={device}")

    model = ChessDetector().to(device)
    if args.resume and args.resume.is_file():
        state = torch.load(args.resume, map_location=device)
        model.load_state_dict(state["model"])
        print(f"resumed from {args.resume}")

    optim = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = CosineAnnealingLR(optim, T_max=args.epochs)
    loss_fn = DetectorLoss()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        seen = 0
        running = 0.0
        for imgs, gts in iterate_batches(train_ds, args.batch_size, shuffle=True):
            imgs = imgs.to(device, non_blocking=True)
            for g in gts:
                g.cls = g.cls.to(device)
                g.cxcywh = g.cxcywh.to(device)
            preds = model(imgs)
            obj, box, cls = build_targets(gts, device=device)
            loss, parts = loss_fn(preds, obj, box, cls)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optim.step()
            running += loss.item() * imgs.size(0)
            seen += imgs.size(0)

        sched.step()
        train_loss = running / max(seen, 1)
        val_loss = _validate(model, val_ds, args.batch_size, device, loss_fn)
        elapsed = time.time() - t0
        print(
            f"epoch {epoch:03d}  train={train_loss:.4f}  val={val_loss:.4f}  "
            f"lr={sched.get_last_lr()[0]:.2e}  ({elapsed:.1f}s)"
        )

        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {"model": model.state_dict(), "epoch": epoch, "val_loss": val_loss},
                args.output,
            )
            print(f"  -> saved {args.output}")


@torch.no_grad()
def _validate(
    model: ChessDetector,
    ds: ChessYoloDataset,
    batch_size: int,
    device: torch.device,
    loss_fn: DetectorLoss,
) -> float:
    model.eval()
    seen = 0
    running = 0.0
    for imgs, gts in iterate_batches(ds, batch_size, shuffle=False):
        imgs = imgs.to(device, non_blocking=True)
        for g in gts:
            g.cls = g.cls.to(device)
            g.cxcywh = g.cxcywh.to(device)
        preds = model(imgs)
        obj, box, cls = build_targets(gts, device=device)
        loss, _ = loss_fn(preds, obj, box, cls)
        running += loss.item() * imgs.size(0)
        seen += imgs.size(0)
    return running / max(seen, 1)


if __name__ == "__main__":
    main()
