"""Map detections (in warped 8x8 image coords) to the 8x8 grid and emit FEN.

Conventions:

  * The warped image's top-left corner corresponds to a8 (rank 8, file a),
    matching how a player sees the board with white at the bottom.
  * The detector emits boxes in normalized [0, 1] coords. Detection origin
    is the same warped image, so x grows with files (a -> h) and y grows
    *downward*, meaning rank 8 -> rank 1.
  * For each square, the detection with the highest confidence whose center
    falls within the square wins.
"""

from __future__ import annotations

from dataclasses import dataclass

import chess

from .inference import FrameDetection


@dataclass
class SquareAssignment:
    square: chess.Square
    label: str
    score: float


def detections_to_board(
    detections: list[FrameDetection],
    side_to_move: str = "w",
) -> tuple[chess.Board, list[SquareAssignment]]:
    """Build a chess.Board from raw detections.

    Returns the board and the per-square winning assignments (for debugging /
    visualization).
    """
    # board[file 0..7][rank 0..7] where rank 0 = rank 1 (white back rank).
    grid: list[list[tuple[str, float] | None]] = [[None] * 8 for _ in range(8)]

    for det in detections:
        x1, y1, x2, y2 = det.box_xyxy
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        # Use the foot of the bbox for tall pieces (king/queen). Helps when a
        # piece's bounding box overlaps the square behind it.
        cy_foot = y2 - 0.15 * (y2 - y1)

        file_idx = _clip(int(cx * 8), 0, 7)
        rank_from_top = _clip(int(cy_foot * 8), 0, 7)
        rank_idx = 7 - rank_from_top

        prev = grid[file_idx][rank_idx]
        if prev is None or det.score > prev[1]:
            grid[file_idx][rank_idx] = (det.label, det.score)

    board = chess.Board.empty()
    assignments: list[SquareAssignment] = []
    for f in range(8):
        for r in range(8):
            cell = grid[f][r]
            if cell is None:
                continue
            label, score = cell
            sq = chess.square(f, r)
            try:
                board.set_piece_at(sq, chess.Piece.from_symbol(label))
            except ValueError:
                continue
            assignments.append(SquareAssignment(square=sq, label=label, score=score))

    board.turn = chess.WHITE if side_to_move == "w" else chess.BLACK
    return board, assignments


def board_to_fen(board: chess.Board) -> str:
    """Return a FEN string for a position-only board (no castling/EP tracking)."""
    return board.fen()


def _clip(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, v))
