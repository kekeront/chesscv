"""Game-state tracker + slice-based move detector.

Two complementary mechanisms live here:

1. ``GameTracker`` — authoritative ``chess.Board`` + PGN export. Accepts moves
   from any source via ``apply_external_move``.
2. ``MoveDetector`` — slow but reliable. Slices each warped frame into 64
   squares, computes per-square colour features, and detects moves by diffing
   *stable* states. Doesn't classify pieces — only asks "did this square's
   contents change?". Disambiguates the from-to pair via legal-move enumeration.

The piece-detector is reduced to a visualisation aid; the diff detector is the
source of truth for moves.
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from io import StringIO
from typing import Iterable

import chess
import chess.pgn
import cv2
import numpy as np

log = logging.getLogger(__name__)

# Chess square index 0 = a1, ..., 63 = h8. The pipeline uses (file, rank) where
# rank 0 = white back rank, matching python-chess.

WINDOW = 3      # number of recent detections to consider
MIN_AGREE = 2   # how many of WINDOW must match for a square to be "stable"
                # Loose smoothing — the legal-move filter is the real safety net,
                # not the median window. We'd rather a single legal move land
                # than smooth-out a real move because of one bad neighbour frame.


@dataclass
class MoveRecord:
    ply: int                 # 1-indexed
    san: str                 # e.g. "Nf3"
    uci: str                 # e.g. "g1f3"
    fen_after: str
    timestamp_s: float       # video timestamp
    frame_index: int


@dataclass
class GameTracker:
    """Per-job game-state tracker."""

    board: chess.Board = field(default_factory=chess.Board)
    pgn_game: chess.pgn.Game = field(default_factory=chess.pgn.Game)
    pgn_node: chess.pgn.GameNode = field(init=False)
    moves: list[MoveRecord] = field(default_factory=list)
    # Default to standard starting position. The user is filming a real game in
    # progress; without this assumption the noisy detector never produces a
    # frame that matches the starting position byte-for-byte and the tracker
    # never arms. Legal-move filtering still rejects everything illegal.
    started: bool = True
    _history: deque[dict[chess.Square, str]] = field(default_factory=lambda: deque(maxlen=WINDOW))
    _last_committed: dict[chess.Square, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.pgn_node = self.pgn_game
        self.pgn_game.headers["Event"] = "Chess Vision Live Capture"
        self.pgn_game.headers["Site"] = "chess-vision"
        self.pgn_game.headers["Date"] = datetime.now(timezone.utc).strftime("%Y.%m.%d")
        self.pgn_game.headers["White"] = "?"
        self.pgn_game.headers["Black"] = "?"
        self.pgn_game.headers["Result"] = "*"
        self._last_committed = _board_to_dict(self.board)

    # -----------------------------------------------------------------
    # Per-frame entry point — fed from VideoPipeline
    # -----------------------------------------------------------------
    def observe(
        self,
        per_square: dict[chess.Square, str],
        timestamp_s: float,
        frame_index: int,
    ) -> MoveRecord | None:
        """Record one frame's detection and try to commit a move.

        Returns the new MoveRecord on success, or None if no move was applied.
        """
        self._history.append(per_square)

        if len(self._history) < MIN_AGREE:
            return None

        smoothed = self._smooth()

        if smoothed == self._last_committed:
            return None

        move = self._find_legal_move(smoothed)
        if move is None:
            # The candidate isn't reachable from the current board state.
            # Trust the engine — discard the observation.
            return None

        self.board.push(move)
        san = self.board.san(self.board.peek())
        rec = MoveRecord(
            ply=self.board.ply(),
            san=san,
            uci=move.uci(),
            fen_after=self.board.fen(),
            timestamp_s=timestamp_s,
            frame_index=frame_index,
        )
        self.moves.append(rec)
        self.pgn_node = self.pgn_node.add_variation(move)
        self._last_committed = _board_to_dict(self.board)

        if self.board.is_game_over():
            self.pgn_game.headers["Result"] = self.board.result()
            log.info("game over: %s", self.board.result())

        log.info("move applied: ply=%d san=%s fen=%s", rec.ply, san, rec.fen_after)
        return rec

    # -----------------------------------------------------------------
    # Smoothing
    # -----------------------------------------------------------------
    def _smooth(self) -> dict[chess.Square, str]:
        """For each square, take the most-frequent label seen in the window —
        but only if it appears ≥ MIN_AGREE times. Otherwise fall back to the
        last committed value (no change)."""
        counts: dict[chess.Square, dict[str, int]] = {}
        for snapshot in self._history:
            for sq, label in snapshot.items():
                counts.setdefault(sq, {}).setdefault(label, 0)
                counts[sq][label] += 1

        smoothed: dict[chess.Square, str] = {}
        for sq in chess.SQUARES:
            sq_counts = counts.get(sq, {})
            best_label, best_n = max(sq_counts.items(), default=("", 0), key=lambda kv: kv[1])
            if best_n >= MIN_AGREE and best_label:
                smoothed[sq] = best_label
            else:
                if sq in self._last_committed:
                    smoothed[sq] = self._last_committed[sq]
        return smoothed

    # -----------------------------------------------------------------
    # Legal-move matching
    # -----------------------------------------------------------------
    def _find_legal_move(self, candidate: dict[chess.Square, str]) -> chess.Move | None:
        for move in self.board.legal_moves:
            simulated = _board_to_dict(self.board)
            _apply(simulated, self.board, move)
            if simulated == candidate:
                return move
        return None

    # -----------------------------------------------------------------
    # External move application (used by MoveDetector)
    # -----------------------------------------------------------------
    def apply_external_move(
        self,
        move: chess.Move,
        timestamp_s: float,
        frame_index: int,
    ) -> MoveRecord | None:
        """Apply a move that was determined outside the smoothing layer
        (e.g. by the diff-based MoveDetector). Returns the recorded move on
        success, None if the move is illegal in the current position.
        """
        if move not in self.board.legal_moves:
            return None
        self.board.push(move)
        san = self.board.san(self.board.peek())
        rec = MoveRecord(
            ply=self.board.ply(),
            san=san,
            uci=move.uci(),
            fen_after=self.board.fen(),
            timestamp_s=timestamp_s,
            frame_index=frame_index,
        )
        self.moves.append(rec)
        self.pgn_node = self.pgn_node.add_variation(move)
        self._last_committed = _board_to_dict(self.board)
        if self.board.is_game_over():
            self.pgn_game.headers["Result"] = self.board.result()
            log.info("game over: %s", self.board.result())
        log.info(
            "move applied (diff): ply=%d san=%s frame=%d",
            rec.ply, san, frame_index,
        )
        return rec

    # -----------------------------------------------------------------
    # Initial position seed (camera-driven, mid-game support)
    # -----------------------------------------------------------------
    def set_initial_position(
        self,
        per_square: dict[chess.Square, str],
        turn: chess.Color = chess.WHITE,
    ) -> None:
        """Reset the engine board to a custom starting position derived from
        the piece classifier's first-frame output. Used when the video starts
        mid-game so that legal-move enumeration has a real basis.

        ``per_square`` maps chess.Square → FEN piece symbol (P/N/B/R/Q/K
        upper for white, lower for black).
        """
        self.board.clear()
        for sq, sym in per_square.items():
            try:
                self.board.set_piece_at(sq, chess.Piece.from_symbol(sym))
            except ValueError:
                continue
        self.board.turn = turn
        # Wipe castling/EP/halfmove state — without the original game's history
        # we can't infer rights, so disable them.
        self.board.castling_rights = chess.BB_EMPTY
        self.board.ep_square = None
        self.board.halfmove_clock = 0
        self.board.fullmove_number = 1

        # Rebuild the PGN with FEN + SetUp headers so the export reflects the
        # custom start.
        new_game = chess.pgn.Game()
        new_game.headers["Event"] = "Chess Vision Live Capture"
        new_game.headers["Site"] = "chess-vision"
        new_game.headers["Date"] = datetime.now(timezone.utc).strftime("%Y.%m.%d")
        new_game.headers["White"] = "?"
        new_game.headers["Black"] = "?"
        new_game.headers["Result"] = "*"
        new_game.headers["FEN"] = self.board.fen()
        new_game.headers["SetUp"] = "1"
        self.pgn_game = new_game
        self.pgn_node = new_game
        self.moves = []
        self._history.clear()
        self._last_committed = _board_to_dict(self.board)
        log.info(
            "GameTracker: initial position set from camera (%d pieces, FEN=%s)",
            len(per_square), self.board.fen(),
        )

    # -----------------------------------------------------------------
    # Export
    # -----------------------------------------------------------------
    def to_pgn(self) -> str:
        out = StringIO()
        exporter = chess.pgn.FileExporter(out)
        self.pgn_game.accept(exporter)
        return out.getvalue()

    def to_dict(self) -> dict:
        return {
            "ply": self.board.ply(),
            "fen": self.board.fen(),
            "moves": [
                {
                    "ply": m.ply,
                    "san": m.san,
                    "uci": m.uci,
                    "fen_after": m.fen_after,
                    "timestamp_s": m.timestamp_s,
                    "frame_index": m.frame_index,
                }
                for m in self.moves
            ],
            "is_game_over": self.board.is_game_over(),
            "result": self.board.result() if self.board.is_game_over() else "*",
            "started": self.started,
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _board_to_dict(board: chess.Board) -> dict[chess.Square, str]:
    out: dict[chess.Square, str] = {}
    for sq in chess.SQUARES:
        piece = board.piece_at(sq)
        if piece is not None:
            out[sq] = piece.symbol()
    return out


def _apply(d: dict[chess.Square, str], board_before: chess.Board, move: chess.Move) -> None:
    """Mutate `d` in place to reflect `move` applied to `board_before`."""
    piece = board_before.piece_at(move.from_square)
    if piece is None:
        return
    d.pop(move.from_square, None)

    if move.promotion is not None:
        promoted = chess.Piece(move.promotion, piece.color).symbol()
        d[move.to_square] = promoted
    else:
        d[move.to_square] = piece.symbol()

    # En passant capture — remove the pawn behind the destination.
    if board_before.is_en_passant(move):
        ep_sq = move.to_square + (-8 if piece.color == chess.WHITE else 8)
        d.pop(ep_sq, None)

    # Castling — also move the rook.
    if board_before.is_castling(move):
        if chess.square_file(move.to_square) == 6:  # king-side: rook h→f
            rook_from = chess.square(7, chess.square_rank(move.from_square))
            rook_to   = chess.square(5, chess.square_rank(move.from_square))
        else:                                       # queen-side: rook a→d
            rook_from = chess.square(0, chess.square_rank(move.from_square))
            rook_to   = chess.square(3, chess.square_rank(move.from_square))
        d.pop(rook_from, None)
        d[rook_to] = "R" if piece.color == chess.WHITE else "r"


_STARTING_DICT = _board_to_dict(chess.Board())


def _is_starting_position(d: dict[chess.Square, str]) -> bool:
    return d == _STARTING_DICT


# ---------------------------------------------------------------------------
# Diff-based move detector (slice-and-compare, accuracy-first)
# ---------------------------------------------------------------------------

# A square is considered "changed" when its colour-feature L2 distance from the
# previous stable reference exceeds this. Tuned for the 800×800 warp space.
_SQUARE_CHANGED_THRESHOLD = 22.0
# Tighter threshold for declaring frame == stable (no movement happening now).
_SQUARE_QUIET_THRESHOLD = 14.0
# How many consecutive frames must show the same configuration before we
# accept it as the new stable reference.
_STABILITY_FRAMES = 2


@dataclass
class MoveDetector:
    """Slice-based move detector.

    Algorithm:
      For each warped frame, extract a (8, 8, 3) RGB-mean feature.
      Maintain a *stable* reference feature set + a *candidate* under
      verification. When the candidate matches itself for ``_STABILITY_FRAMES``
      in a row AND differs from the stable reference, diff the two and pick
      the legal move whose affected-square set best matches the diff.

    This works because:
      - hands/transients are transient by definition — they don't pass the
        consecutive-frame stability check
      - real moves leave a new stable state (piece on new square, old square
        now bare wood) that persists across many sampled frames
      - legal-move enumeration uniquely identifies the move from a tiny set
        of changed squares (typically 2)
    """

    board: chess.Board
    stable_features: np.ndarray | None = None      # (8, 8, 3)
    _candidate_features: np.ndarray | None = None  # (8, 8, 3)
    _candidate_count: int = 0

    def feed_frame(self, warped_bgr: np.ndarray) -> chess.Move | None:
        """Process one warped frame. Returns a legal Move when one is detected,
        else None. Caller is responsible for applying the move to ``self.board``
        and to any external bookkeeping (PGN, SSE event, etc.)."""
        feats = _per_square_rgb_mean(warped_bgr)

        if self.stable_features is None:
            # Bootstrap: wait until we see _STABILITY_FRAMES matching frames
            # in a row, then commit them as the initial stable reference.
            if self._candidate_features is None:
                self._candidate_features = feats
                self._candidate_count = 1
                return None
            if _max_square_distance(feats, self._candidate_features) < _SQUARE_QUIET_THRESHOLD:
                self._candidate_count += 1
                if self._candidate_count >= _STABILITY_FRAMES:
                    self.stable_features = feats
                    self._candidate_features = None
                    self._candidate_count = 0
                    log.info("MoveDetector: stable reference acquired")
                return None
            self._candidate_features = feats
            self._candidate_count = 1
            return None

        # Have a stable reference. If this frame matches it, nothing changed.
        if _max_square_distance(feats, self.stable_features) < _SQUARE_QUIET_THRESHOLD:
            self._candidate_features = None
            self._candidate_count = 0
            return None

        # Frame differs from stable. Check whether it's the SAME differing
        # state as our candidate — i.e., the new state has settled.
        if self._candidate_features is None or _max_square_distance(
            feats, self._candidate_features
        ) >= _SQUARE_QUIET_THRESHOLD:
            self._candidate_features = feats
            self._candidate_count = 1
            return None

        self._candidate_count += 1
        if self._candidate_count < _STABILITY_FRAMES:
            return None

        # Candidate has been stable for enough frames AND differs from the
        # previous stable. Time to identify a move.
        changed = _changed_squares(feats, self.stable_features)
        if not changed:
            # Defensive — shouldn't happen given the QUIET_THRESHOLD gate.
            self.stable_features = feats
            self._candidate_features = None
            self._candidate_count = 0
            return None

        move = self._match_legal_move(changed)
        if move is None:
            # Diff doesn't match any legal move. Keep watching — maybe a hand
            # is still in the way and the frame isn't truly stable yet.
            return None

        # Commit: apply move to OUR copy of the board, advance stable ref.
        self.board.push(move)
        self.stable_features = feats
        self._candidate_features = None
        self._candidate_count = 0
        return move

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _match_legal_move(self, changed: set[chess.Square]) -> chess.Move | None:
        """Find the legal move whose affected-square set best matches `changed`."""
        best: chess.Move | None = None
        best_score = -1.0
        for move in self.board.legal_moves:
            affected = self._squares_affected(move)
            if not affected.issubset(changed):
                continue
            extras = changed - affected
            # Prefer moves with no extras; allow up to 2 extras (hand artefacts).
            if len(extras) > 2:
                continue
            score = 10.0 - len(extras) - 0.1 * abs(len(changed) - len(affected))
            if score > best_score:
                best_score = score
                best = move
        return best

    def _squares_affected(self, move: chess.Move) -> set[chess.Square]:
        affected: set[chess.Square] = {move.from_square, move.to_square}
        if self.board.is_en_passant(move):
            ep_sq = move.to_square + (-8 if self.board.turn == chess.WHITE else 8)
            affected.add(ep_sq)
        if self.board.is_castling(move):
            if chess.square_file(move.to_square) == 6:
                affected.update([
                    chess.square(7, chess.square_rank(move.from_square)),
                    chess.square(5, chess.square_rank(move.from_square)),
                ])
            else:
                affected.update([
                    chess.square(0, chess.square_rank(move.from_square)),
                    chess.square(3, chess.square_rank(move.from_square)),
                ])
        return affected


def _per_square_rgb_mean(warped_bgr: np.ndarray) -> np.ndarray:
    """Return an (8, 8, 3) float32 array of mean RGB inside a 60% central
    patch of each square — avoids border artefacts from the perspective warp.
    """
    h, w = warped_bgr.shape[:2]
    sh, sw = h / 8.0, w / 8.0
    rgb = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    out = np.zeros((8, 8, 3), dtype=np.float32)
    for r in range(8):
        for f in range(8):
            y0 = int(r * sh + sh * 0.20)
            y1 = int((r + 1) * sh - sh * 0.20)
            x0 = int(f * sw + sw * 0.20)
            x1 = int((f + 1) * sw - sw * 0.20)
            out[r, f] = rgb[y0:y1, x0:x1].mean(axis=(0, 1))
    return out


def _max_square_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Largest per-square Euclidean RGB distance between two feature maps."""
    return float(np.linalg.norm(a - b, axis=2).max())


def _changed_squares(a: np.ndarray, b: np.ndarray) -> set[chess.Square]:
    """Return the set of board squares whose feature differs by more than
    ``_SQUARE_CHANGED_THRESHOLD``. Warped row 0 = rank 8 of the board."""
    diffs = np.linalg.norm(a - b, axis=2)  # (8, 8)
    out: set[chess.Square] = set()
    for r in range(8):
        for f in range(8):
            if diffs[r, f] >= _SQUARE_CHANGED_THRESHOLD:
                out.add(chess.square(f, 7 - r))
    return out


def detections_to_squares(detections: Iterable) -> dict[chess.Square, str]:
    """Convert per-frame FrameDetection list → per-square FEN-symbol dict.

    Mirrors the logic in vision/squares.py but emits a flat dict for the tracker.
    Highest-confidence detection per square wins. Detection coords are normalized
    [0,1] in warped image, top-left = a8.
    """
    grid: dict[chess.Square, tuple[str, float]] = {}
    for det in detections:
        x1, y1, x2, y2 = det.box_xyxy
        cx = (x1 + x2) / 2.0
        cy_foot = y2 - 0.15 * (y2 - y1)
        file_idx = max(0, min(7, int(cx * 8)))
        rank_from_top = max(0, min(7, int(cy_foot * 8)))
        rank_idx = 7 - rank_from_top
        sq = chess.square(file_idx, rank_idx)
        prev = grid.get(sq)
        if prev is None or det.score > prev[1]:
            grid[sq] = (det.label, det.score)
    return {sq: lbl for sq, (lbl, _) in grid.items()}
