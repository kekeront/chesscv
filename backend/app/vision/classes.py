"""Chess piece class definitions.

The detector predicts 12 piece classes. Empty squares are inferred at the
square-mapping stage rather than being a detection class.
"""

from __future__ import annotations

# Order matters: index = class id used by the model.
PIECE_CLASSES: tuple[str, ...] = (
    "P",  # white pawn
    "N",  # white knight
    "B",  # white bishop
    "R",  # white rook
    "Q",  # white queen
    "K",  # white king
    "p",  # black pawn
    "n",  # black knight
    "b",  # black bishop
    "r",  # black rook
    "q",  # black queen
    "k",  # black king
)

NUM_CLASSES = len(PIECE_CLASSES)
CLASS_TO_IDX: dict[str, int] = {c: i for i, c in enumerate(PIECE_CLASSES)}
IDX_TO_CLASS: dict[int, str] = {i: c for i, c in enumerate(PIECE_CLASSES)}
