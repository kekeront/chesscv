"""Chessboard and pieces detection from video using CNN classifiers.

This script builds CNNs that:
1. Detect the chessboard in a frame
2. Classify individual squares to identify chess pieces (empty, white/black pieces)

It can be used for webcam or video-file inference.

If no saved models exist, it can generate synthetic training sets and train
the detectors on them.
"""

import argparse
import os
from pathlib import Path
from typing import Tuple, List

import cv2
import numpy as np

try:
    import tensorflow as tf
    from tensorflow.keras import layers, models
except ImportError:
    raise ImportError(
        "TensorFlow is required for this script. Install it with `pip install tensorflow`"
    )


MODEL_PATH = Path(__file__).with_name("chess_board_detector.h5")
PIECES_MODEL_PATH = Path(__file__).with_name("chess_pieces_classifier.h5")

# Piece classes: 0=empty, 1=white_pawn, 2=white_rook, 3=white_knight, 
#                4=white_bishop, 5=white_queen, 6=white_king,
#                7=black_pawn, 8=black_rook, 9=black_knight,
#                10=black_bishop, 11=black_queen, 12=black_king
PIECE_NAMES = {
    0: "empty",
    1: "white_pawn", 2: "white_rook", 3: "white_knight",
    4: "white_bishop", 5: "white_queen", 6: "white_king",
    7: "black_pawn", 8: "black_rook", 9: "black_knight",
    10: "black_bishop", 11: "black_queen", 12: "black_king",
}


def build_board_classifier(input_shape=(128, 128, 3)) -> models.Model:
    """Build a lightweight CNN for chessboard presence classification."""
    inputs = layers.Input(shape=input_shape)
    x = layers.Conv2D(32, 3, strides=1, padding="same", activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2)(x)

    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2)(x)

    x = layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2)(x)

    x = layers.Conv2D(256, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2)(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = models.Model(inputs, outputs, name="chessboard_detector")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_piece_classifier(input_shape=(64, 64, 3), num_classes=13) -> models.Model:
    """Build a CNN for classifying chess pieces in individual squares."""
    inputs = layers.Input(shape=input_shape)
    
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2)(x)
    
    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2)(x)
    
    x = layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2)(x)
    
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    
    model = models.Model(inputs, outputs, name="piece_classifier")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def preprocess_frame(frame: np.ndarray, size=(128, 128)) -> np.ndarray:
    """Resize and normalize video frame for model prediction."""
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame = cv2.resize(frame, size)
    frame = frame.astype(np.float32) / 255.0
    return frame


def draw_prediction(frame: np.ndarray, score: float, threshold: float = 0.5) -> np.ndarray:
    label = "CHESSBOARD" if score >= threshold else "NO BOARD"
    color = (0, 255, 0) if score >= threshold else (0, 128, 255)
    text = f"{label}: {score:.2f}"
    cv2.putText(
        frame,
        text,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        color,
        2,
        cv2.LINE_AA,
    )
    return frame


def generate_synthetic_board(size=(128, 128)) -> np.ndarray:
    """Create a synthetic chessboard-like image for training."""
    board = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    square_size = size[0] // 8

    for row in range(8):
        for col in range(8):
            is_light = (row + col) % 2 == 0
            shade = 220 if is_light else 50
            cv2.rectangle(
                board,
                (col * square_size, row * square_size),
                ((col + 1) * square_size, (row + 1) * square_size),
                (shade, shade, shade),
                thickness=-1,
            )

    # Add a little blur and noise for realism.
    board = cv2.GaussianBlur(board, (5, 5), 0)
    noise = np.random.normal(0, 10, board.shape).astype(np.uint8)
    board = cv2.add(board, noise)
    return board


def generate_negative_image(size=(128, 128)) -> np.ndarray:
    """Create a non-chessboard image for negative examples."""
    pattern = np.random.randint(0, 256, (*size, 3), dtype=np.uint8)
    if np.random.rand() > 0.5:
        pattern = cv2.GaussianBlur(pattern, (7, 7), 0)
    return pattern


def generate_piece_square(piece_class: int, size=(64, 64)) -> np.ndarray:
    """Generate a synthetic square image with a piece."""
    # Start with board square color
    is_light = np.random.rand() > 0.5
    base_color = 220 if is_light else 50
    square = np.ones((size[1], size[0], 3), dtype=np.uint8) * base_color
    
    if piece_class == 0:  # Empty
        pass
    else:
        # Determine piece color and type
        is_white = piece_class < 7
        piece_type = (piece_class - 1) % 6  # 0=pawn, 1=rook, 2=knight, etc.
        
        # Draw a simple circle or shape representing the piece
        piece_color = (200, 200, 200) if is_white else (50, 50, 50)
        center = (size[0] // 2, size[1] // 2)
        radius = size[0] // 4
        
        cv2.circle(square, center, radius, piece_color, -1)
        
        # Add some details based on piece type
        if piece_type == 4:  # Queen (add a mark on top)
            cv2.circle(square, (center[0], center[1] - radius // 2), 3, piece_color, -1)
    
    # Add noise and blur for realism
    square = cv2.GaussianBlur(square, (3, 3), 0)
    noise = np.random.normal(0, 5, square.shape).astype(np.uint8)
    square = cv2.add(square, noise)
    return square


def create_synthetic_pieces_dataset(num_samples_per_class=200, size=(64, 64)):
    """Generate synthetic dataset for piece classification."""
    images = []
    labels = []
    num_classes = 13
    
    for class_id in range(num_classes):
        for _ in range(num_samples_per_class):
            img = generate_piece_square(class_id, size=size)
            images.append(img)
            labels.append(class_id)
    
    images = np.stack(images).astype(np.float32) / 255.0
    labels = np.array(labels, dtype=np.int32)
    
    # Shuffle
    indices = np.arange(len(images))
    np.random.shuffle(indices)
    
    return images[indices], labels[indices]


def create_synthetic_dataset(num_boards=300, num_negatives=300, size=(128, 128)):
    """Build a small synthetic dataset for initial training."""
    images = []
    labels = []

    for _ in range(num_boards):
        images.append(generate_synthetic_board(size=size))
        labels.append(1)

    for _ in range(num_negatives):
        images.append(generate_negative_image(size=size))
        labels.append(0)

    images = np.stack(images).astype(np.float32) / 255.0
    labels = np.array(labels, dtype=np.float32)
    indices = np.arange(len(images))
    np.random.shuffle(indices)
    return images[indices], labels[indices]


def detect_board_region(frame: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """
    Detect chessboard region and return it with coordinates.
    Returns: (board_image, (x1, y1, x2, y2))
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Edge detection
    edges = cv2.Canny(gray, 50, 150)
    
    # Find contours
    contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    
    # Find largest rectangle (assuming it's the board)
    largest_area = 0
    board_region = None
    
    for contour in contours:
        area = cv2.contourArea(contour)
        if area > largest_area:
            largest_area = area
            x, y, w, h = cv2.boundingRect(contour)
            if w > 50 and h > 50:  # Minimum size
                board_region = (x, y, x + w, y + h)
                largest_area = area
    
    if board_region is None:
        # Fallback: use center region
        h, w = frame.shape[:2]
        board_region = (w // 4, h // 4, 3 * w // 4, 3 * h // 4)
    
    x1, y1, x2, y2 = board_region
    board_image = frame[y1:y2, x1:x2]
    
    return board_image, board_region


def extract_squares_from_board(board_image: np.ndarray) -> List[np.ndarray]:
    """
    Divide chessboard into 8x8 squares and return them.
    Returns list of 64 square images.
    """
    height, width = board_image.shape[:2]
    square_height = height // 8
    square_width = width // 8
    
    squares = []
    for row in range(8):
        for col in range(8):
            y1 = row * square_height
            y2 = (row + 1) * square_height
            x1 = col * square_width
            x2 = (col + 1) * square_width
            
            square = board_image[y1:y2, x1:x2]
            square = cv2.resize(square, (64, 64))
            squares.append(square)
    
    return squares


def classify_board(frame: np.ndarray, board_model: models.Model, pieces_model: models.Model, threshold: float = 0.5) -> dict:
    """
    Detect board and classify all pieces.
    Returns dict with board location and piece classification for each square.
    """
    # First check if there's a board
    input_frame = preprocess_frame(frame, size=(128, 128))
    board_confidence = float(board_model.predict(np.expand_dims(input_frame, axis=0), verbose=0)[0, 0])
    
    result = {
        "board_detected": board_confidence >= threshold,
        "confidence": board_confidence,
        "board_region": None,
        "pieces": None,
    }
    
    if not result["board_detected"]:
        return result
    
    # Detect board region and extract squares
    try:
        board_image, board_region = detect_board_region(frame)
        result["board_region"] = board_region
        
        squares = extract_squares_from_board(board_image)
        
        # Classify each square
        squares_array = np.array(squares, dtype=np.float32) / 255.0
        predictions = pieces_model.predict(squares_array, verbose=0)
        piece_classes = np.argmax(predictions, axis=1)
        piece_confidences = np.max(predictions, axis=1)
        
        pieces_board = piece_classes.reshape(8, 8)
        confidences_board = piece_confidences.reshape(8, 8)
        
        result["pieces"] = pieces_board
        result["confidences"] = confidences_board
        
    except Exception as e:
        print(f"Ошибка при обнаружении доски: {e}")
    
    return result


def train_detector(board_model_path: Path, pieces_model_path: Path, epochs: int = 30, batch_size: int = 32):
    """Train both board detector and piece classifier models."""
    
    # Train board detector
    print("=" * 60)
    print("Обучение детектора доски...")
    print("=" * 60)
    x_train, y_train = create_synthetic_dataset(num_boards=400, num_negatives=400)
    x_val, y_val = create_synthetic_dataset(num_boards=100, num_negatives=100)

    board_model = build_board_classifier()
    print(board_model.summary())

    board_model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        verbose=2,
    )

    board_model.save(board_model_path)
    print(f"✓ Модель доски сохранена в {board_model_path}\n")
    
    # Train piece classifier
    print("=" * 60)
    print("Обучение классификатора фигурок...")
    print("=" * 60)
    x_pieces_train, y_pieces_train = create_synthetic_pieces_dataset(num_samples_per_class=150)
    x_pieces_val, y_pieces_val = create_synthetic_pieces_dataset(num_samples_per_class=50)
    
    pieces_model = build_piece_classifier()
    print(pieces_model.summary())
    
    pieces_model.fit(
        x_pieces_train,
        y_pieces_train,
        validation_data=(x_pieces_val, y_pieces_val),
        epochs=epochs,
        batch_size=batch_size,
        verbose=2,
    )
    
    pieces_model.save(pieces_model_path)
    print(f"✓ Модель фигурок сохранена в {pieces_model_path}\n")
    
    return board_model, pieces_model


def load_model(model_path: Path):
    if model_path.exists():
        return tf.keras.models.load_model(model_path)
    return None


def draw_pieces_on_board(frame: np.ndarray, result: dict) -> np.ndarray:
    """Draw detected pieces on the frame."""
    if not result["board_detected"] or result["pieces"] is None:
        return frame
    
    x1, y1, x2, y2 = result["board_region"]
    board_width = x2 - x1
    board_height = y2 - y1
    square_width = board_width // 8
    square_height = board_height // 8
    
    pieces = result["pieces"]
    confidences = result.get("confidences", None)
    
    for row in range(8):
        for col in range(8):
            piece_class = pieces[row, col]
            
            if piece_class == 0:  # Empty square
                continue
            
            # Calculate square position
            sx1 = x1 + col * square_width
            sy1 = y1 + row * square_height
            sx2 = sx1 + square_width
            sy2 = sy1 + square_height
            
            # Determine color and label
            piece_name = PIECE_NAMES.get(piece_class, "unknown")
            is_white = piece_class < 7
            color = (200, 200, 0) if is_white else (0, 128, 255)  # Cyan/Yellow
            
            # Draw rectangle around piece
            cv2.rectangle(frame, (sx1, sy1), (sx2, sy2), color, 2)
            
            # Draw label
            confidence = confidences[row, col] if confidences is not None else 0.0
            text = f"{piece_name[:3]} {confidence:.2f}"
            cv2.putText(
                frame,
                text,
                (sx1 + 5, sy1 + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                color,
                1,
                cv2.LINE_AA,
            )
    
    # Draw board boundary
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
    
    return frame


def run_video_detection(
    source: str | int,
    board_model: models.Model,
    pieces_model: models.Model,
    frame_size=(128, 128),
    threshold: float = 0.5,
):
    """Run chessboard and pieces detection on video source."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Невозможно открыть источник видео: {source}")

    print("Нажмите 'q' для выхода...")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Resize for better performance
        display_frame = frame.copy()
        
        # Classify board and pieces
        result = classify_board(frame, board_model, pieces_model, threshold=threshold)
        
        # Draw results
        if result["board_detected"]:
            display_frame = draw_pieces_on_board(display_frame, result)
            status = f"ДОСКА НАЙДЕНА ({result['confidence']:.2f})"
            cv2.putText(
                display_frame,
                status,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
        else:
            status = f"НЕТ ДОСКИ ({result['confidence']:.2f})"
            cv2.putText(
                display_frame,
                status,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

        cv2.imshow("Chessboard & Pieces Detection", display_frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def parse_args():
    parser = argparse.ArgumentParser(description="Chessboard and pieces detector using CNN")
    parser.add_argument("--video", type=str, required=True, help="Путь к видеофайлу (обязательный).")
    parser.add_argument("--train", action="store_true", help="Обучить модели на синтетических данных.")
    parser.add_argument("--board-model", type=str, default=str(MODEL_PATH), help="Путь для сохранения/загрузки модели доски.")
    parser.add_argument("--pieces-model", type=str, default=str(PIECES_MODEL_PATH), help="Путь для сохранения/загрузки модели фигурок.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Порог для обнаружения доски.")
    parser.add_argument("--epochs", type=int, default=25, help="Число эпох при обучении.")
    return parser.parse_args()


def main():
    args = parse_args()
    board_model_path = Path(args.board_model)
    pieces_model_path = Path(args.pieces_model)
    video_path = Path(args.video)
    
    # Проверка видеофайла
    if not video_path.exists():
        print(f"❌ Ошибка: видеофайл '{args.video}' не найден!")
        exit(1)

    # Load or train models
    if args.train or not (board_model_path.exists() and pieces_model_path.exists()):
        board_model, pieces_model = train_detector(board_model_path, pieces_model_path, epochs=args.epochs)
    else:
        print("Загружаем предварительно обученные модели...")
        board_model = load_model(board_model_path)
        pieces_model = load_model(pieces_model_path)
        
        if board_model is None or pieces_model is None:
            print("Ошибка: не удалось загрузить модели. Обучаю заново...")
            board_model, pieces_model = train_detector(board_model_path, pieces_model_path, epochs=args.epochs)

    # Run inference
    print(f"\n Обработка видео: {args.video}")
    run_video_detection(args.video, board_model, pieces_model, threshold=args.threshold)


if __name__ == "__main__":
    main()
