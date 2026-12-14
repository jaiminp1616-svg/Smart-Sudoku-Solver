import os
import cv2
import numpy as np
import tensorflow as tf

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
KERAS_MODEL_PATH = os.path.join(MODELS_DIR, "digit_cnn.keras")
H5_MODEL_PATH = os.path.join(MODELS_DIR, "digit_cnn.h5")


def _load_digit_model():
    if os.path.exists(KERAS_MODEL_PATH):
        return tf.keras.models.load_model(KERAS_MODEL_PATH)
    if os.path.exists(H5_MODEL_PATH):
        return tf.keras.models.load_model(H5_MODEL_PATH)
    raise FileNotFoundError(
        f"No trained CNN model found at '{KERAS_MODEL_PATH}' or '{H5_MODEL_PATH}'. "
        "Place your trained model file inside backend/models/ first."
    )


model = _load_digit_model()


def order_points(pts: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]      # Top-left
    rect[2] = pts[np.argmax(s)]      # Bottom-right
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]     # Top-right
    rect[3] = pts[np.argmax(diff)]     # Bottom-left
    return rect


def preprocess_cell_for_cnn(cell_gray: np.ndarray):
    """
    Takes a single grayscale Sudoku cell image, removes border noise,
    centers the largest digit contour on a square canvas, and returns
    a (28, 28, 1) float32 tensor normalized to [0, 1], or None if empty.
    """
    h_cell, w_cell = cell_gray.shape[:2]
    cell_thresh = cv2.adaptiveThreshold(
        cell_gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        11,
        2,
    )

    margin_y = max(1, int(h_cell * 0.14))
    margin_x = max(1, int(w_cell * 0.14))
    cleaned = cell_thresh[margin_y : h_cell - margin_y, margin_x : w_cell - margin_x]

    if cleaned.size == 0:
        return None

    contours_cell, _ = cv2.findContours(
        cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours_cell:
        return None

    largest_digit = max(contours_cell, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest_digit)
    area = cv2.contourArea(largest_digit)

    # Filter out small noise specks
    if area < 35 or h < 10:
        return None

    digit_roi = cleaned[y : y + h, x : x + w]
    max_dim = max(w, h)
    padded = np.zeros((max_dim + 10, max_dim + 10), dtype=np.uint8)
    start_x = (padded.shape[1] - w) // 2
    start_y = (padded.shape[0] - h) // 2
    padded[start_y : start_y + h, start_x : start_x + w] = digit_roi

    resized = cv2.resize(padded, (28, 28), interpolation=cv2.INTER_AREA)
    normalized = resized.astype("float32") / 255.0
    return normalized.reshape(28, 28, 1)


def predict_single_cell(cell_gray: np.ndarray, min_confidence: float = 0.55):
    """Predicts (digit, confidence) for one grayscale cell; returns (0, 0.0) if empty."""
    tensor = preprocess_cell_for_cnn(cell_gray)
    if tensor is None:
        return 0, 0.0

    probs = model.predict(np.expand_dims(tensor, axis=0), verbose=0)[0]
    pred_digit = int(np.argmax(probs))
    confidence = float(np.max(probs))

    if pred_digit == 0 or confidence < min_confidence:
        return 0, confidence
    return pred_digit, confidence


def extract_and_predict_grid(image_bytes: bytes):
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Invalid image file.")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2
    )

    contours, _ = cv2.findContours(
        thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    grid_contour = None
    for c in contours:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4 and cv2.contourArea(c) > 10000:
            grid_contour = approx
            break

    if grid_contour is None:
        raise ValueError(
            "Could not detect a clear 9x9 Sudoku grid. Ensure good lighting and full grid visibility."
        )

    pts = order_points(grid_contour.reshape(4, 2))
    side = 450
    dst = np.array(
        [[0, 0], [side - 1, 0], [side - 1, side - 1], [0, side - 1]],
        dtype="float32",
    )
    matrix = cv2.getPerspectiveTransform(pts, dst)
    warped = cv2.warpPerspective(gray, matrix, (side, side))

    board = [[0 for _ in range(9)] for _ in range(9)]
    cell_size = side // 9
    cell_batch = []
    cell_coords = []

    for r in range(9):
        for c in range(9):
            x1, y1 = c * cell_size, r * cell_size
            cell = warped[y1 : y1 + cell_size, x1 : x1 + cell_size]
            tensor = preprocess_cell_for_cnn(cell)
            if tensor is not None:
                cell_batch.append(tensor)
                cell_coords.append((r, c))

    if cell_batch:
        predictions = model.predict(np.array(cell_batch), verbose=0)
        for idx, (r, c) in enumerate(cell_coords):
            pred_digit = int(np.argmax(predictions[idx]))
            confidence = float(np.max(predictions[idx]))
            if pred_digit != 0 and confidence > 0.55:
                board[r][c] = pred_digit

    return board


def _make_sample_cell(digit: int | None, size: int = 60) -> np.ndarray:
    """Creates a synthetic light-background cell image (with optional digit or empty)."""
    cell = np.full((size, size), 245, dtype=np.uint8)
    if digit is not None:
        cv2.putText(
            cell,
            str(digit),
            (int(size * 0.28), int(size * 0.75)),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.4,
            20,
            3,
            cv2.LINE_AA,
        )
    return cell


def run_local_cell_tests():
    """Quick local test on sample cell images (empty + digits 1-9)."""
    print(f"Loaded model from: {KERAS_MODEL_PATH if os.path.exists(KERAS_MODEL_PATH) else H5_MODEL_PATH}")

    samples = [(None, 0)] + [(d, d) for d in range(1, 10)]
    for digit, expected in samples:
        sample_cell = _make_sample_cell(digit)
        pred, conf = predict_single_cell(sample_cell)
        status = "PASS" if pred == expected else "CHECK"
        print(f"[{status}] Expected={expected} | Predicted={pred} | Confidence={conf:.3f}")


if __name__ == "__main__":
    run_local_cell_tests()