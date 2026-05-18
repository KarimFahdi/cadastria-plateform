from dataclasses import dataclass
import cv2
import numpy as np


@dataclass
class FrameDetectionResult:
    found: bool
    points: list | None
    bounding_box: tuple | None
    confidence: float
    method: str


def order_points(points: np.ndarray) -> np.ndarray:
    """
    Order 4 points as:
    top-left, top-right, bottom-right, bottom-left
    """
    points = np.array(points, dtype=np.float32)

    s = points.sum(axis=1)
    diff = np.diff(points, axis=1).reshape(-1)

    top_left = points[np.argmin(s)]
    bottom_right = points[np.argmax(s)]
    top_right = points[np.argmin(diff)]
    bottom_left = points[np.argmax(diff)]

    return np.array(
        [top_left, top_right, bottom_right, bottom_left],
        dtype=np.float32
    )


def detect_frame_by_contours(binary: np.ndarray) -> FrameDetectionResult:
    """
    Detect the main rectangular frame using contour detection.

    Expected input:
    - binary image
    - black lines/text = 0
    - white background = 255
    """
    h, w = binary.shape[:2]

    # Invert: cadastral lines become white, background becomes black
    inverted = cv2.bitwise_not(binary)

    # Connect broken line segments
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    connected = cv2.morphologyEx(inverted, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(
        connected,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    candidates = []

    image_area = h * w

    for contour in contours:
        area = cv2.contourArea(contour)

        if area < 0.05 * image_area:
            continue

        x, y, bw, bh = cv2.boundingRect(contour)

        if bw < 0.4 * w or bh < 0.4 * h:
            continue

        rect_area = bw * bh
        fill_ratio = area / rect_area if rect_area > 0 else 0

        # Cadastral frame should occupy a large part of the page
        score = (rect_area / image_area) * (1 - min(fill_ratio, 1))

        epsilon = 0.02 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)

        candidates.append({
            "contour": contour,
            "approx": approx,
            "bbox": (x, y, bw, bh),
            "area": area,
            "rect_area": rect_area,
            "score": score
        })

    if not candidates:
        return FrameDetectionResult(
            found=False,
            points=None,
            bounding_box=None,
            confidence=0.0,
            method="contours"
        )

    best = max(candidates, key=lambda c: c["rect_area"])
    x, y, bw, bh = best["bbox"]

    points = np.array([
        [x, y],
        [x + bw, y],
        [x + bw, y + bh],
        [x, y + bh]
    ], dtype=np.float32)

    points = order_points(points)

    confidence = min(1.0, best["rect_area"] / image_area)

    return FrameDetectionResult(
        found=True,
        points=points.tolist(),
        bounding_box=(x, y, bw, bh),
        confidence=float(confidence),
        method="contours"
    )


def detect_frame_by_hough(binary: np.ndarray) -> FrameDetectionResult:
    """
    Fallback method using Hough lines.
    Useful when contour detection fails.
    """
    h, w = binary.shape[:2]

    inverted = cv2.bitwise_not(binary)

    edges = cv2.Canny(inverted, 50, 150, apertureSize=3)

    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=120,
        minLineLength=int(min(w, h) * 0.25),
        maxLineGap=20
    )

    if lines is None:
        return FrameDetectionResult(
            found=False,
            points=None,
            bounding_box=None,
            confidence=0.0,
            method="hough"
        )

    horizontal = []
    vertical = []

    for line in lines:
        x1, y1, x2, y2 = line[0]

        dx = x2 - x1
        dy = y2 - y1

        angle = abs(np.degrees(np.arctan2(dy, dx)))

        length = np.sqrt(dx ** 2 + dy ** 2)

        if length < min(w, h) * 0.2:
            continue

        if angle < 10 or angle > 170:
            horizontal.append((x1, y1, x2, y2))

        elif 80 < angle < 100:
            vertical.append((x1, y1, x2, y2))

    if len(horizontal) < 2 or len(vertical) < 2:
        return FrameDetectionResult(
            found=False,
            points=None,
            bounding_box=None,
            confidence=0.0,
            method="hough"
        )

    horizontal_y = []
    for x1, y1, x2, y2 in horizontal:
        horizontal_y.append((y1 + y2) / 2)

    vertical_x = []
    for x1, y1, x2, y2 in vertical:
        vertical_x.append((x1 + x2) / 2)

    top = int(min(horizontal_y))
    bottom = int(max(horizontal_y))
    left = int(min(vertical_x))
    right = int(max(vertical_x))

    if right - left < 0.4 * w or bottom - top < 0.4 * h:
        return FrameDetectionResult(
            found=False,
            points=None,
            bounding_box=None,
            confidence=0.0,
            method="hough"
        )

    points = np.array([
        [left, top],
        [right, top],
        [right, bottom],
        [left, bottom]
    ], dtype=np.float32)

    points = order_points(points)

    bbox = (left, top, right - left, bottom - top)

    confidence = min(1.0, ((right - left) * (bottom - top)) / (w * h))

    return FrameDetectionResult(
        found=True,
        points=points.tolist(),
        bounding_box=bbox,
        confidence=float(confidence),
        method="hough"
    )


def detect_frame(binary: np.ndarray) -> FrameDetectionResult:
    """
    Main frame detection function.

    First tries contour detection.
    If it fails, tries Hough line detection.
    """
    result = detect_frame_by_contours(binary)

    if result.found:
        return result

    return detect_frame_by_hough(binary)