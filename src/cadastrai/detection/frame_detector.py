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

def _fit_line_cv(points: np.ndarray):
    """
    Fit a robust 2D line using OpenCV.
    Returns (vx, vy, x0, y0), where (vx, vy) is the direction.
    """
    if points is None or len(points) < 30:
        return None

    points = points.astype(np.float32).reshape(-1, 1, 2)

    vx, vy, x0, y0 = cv2.fitLine(
        points,
        cv2.DIST_HUBER,
        0,
        0.01,
        0.01
    ).flatten()

    norm = float(np.sqrt(vx * vx + vy * vy))
    if norm == 0:
        return None

    return (
        float(vx / norm),
        float(vy / norm),
        float(x0),
        float(y0),
    )


def _line_distance(points: np.ndarray, line) -> np.ndarray:
    """
    Perpendicular distance from points to a fitted line.
    """
    vx, vy, x0, y0 = line

    x = points[:, 0]
    y = points[:, 1]

    return np.abs((x - x0) * vy - (y - y0) * vx)


def _points_from_mask(mask: np.ndarray) -> np.ndarray:
    """
    Convert a binary mask into point coordinates.
    Only white pixels are used.
    """
    ys, xs = np.where(mask > 127)

    if len(xs) == 0:
        return np.empty((0, 2), dtype=np.float32)

    return np.column_stack([xs, ys]).astype(np.float32)


def _fit_edge_line_from_band(
    line_points: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    search_width: int = 18,
    extend: int = 30,
    inlier_width: int = 3,
):
    """
    Fit one real frame border near an approximate border.

    Important:
    line_points must come from horizontal_lines for top/bottom
    and from vertical_lines for left/right.
    """
    if line_points is None or len(line_points) < 50:
        return None

    p1 = np.array(p1, dtype=np.float32)
    p2 = np.array(p2, dtype=np.float32)

    direction = p2 - p1
    length = float(np.linalg.norm(direction))

    if length < 50:
        return None

    direction = direction / length
    normal = np.array([-direction[1], direction[0]], dtype=np.float32)

    rel = line_points - p1

    along = rel @ direction
    dist = np.abs(rel @ normal)

    mask = (
        (along >= -extend)
        & (along <= length + extend)
        & (dist <= search_width)
    )

    band_points = line_points[mask]

    if len(band_points) < 50:
        return None

    line = _fit_line_cv(band_points)

    if line is None:
        return None

    fitted_direction = np.array([line[0], line[1]], dtype=np.float32)
    orientation_score = abs(float(fitted_direction @ direction))

    if orientation_score < 0.90:
        return None

    distances = _line_distance(band_points, line)
    inliers = band_points[distances <= inlier_width]

    if len(inliers) >= 50:
        line = _fit_line_cv(inliers)

    return line


def _intersect_lines(line_a, line_b):
    """
    Intersect two infinite 2D lines.
    Each line is (vx, vy, x0, y0).
    """
    vx1, vy1, x1, y1 = line_a
    vx2, vy2, x2, y2 = line_b

    A = np.array([
        [vx1, -vx2],
        [vy1, -vy2],
    ], dtype=np.float32)

    b = np.array([
        x2 - x1,
        y2 - y1,
    ], dtype=np.float32)

    det = float(np.linalg.det(A))

    if abs(det) < 1e-6:
        return None

    t, _ = np.linalg.solve(A, b)

    return np.array([
        x1 + t * vx1,
        y1 + t * vy1,
    ], dtype=np.float32)


def _validate_refined_points(
    refined_points: np.ndarray,
    original_points: np.ndarray,
    image_shape,
) -> bool:
    """
    Make sure the refined quadrilateral is plausible.
    If not, we keep the original rectangle.
    """
    h, w = image_shape[:2]

    if refined_points is None or refined_points.shape != (4, 2):
        return False

    if not np.all(np.isfinite(refined_points)):
        return False

    # Allow a small tolerance outside the image
    margin = 0.03 * max(w, h)

    if np.any(refined_points[:, 0] < -margin):
        return False
    if np.any(refined_points[:, 0] > w + margin):
        return False
    if np.any(refined_points[:, 1] < -margin):
        return False
    if np.any(refined_points[:, 1] > h + margin):
        return False

    area = abs(cv2.contourArea(refined_points.astype(np.float32)))
    image_area = h * w
    area_ratio = area / image_area

    if area_ratio < 0.20 or area_ratio > 0.96:
        return False

    # Reject huge jumps from the rough rectangle
    original_points = np.array(original_points, dtype=np.float32)
    shift = np.linalg.norm(refined_points - original_points, axis=1)
    max_allowed_shift = 0.08 * max(w, h)

    if float(np.max(shift)) > max_allowed_shift:
        return False

    return True


def _refine_frame_quadrilateral(
    binary: np.ndarray,
    rough_points: np.ndarray,
    horizontal_lines: np.ndarray,
    vertical_lines: np.ndarray,
) -> np.ndarray | None:
    """
    Refine an axis-aligned rough rectangle into a real quadrilateral.

    Uses:
    - horizontal_lines for top/bottom borders
    - vertical_lines for left/right borders

    This avoids fitting the frame using text, numbers, QR codes, or annotations.
    """
    rough_points = order_points(np.array(rough_points, dtype=np.float32))

    horizontal_points = _points_from_mask(horizontal_lines)
    vertical_points = _points_from_mask(vertical_lines)

    if len(horizontal_points) < 100 or len(vertical_points) < 100:
        return None

    tl, tr, br, bl = rough_points

    top_line = _fit_edge_line_from_band(
        horizontal_points,
        tl,
        tr,
        search_width=18,
        extend=30,
        inlier_width=3,
    )

    bottom_line = _fit_edge_line_from_band(
        horizontal_points,
        bl,
        br,
        search_width=18,
        extend=30,
        inlier_width=3,
    )

    right_line = _fit_edge_line_from_band(
        vertical_points,
        tr,
        br,
        search_width=18,
        extend=30,
        inlier_width=3,
    )

    left_line = _fit_edge_line_from_band(
        vertical_points,
        tl,
        bl,
        search_width=18,
        extend=30,
        inlier_width=3,
    )

    if any(line is None for line in [top_line, right_line, bottom_line, left_line]):
        return None

    refined_tl = _intersect_lines(top_line, left_line)
    refined_tr = _intersect_lines(top_line, right_line)
    refined_br = _intersect_lines(bottom_line, right_line)
    refined_bl = _intersect_lines(bottom_line, left_line)

    if any(p is None for p in [refined_tl, refined_tr, refined_br, refined_bl]):
        return None

    refined = np.array([
        refined_tl,
        refined_tr,
        refined_br,
        refined_bl,
    ], dtype=np.float32)

    refined = order_points(refined)

    if not _validate_refined_points(refined, rough_points, binary.shape):
        return None

    return refined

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

        if area < 0.02 * image_area:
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

def _vertical_support(mask: np.ndarray, x: int, y1: int, y2: int, tol: int = 6) -> float:
    """
    Measure how continuous a vertical line is between y1 and y2.
    Returns a value between 0 and 1.
    """
    h, w = mask.shape[:2]

    y1, y2 = sorted((int(y1), int(y2)))
    y1 = max(0, min(h - 1, y1))
    y2 = max(0, min(h, y2))

    x1 = max(0, int(x) - tol)
    x2 = min(w, int(x) + tol + 1)

    crop = mask[y1:y2, x1:x2]

    if crop.size == 0:
        return 0.0

    rows_with_line = np.any(crop > 127, axis=1)
    return float(np.mean(rows_with_line))


def _horizontal_support(mask: np.ndarray, y: int, x1: int, x2: int, tol: int = 6) -> float:
    """
    Measure how continuous a horizontal line is between x1 and x2.
    Returns a value between 0 and 1.
    """
    h, w = mask.shape[:2]

    x1, x2 = sorted((int(x1), int(x2)))
    x1 = max(0, min(w - 1, x1))
    x2 = max(0, min(w, x2))

    y1 = max(0, int(y) - tol)
    y2 = min(h, int(y) + tol + 1)

    crop = mask[y1:y2, x1:x2]

    if crop.size == 0:
        return 0.0

    cols_with_line = np.any(crop > 127, axis=0)
    return float(np.mean(cols_with_line))


def _interval_overlap_ratio(a1: float, a2: float, b1: float, b2: float) -> float:
    """
    How much interval [a1, a2] covers interval [b1, b2].
    """
    a1, a2 = sorted((float(a1), float(a2)))
    b1, b2 = sorted((float(b1), float(b2)))

    overlap = max(0.0, min(a2, b2) - max(a1, b1))
    target = max(1.0, b2 - b1)

    return float(overlap / target)


def detect_frame_by_morphological_lines(binary: np.ndarray) -> FrameDetectionResult:
    """
    Detect cadastral frame using long horizontal and vertical lines.

    Improved version:
    - keeps the current morphological-line approach
    - does NOT blindly choose the leftmost/rightmost vertical line
    - tests several rectangle candidates
    - scores them based on real border support and line continuity
    """
    h, w = binary.shape[:2]
    image_area = h * w

    inverted = cv2.bitwise_not(binary)

    horizontal_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (max(40, w // 8), 1)
    )

    vertical_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (1, max(40, h // 8))
    )

    horizontal_lines = cv2.morphologyEx(
        inverted,
        cv2.MORPH_OPEN,
        horizontal_kernel,
        iterations=1
    )

    vertical_lines = cv2.morphologyEx(
        inverted,
        cv2.MORPH_OPEN,
        vertical_kernel,
        iterations=1
    )

    # =========================
    # 1. Vertical candidates
    # =========================

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        vertical_lines,
        connectivity=8
    )

    vertical_candidates = []

    for i in range(1, num_labels):
        x, y, bw, bh, area = stats[i]

        if bh > 0.35 * h and bw < 0.06 * w:
            vertical_candidates.append({
                "x": x + bw / 2,
                "y1": y,
                "y2": y + bh,
                "bbox": (x, y, bw, bh),
                "height": bh,
                "area": area,
            })

    if len(vertical_candidates) < 2:
        return FrameDetectionResult(
            found=False,
            points=None,
            bounding_box=None,
            confidence=0.0,
            method="morphological_lines"
        )

    # Keep strongest candidates only, to avoid slow combinations
    vertical_candidates = sorted(
        vertical_candidates,
        key=lambda v: v["height"],
        reverse=True
    )[:20]

    # =========================
    # 2. Horizontal candidates
    # =========================

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        horizontal_lines,
        connectivity=8
    )

    horizontal_candidates = []

    for i in range(1, num_labels):
        x, y, bw, bh, area = stats[i]

        if bw > 0.35 * w and bh < 0.06 * h:
            horizontal_candidates.append({
                "y": y + bh / 2,
                "x1": x,
                "x2": x + bw,
                "bbox": (x, y, bw, bh),
                "width": bw,
                "area": area,
            })

    if len(horizontal_candidates) < 2:
        return FrameDetectionResult(
            found=False,
            points=None,
            bounding_box=None,
            confidence=0.0,
            method="morphological_lines"
        )

    horizontal_candidates = sorted(
        horizontal_candidates,
        key=lambda line: line["width"],
        reverse=True
    )[:20]

    # =========================
    # 3. Test rectangle candidates
    # =========================

    best_candidate = None
    best_score = -1.0

    for i in range(len(vertical_candidates)):
        for j in range(i + 1, len(vertical_candidates)):
            v1 = vertical_candidates[i]
            v2 = vertical_candidates[j]

            left = int(min(v1["x"], v2["x"]))
            right = int(max(v1["x"], v2["x"]))
            frame_width = right - left

            if frame_width < 0.35 * w:
                continue

            if frame_width > 0.98 * w:
                continue

            for a in range(len(horizontal_candidates)):
                for b in range(a + 1, len(horizontal_candidates)):
                    h1 = horizontal_candidates[a]
                    h2 = horizontal_candidates[b]

                    top = int(min(h1["y"], h2["y"]))
                    bottom = int(max(h1["y"], h2["y"]))
                    frame_height = bottom - top

                    if frame_height < 0.35 * h:
                        continue

                    if frame_height > 0.98 * h:
                        continue

                    frame_area = frame_width * frame_height
                    area_ratio = frame_area / image_area

                    if area_ratio < 0.20 or area_ratio > 0.95:
                        continue

                    # Check if horizontal lines span the vertical borders
                    h_top_span = _interval_overlap_ratio(h1["x1"], h1["x2"], left, right)
                    h_bottom_span = _interval_overlap_ratio(h2["x1"], h2["x2"], left, right)

                    # Check if vertical lines span the horizontal borders
                    v_left_span = _interval_overlap_ratio(v1["y1"], v1["y2"], top, bottom)
                    v_right_span = _interval_overlap_ratio(v2["y1"], v2["y2"], top, bottom)

                    span_score = np.mean([
                        h_top_span,
                        h_bottom_span,
                        v_left_span,
                        v_right_span,
                    ])

                    if span_score < 0.65:
                        continue

                    # Measure actual edge support in the morphological masks
                    left_support = _vertical_support(vertical_lines, left, top, bottom)
                    right_support = _vertical_support(vertical_lines, right, top, bottom)
                    top_support = _horizontal_support(horizontal_lines, top, left, right)
                    bottom_support = _horizontal_support(horizontal_lines, bottom, left, right)

                    support_score = np.mean([
                        left_support,
                        right_support,
                        top_support,
                        bottom_support,
                    ])

                    if support_score < 0.45:
                        continue

                    # Broad preference for large cadastral frames,
                    # but not blindly the largest possible rectangle.
                    area_score = min(1.0, area_ratio / 0.65)

                    # Light penalty for rectangles touching page edges.
                    margin_penalty = 0.0

                    if left < 0.005 * w:
                        margin_penalty += 0.05
                    if right > 0.995 * w:
                        margin_penalty += 0.05
                    if top < 0.005 * h:
                        margin_penalty += 0.05
                    if bottom > 0.995 * h:
                        margin_penalty += 0.05

                    score = (
                        0.55 * support_score
                        + 0.30 * span_score
                        + 0.15 * area_score
                        - margin_penalty
                    )

                    if score > best_score:
                        best_score = score
                        best_candidate = {
                            "left": left,
                            "right": right,
                            "top": top,
                            "bottom": bottom,
                            "score": score,
                            "support_score": support_score,
                            "span_score": span_score,
                            "area_ratio": area_ratio,
                        }

    if best_candidate is None:
        return FrameDetectionResult(
            found=False,
            points=None,
            bounding_box=None,
            confidence=0.0,
            method="morphological_lines"
        )

    left = best_candidate["left"]
    right = best_candidate["right"]
    top = best_candidate["top"]
    bottom = best_candidate["bottom"]

    rough_points = np.array([
        [left, top],
        [right, top],
        [right, bottom],
        [left, bottom]
    ], dtype=np.float32)

    rough_points = order_points(rough_points)

    refined_points = _refine_frame_quadrilateral(
        binary=binary,
        rough_points=rough_points,
        horizontal_lines=horizontal_lines,
        vertical_lines=vertical_lines,
    )

    if refined_points is not None:
        points = refined_points
        method = "morphological_lines_refined"
    else:
        points = rough_points
        method = "morphological_lines"

    points = order_points(points)

    x_min = int(np.floor(np.min(points[:, 0])))
    y_min = int(np.floor(np.min(points[:, 1])))
    x_max = int(np.ceil(np.max(points[:, 0])))
    y_max = int(np.ceil(np.max(points[:, 1])))

    bbox = (
        x_min,
        y_min,
        x_max - x_min,
        y_max - y_min,
    )

    confidence = float(max(0.0, min(1.0, best_candidate["score"])))

    return FrameDetectionResult(
        found=True,
        points=points.tolist(),
        bounding_box=bbox,
        confidence=confidence,
        method=method
    )

def detect_frame(binary: np.ndarray) -> FrameDetectionResult:
    """
    Main frame detection function.

    Priority:
    1. Morphological long-line detection
    2. Contour detection
    3. Hough detection
    """
    result = detect_frame_by_morphological_lines(binary)

    if result.found:
        return result

    result = detect_frame_by_contours(binary)

    if result.found:
        return result

    return detect_frame_by_hough(binary)
