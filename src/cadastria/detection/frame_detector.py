from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class FrameDetectionResult:
    found: bool
    points: list | None
    bounding_box: tuple | None
    confidence: float
    method: str


# =============================================================================
# Basic geometry
# =============================================================================

def order_points(points: np.ndarray) -> np.ndarray:
    """Return 4 points ordered as TL, TR, BR, BL."""
    pts = np.asarray(points, dtype=np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).reshape(-1)

    return np.array(
        [
            pts[np.argmin(s)],   # top-left
            pts[np.argmin(d)],   # top-right
            pts[np.argmax(s)],   # bottom-right
            pts[np.argmax(d)],   # bottom-left
        ],
        dtype=np.float32,
    )


def _fit_line(points: np.ndarray):
    """Fit a robust OpenCV line: returns (vx, vy, x0, y0), or None."""
    if points is None or len(points) < 30:
        return None

    pts = points.astype(np.float32).reshape(-1, 1, 2)
    vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).flatten()

    norm = float(np.hypot(vx, vy))
    if norm == 0:
        return None

    return float(vx / norm), float(vy / norm), float(x0), float(y0)


def _line_from_segment(a, b):
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    direction = b - a
    norm = float(np.linalg.norm(direction))

    if norm < 1e-3:
        return None

    direction /= norm
    return float(direction[0]), float(direction[1]), float(a[0]), float(a[1])


def _line_distance(points: np.ndarray, line) -> np.ndarray:
    vx, vy, x0, y0 = line
    x = points[:, 0]
    y = points[:, 1]
    return np.abs((x - x0) * vy - (y - y0) * vx)


def _intersect_lines(line_a, line_b):
    vx1, vy1, x1, y1 = line_a
    vx2, vy2, x2, y2 = line_b

    A = np.array([[vx1, -vx2], [vy1, -vy2]], dtype=np.float32)
    b = np.array([x2 - x1, y2 - y1], dtype=np.float32)

    if abs(float(np.linalg.det(A))) < 1e-6:
        return None

    t, _ = np.linalg.solve(A, b)
    return np.array([x1 + t * vx1, y1 + t * vy1], dtype=np.float32)


def _mask_points(mask: np.ndarray) -> np.ndarray:
    ys, xs = np.where(mask > 127)
    if len(xs) == 0:
        return np.empty((0, 2), dtype=np.float32)

    return np.column_stack([xs, ys]).astype(np.float32)


def _apply_affine(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.transform(pts, matrix).reshape(-1, 2)


def _bbox_from_points(points: np.ndarray) -> tuple[int, int, int, int]:
    pts = np.asarray(points, dtype=np.float32)
    x_min = int(np.floor(pts[:, 0].min()))
    y_min = int(np.floor(pts[:, 1].min()))
    x_max = int(np.ceil(pts[:, 0].max()))
    y_max = int(np.ceil(pts[:, 1].max()))
    return x_min, y_min, x_max - x_min, y_max - y_min


def _validate_quad(points: np.ndarray, image_shape) -> bool:
    """Plausibility check for a frame-like quadrilateral."""
    h, w = image_shape[:2]
    pts = np.asarray(points, dtype=np.float32)

    if pts.shape != (4, 2) or not np.all(np.isfinite(pts)):
        return False

    margin = 0.04 * max(w, h)
    if np.any(pts[:, 0] < -margin) or np.any(pts[:, 0] > w + margin):
        return False
    if np.any(pts[:, 1] < -margin) or np.any(pts[:, 1] > h + margin):
        return False

    area_ratio = abs(cv2.contourArea(pts)) / float(h * w)
    if not (0.20 <= area_ratio <= 0.99):
        return False

    tl, tr, br, bl = pts
    top = np.linalg.norm(tr - tl)
    bottom = np.linalg.norm(br - bl)
    left = np.linalg.norm(bl - tl)
    right = np.linalg.norm(br - tr)

    if top < 1 or left < 1:
        return False
    if abs(top - bottom) / max(top, bottom) > 0.15:
        return False
    if abs(left - right) / max(left, right) > 0.15:
        return False

    return True


# =============================================================================
# Binary line masks
# =============================================================================

def _build_line_masks(binary: np.ndarray):
    """
    Build two masks:
    - horizontal_lines: long horizontal ink
    - vertical_lines: long vertical ink
    """
    h, w = binary.shape[:2]
    inverted = cv2.bitwise_not(binary)

    close_h = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
    close_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))
    open_h = cv2.getStructuringElement(cv2.MORPH_RECT, (max(80, w // 40), 1))
    open_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(80, h // 40)))

    h_src = cv2.morphologyEx(inverted, cv2.MORPH_CLOSE, close_h, iterations=1)
    v_src = cv2.morphologyEx(inverted, cv2.MORPH_CLOSE, close_v, iterations=1)

    horizontal_lines = cv2.morphologyEx(h_src, cv2.MORPH_OPEN, open_h, iterations=1)
    vertical_lines = cv2.morphologyEx(v_src, cv2.MORPH_OPEN, open_v, iterations=1)

    return horizontal_lines, vertical_lines


# =============================================================================
# Rough frame detectors
# =============================================================================

def _component_line_candidates(mask: np.ndarray, axis: str, limit: int = 20):
    """Extract long connected components from a horizontal or vertical line mask."""
    h, w = mask.shape[:2]
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

    candidates = []
    for i in range(1, num_labels):
        x, y, bw, bh, _area = stats[i]

        if axis == "v":
            if bh <= 0.35 * h or bw >= 0.06 * w:
                continue
            candidates.append({"pos": x + bw / 2, "lo": y, "hi": y + bh, "length": bh})
        else:
            if bw <= 0.35 * w or bh >= 0.06 * h:
                continue
            candidates.append({"pos": y + bh / 2, "lo": x, "hi": x + bw, "length": bw})

    return sorted(candidates, key=lambda c: c["length"], reverse=True)[:limit]


def _axis_support(mask: np.ndarray, axis: str, pos, span_lo, span_hi, tol: int = 6) -> float:
    """How continuously a line exists at x=pos or y=pos across a span."""
    h, w = mask.shape[:2]
    span_lo, span_hi = sorted((int(span_lo), int(span_hi)))

    if axis == "v":
        y1, y2 = max(0, span_lo), min(h, span_hi)
        x1, x2 = max(0, int(pos) - tol), min(w, int(pos) + tol + 1)
        crop = mask[y1:y2, x1:x2]
        return 0.0 if crop.size == 0 else float(np.mean(np.any(crop > 127, axis=1)))

    x1, x2 = max(0, span_lo), min(w, span_hi)
    y1, y2 = max(0, int(pos) - tol), min(h, int(pos) + tol + 1)
    crop = mask[y1:y2, x1:x2]
    return 0.0 if crop.size == 0 else float(np.mean(np.any(crop > 127, axis=0)))


def _overlap_ratio(a1, a2, b1, b2) -> float:
    a1, a2 = sorted((float(a1), float(a2)))
    b1, b2 = sorted((float(b1), float(b2)))
    overlap = max(0.0, min(a2, b2) - max(a1, b1))
    return float(overlap / max(1.0, b2 - b1))


def detect_frame_by_morphological_lines(
    binary: np.ndarray,
    horizontal_lines: np.ndarray | None = None,
    vertical_lines: np.ndarray | None = None,
) -> FrameDetectionResult:
    """
    Rough detector based on long horizontal and vertical connected components.
    """
    h, w = binary.shape[:2]
    image_area = h * w

    if horizontal_lines is None or vertical_lines is None:
        horizontal_lines, vertical_lines = _build_line_masks(binary)

    v_lines = _component_line_candidates(vertical_lines, "v")
    h_lines = _component_line_candidates(horizontal_lines, "h")

    if len(v_lines) < 2 or len(h_lines) < 2:
        return FrameDetectionResult(False, None, None, 0.0, "morphological_lines")

    best_box = None
    best_score = -1.0

    for i, v1 in enumerate(v_lines):
        for v2 in v_lines[i + 1:]:
            left, right = sorted((int(v1["pos"]), int(v2["pos"])))
            frame_w = right - left

            if not (0.35 * w <= frame_w <= 0.98 * w):
                continue

            for j, h1 in enumerate(h_lines):
                for h2 in h_lines[j + 1:]:
                    top, bottom = sorted((int(h1["pos"]), int(h2["pos"])))
                    frame_h = bottom - top

                    if not (0.35 * h <= frame_h <= 0.98 * h):
                        continue

                    area_ratio = frame_w * frame_h / image_area
                    if not (0.20 <= area_ratio <= 0.95):
                        continue

                    span = np.mean(
                        [
                            _overlap_ratio(h1["lo"], h1["hi"], left, right),
                            _overlap_ratio(h2["lo"], h2["hi"], left, right),
                            _overlap_ratio(v1["lo"], v1["hi"], top, bottom),
                            _overlap_ratio(v2["lo"], v2["hi"], top, bottom),
                        ]
                    )
                    if span < 0.60:
                        continue

                    support = np.mean(
                        [
                            _axis_support(vertical_lines, "v", left, top, bottom),
                            _axis_support(vertical_lines, "v", right, top, bottom),
                            _axis_support(horizontal_lines, "h", top, left, right),
                            _axis_support(horizontal_lines, "h", bottom, left, right),
                        ]
                    )
                    if support < 0.40:
                        continue

                    area_score = min(1.0, area_ratio / 0.65)
                    score = 0.55 * support + 0.30 * span + 0.15 * area_score

                    if score > best_score:
                        best_score = score
                        best_box = left, top, right, bottom

    if best_box is None:
        return FrameDetectionResult(False, None, None, 0.0, "morphological_lines")

    left, top, right, bottom = best_box
    points = order_points(np.array([[left, top], [right, top], [right, bottom], [left, bottom]], np.float32))

    return FrameDetectionResult(
        found=True,
        points=points.tolist(),
        bounding_box=(left, top, right - left, bottom - top),
        confidence=float(np.clip(best_score, 0.0, 1.0)),
        method="morphological_lines",
    )


def detect_frame_by_contours(binary: np.ndarray) -> FrameDetectionResult:
    """Rough detector based on the largest connected contour."""
    h, w = binary.shape[:2]
    image_area = h * w

    inverted = cv2.bitwise_not(binary)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    connected = cv2.morphologyEx(inverted, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(connected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best_bbox = None
    best_area = 0
    for contour in contours:
        if cv2.contourArea(contour) < 0.02 * image_area:
            continue

        x, y, bw, bh = cv2.boundingRect(contour)
        if bw < 0.4 * w or bh < 0.4 * h:
            continue

        rect_area = bw * bh
        if rect_area > best_area:
            best_area = rect_area
            best_bbox = x, y, bw, bh

    if best_bbox is None:
        return FrameDetectionResult(False, None, None, 0.0, "contours")

    x, y, bw, bh = best_bbox
    points = order_points(np.array([[x, y], [x + bw, y], [x + bw, y + bh], [x, y + bh]], np.float32))

    return FrameDetectionResult(
        True,
        points.tolist(),
        best_bbox,
        float(min(1.0, best_area / image_area)),
        "contours",
    )


def detect_frame_by_hough(binary: np.ndarray) -> FrameDetectionResult:
    """Rough detector based on long Hough line segments."""
    h, w = binary.shape[:2]

    inverted = cv2.bitwise_not(binary)
    edges = cv2.Canny(inverted, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        120,
        minLineLength=int(min(w, h) * 0.25),
        maxLineGap=20,
    )

    if lines is None:
        return FrameDetectionResult(False, None, None, 0.0, "hough")

    horizontal_y = []
    vertical_x = []

    for x1, y1, x2, y2 in lines[:, 0]:
        dx, dy = x2 - x1, y2 - y1
        length = float(np.hypot(dx, dy))
        angle = abs(np.degrees(np.arctan2(dy, dx)))

        if length < min(w, h) * 0.2:
            continue

        if angle < 10 or angle > 170:
            horizontal_y.append((y1 + y2) / 2)
        elif 80 < angle < 100:
            vertical_x.append((x1 + x2) / 2)

    if len(horizontal_y) < 2 or len(vertical_x) < 2:
        return FrameDetectionResult(False, None, None, 0.0, "hough")

    left, right = int(min(vertical_x)), int(max(vertical_x))
    top, bottom = int(min(horizontal_y)), int(max(horizontal_y))

    if right - left < 0.4 * w or bottom - top < 0.4 * h:
        return FrameDetectionResult(False, None, None, 0.0, "hough")

    points = order_points(np.array([[left, top], [right, top], [right, bottom], [left, bottom]], np.float32))
    bbox = left, top, right - left, bottom - top
    confidence = min(1.0, (right - left) * (bottom - top) / (w * h))

    return FrameDetectionResult(True, points.tolist(), bbox, float(confidence), "hough")


def _rough_by_min_area_rect(binary: np.ndarray):
    """Tilt-tolerant rough detector using cv2.minAreaRect on the biggest contour."""
    h, w = binary.shape[:2]
    image_area = h * w

    inverted = cv2.bitwise_not(binary)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    connected = cv2.morphologyEx(inverted, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(connected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best_rect = None
    best_area = 0.0

    for contour in contours:
        if cv2.contourArea(contour) < 0.15 * image_area:
            continue

        rect = cv2.minAreaRect(contour)
        rw, rh = rect[1]

        if rw < 0.40 * w and rh < 0.40 * h:
            continue

        rect_area = rw * rh
        if rect_area > best_area:
            best_area = rect_area
            best_rect = rect

    if best_rect is None:
        return None

    return order_points(cv2.boxPoints(best_rect))


# =============================================================================
# Refinement: inner frame, fitted edges, min-area rectangle
# =============================================================================

def _continuous_fit_score(points: np.ndarray, expected_direction: np.ndarray, p1: np.ndarray, length: float, n_cells: int, inlier_width: int):
    """
    Score one possible stroke by how much of the side length its inliers cover.
    """
    line = _fit_line(points)
    if line is None:
        return 0.0, None, None

    fitted_direction = np.array([line[0], line[1]], dtype=np.float32)
    if abs(float(fitted_direction @ expected_direction)) < 0.90:
        return 0.0, line, None

    distances = _line_distance(points, line)
    inliers = points[distances <= inlier_width]

    if len(inliers) < 30:
        return 0.0, line, None

    along = (inliers - p1) @ expected_direction
    cells = np.clip((along / max(length, 1.0) * n_cells).astype(int), 0, n_cells - 1)
    continuity = len(np.unique(cells)) / float(n_cells)

    return continuity, line, distances <= inlier_width


def _fit_edge_line_from_band(
    line_points: np.ndarray,
    p1,
    p2,
    search_width: int = 22,
    extend: int = 40,
    inlier_width: int = 3,
    outward=None,
):
    """
    Fit the real frame edge near p1->p2.

    Several parallel strokes may be present. The selected stroke is the one that
    spans the side most continuously. The outward vector is only a tie-breaker.
    """
    if line_points is None or len(line_points) < 50:
        return None

    p1 = np.asarray(p1, dtype=np.float32)
    p2 = np.asarray(p2, dtype=np.float32)

    direction = p2 - p1
    length = float(np.linalg.norm(direction))
    if length < 50:
        return None

    direction /= length
    normal = np.array([-direction[1], direction[0]], dtype=np.float32)

    if outward is not None and float(normal @ np.asarray(outward, dtype=np.float32)) < 0:
        normal = -normal

    relative = line_points - p1
    along = relative @ direction
    signed = relative @ normal
    inside_band = (along >= -extend) & (along <= length + extend) & (np.abs(signed) <= search_width)

    band_points = line_points[inside_band]
    band_signed = signed[inside_band]

    if len(band_points) < 50:
        return None

    # Peel off up to 4 parallel strokes and keep the most continuous one.
    n_cells = max(20, int(length / 15))
    remaining = band_points.copy()
    remaining_signed = band_signed.copy()
    best_line = None
    best_continuity = -1.0
    best_position = 1e18

    for _ in range(4):
        if len(remaining) < 30:
            break

        continuity, line, inlier_mask = _continuous_fit_score(
            remaining, direction, p1, length, n_cells, inlier_width
        )
        if line is None or inlier_mask is None or inlier_mask.sum() < 30:
            break

        position = float(np.median(remaining_signed[inlier_mask]))

        if continuity > best_continuity + 0.08:
            best_line = line
            best_continuity = continuity
            best_position = position
        elif abs(continuity - best_continuity) <= 0.08 and position < best_position:
            best_line = line
            best_continuity = continuity
            best_position = position

        remaining = remaining[~inlier_mask]
        remaining_signed = remaining_signed[~inlier_mask]

    if best_line is not None and best_continuity >= 0.25:
        distances = _line_distance(band_points, best_line)
        tight_points = band_points[distances <= inlier_width]
        if len(tight_points) >= 50:
            band_points = tight_points

    line = _fit_line(band_points)
    if line is None:
        return None

    fitted_direction = np.array([line[0], line[1]], dtype=np.float32)
    if abs(float(fitted_direction @ direction)) < 0.90:
        return None

    distances = _line_distance(band_points, line)
    inliers = band_points[distances <= inlier_width]

    if len(inliers) >= 50:
        line = _fit_line(inliers)

    return line


def _refine_quad_from_rough(
    rough_points: np.ndarray,
    horizontal_lines: np.ndarray,
    vertical_lines: np.ndarray,
    image_shape,
    search_width: int = 22,
    extend: int = 40,
):
    """Refine a rough rectangle into a line-intersection quadrilateral."""
    rough = order_points(rough_points)
    tl, tr, br, bl = rough
    center = rough.mean(axis=0)

    horizontal_points = _mask_points(horizontal_lines)
    vertical_points = _mask_points(vertical_lines)

    if len(horizontal_points) < 100 or len(vertical_points) < 100:
        return None

    edge_specs = [
        ("top", horizontal_points, tl, tr, 0.5 * (tl + tr) - center),
        ("bottom", horizontal_points, bl, br, 0.5 * (bl + br) - center),
        ("right", vertical_points, tr, br, 0.5 * (tr + br) - center),
        ("left", vertical_points, tl, bl, 0.5 * (tl + bl) - center),
    ]

    fitted = {
        name: _fit_edge_line_from_band(points, a, b, search_width, extend, outward=outward)
        for name, points, a, b, outward in edge_specs
    }

    if any(line is None for line in fitted.values()):
        return None

    corners = [
        _intersect_lines(fitted["top"], fitted["left"]),
        _intersect_lines(fitted["top"], fitted["right"]),
        _intersect_lines(fitted["bottom"], fitted["right"]),
        _intersect_lines(fitted["bottom"], fitted["left"]),
    ]

    if any(point is None for point in corners):
        return None

    refined = order_points(np.array(corners, dtype=np.float32))
    return refined if _validate_quad(refined, image_shape) else None


def _strong_lines_in_band(mask: np.ndarray, axis: str, lo, hi, span_lo, span_hi, min_frac: float = 0.50):
    """
    Find strong horizontal rows or vertical columns inside a band.
    axis='h' scans rows. axis='v' scans columns.
    """
    h, w = mask.shape[:2]

    if axis == "h":
        lo, hi = max(0, int(lo)), min(h, int(hi))
        span_lo, span_hi = max(0, int(span_lo)), min(w, int(span_hi))
        if hi <= lo or span_hi <= span_lo:
            return []

        band = mask[lo:hi, span_lo:span_hi]
        profile = (band > 127).sum(axis=1)
    else:
        lo, hi = max(0, int(lo)), min(w, int(hi))
        span_lo, span_hi = max(0, int(span_lo)), min(h, int(span_hi))
        if hi <= lo or span_hi <= span_lo:
            return []

        band = mask[span_lo:span_hi, lo:hi]
        profile = (band > 127).sum(axis=0)

    length = span_hi - span_lo
    idx = np.where(profile >= min_frac * length)[0]

    if len(idx) == 0:
        idx = np.where(profile >= 0.30 * length)[0]
        if len(idx) == 0:
            return []

    centers = []
    start = idx[0]

    for k in range(1, len(idx)):
        if idx[k] != idx[k - 1] + 1:
            centers.append(lo + (start + idx[k - 1]) // 2)
            start = idx[k]

    centers.append(lo + (start + idx[-1]) // 2)
    return centers


def _find_inner_frame_box(rough_points: np.ndarray, horizontal_lines: np.ndarray, vertical_lines: np.ndarray, image_shape, search_frac: float = 0.18):
    """
    Search inward from a rough outer box and choose inner parallel frame lines.
    """
    h, w = image_shape[:2]
    tl, tr, br, bl = order_points(rough_points)

    x0 = int(min(tl[0], bl[0]))
    x1 = int(max(tr[0], br[0]))
    y0 = int(min(tl[1], tr[1]))
    y1 = int(max(bl[1], br[1]))

    sx0 = x0 + int(0.20 * (x1 - x0))
    sx1 = x1 - int(0.20 * (x1 - x0))
    sy0 = y0 + int(0.20 * (y1 - y0))
    sy1 = y1 - int(0.20 * (y1 - y0))

    def innermost(side: str):
        for frac in (search_frac, 0.28, 0.40):
            dx = int(frac * w)
            dy = int(frac * h)

            if side == "top":
                lines = _strong_lines_in_band(horizontal_lines, "h", y0, y0 + dy, sx0, sx1)
                if lines:
                    return max(lines)
            elif side == "bottom":
                lines = _strong_lines_in_band(horizontal_lines, "h", y1 - dy, y1, sx0, sx1)
                if lines:
                    return min(lines)
            elif side == "left":
                lines = _strong_lines_in_band(vertical_lines, "v", x0, x0 + dx, sy0, sy1)
                if lines:
                    return max(lines)
            else:
                lines = _strong_lines_in_band(vertical_lines, "v", x1 - dx, x1, sy0, sy1)
                if lines:
                    return min(lines)

        return None

    top = innermost("top")
    bottom = innermost("bottom")
    left = innermost("left")
    right = innermost("right")

    if None in (top, bottom, left, right):
        return None
    if bottom - top < 0.30 * h or right - left < 0.30 * w:
        return None

    return order_points(np.array([[left, top], [right, top], [right, bottom], [left, bottom]], np.float32))


def _refine_via_min_area_rect(binary: np.ndarray, rough_points: np.ndarray, image_shape, border_band_frac: float = 0.05):
    """
    Fit a rotated rectangle to long strokes inside a band around the rough frame.
    """
    h, w = image_shape[:2]
    inverted = cv2.bitwise_not(binary)

    pts = order_points(rough_points)
    center = pts.mean(axis=0)
    band = max(8, int(border_band_frac * min(w, h)))

    outer = (pts + np.sign(pts - center) * band).astype(np.int32)
    inner = (pts - np.sign(pts - center) * band).astype(np.int32)

    perimeter_mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(perimeter_mask, [outer], 255)
    cv2.fillPoly(perimeter_mask, [inner], 0)

    perimeter_ink = cv2.bitwise_and(inverted, inverted, mask=perimeter_mask)

    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(30, w // 12), 1))
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(30, h // 12)))

    long_lines = cv2.bitwise_or(
        cv2.morphologyEx(perimeter_ink, cv2.MORPH_OPEN, horizontal_kernel),
        cv2.morphologyEx(perimeter_ink, cv2.MORPH_OPEN, vertical_kernel),
    )

    points = _mask_points(long_lines)
    if len(points) < 200:
        return None

    box = order_points(cv2.boxPoints(cv2.minAreaRect(points)))
    return box if _validate_quad(box, image_shape) else None


# =============================================================================
# Support scoring and candidate selection
# =============================================================================

def _segment_support(binary: np.ndarray, p1, p2, band_frac: float) -> float:
    """Fraction of sampled segment points that have nearby ink."""
    h, w = binary.shape[:2]
    inverted = cv2.bitwise_not(binary)

    p1 = np.asarray(p1, dtype=np.float32)
    p2 = np.asarray(p2, dtype=np.float32)

    band = max(2, int(band_frac * min(w, h)))
    n_samples = int(max(1, np.linalg.norm(p2 - p1) // 4))

    hits = 0
    for t in np.linspace(0, 1, n_samples):
        x, y = p1 + t * (p2 - p1)
        xi, yi = int(round(x)), int(round(y))

        x0, x1 = max(0, xi - band), min(w, xi + band + 1)
        y0, y1 = max(0, yi - band), min(h, yi + band + 1)
        patch = inverted[y0:y1, x0:x1]

        if patch.size and patch.max() > 127:
            hits += 1

    return hits / max(1, n_samples)


def _edge_support(binary: np.ndarray, p1, p2) -> float:
    return _segment_support(binary, p1, p2, band_frac=0.006)


def _perimeter_support(binary: np.ndarray, points: np.ndarray) -> float:
    pts = order_points(points)
    supports = [_segment_support(binary, pts[i], pts[(i + 1) % 4], band_frac=0.012) for i in range(4)]
    lengths = [np.linalg.norm(pts[(i + 1) % 4] - pts[i]) for i in range(4)]
    return float(np.average(supports, weights=np.maximum(lengths, 1)))


def _edges_of_quad(quad: np.ndarray):
    tl, tr, br, bl = order_points(quad)
    return {
        "top": (tl, tr),
        "bottom": (bl, br),
        "left": (tl, bl),
        "right": (tr, br),
    }


def _unique_candidates(candidates: list[tuple[np.ndarray, str]], atol: float = 2.0):
    unique = []
    for points, kind in candidates:
        points = order_points(points)
        if not any(np.allclose(points, old_points, atol=atol) for old_points, _ in unique):
            unique.append((points, kind))

    return unique


def _assemble_from_best_edges(binary: np.ndarray, candidates: list[tuple[np.ndarray, str]], image_shape):
    """
    Build a new quad from the best-supported top, bottom, left and right edges.
    """
    h, w = image_shape[:2]
    pooled = {"top": [], "bottom": [], "left": [], "right": []}

    def span_fraction(a, b, horizontal: bool) -> float:
        a = np.asarray(a, dtype=np.float32)
        b = np.asarray(b, dtype=np.float32)
        return abs(b[0] - a[0]) / max(1.0, w) if horizontal else abs(b[1] - a[1]) / max(1.0, h)

    for quad, _kind in candidates:
        for side, (a, b) in _edges_of_quad(quad).items():
            pooled[side].append((_edge_support(binary, a, b), a, b))

    if not all(pooled.values()):
        return None

    chosen_edges = {}

    for side, edges in pooled.items():
        horizontal = side in ("top", "bottom")
        scored = [(support, a, b, span_fraction(a, b, horizontal)) for support, a, b in edges]
        max_span = max(item[3] for item in scored)

        full = [
            (support, a, b)
            for support, a, b, span in scored
            if span >= 0.85 * max_span and support >= 0.80
        ]

        if not full:
            max_support = max(support for support, _a, _b in edges)
            full = [(support, a, b) for support, a, b in edges if support >= max_support - 0.05]

        # Pick the innermost of the accepted full-span edges.
        if side == "top":
            chosen_edges[side] = max(full, key=lambda e: 0.5 * (e[1][1] + e[2][1]))
        elif side == "bottom":
            chosen_edges[side] = min(full, key=lambda e: 0.5 * (e[1][1] + e[2][1]))
        elif side == "left":
            chosen_edges[side] = max(full, key=lambda e: 0.5 * (e[1][0] + e[2][0]))
        else:
            chosen_edges[side] = min(full, key=lambda e: 0.5 * (e[1][0] + e[2][0]))

    top_line = _line_from_segment(*chosen_edges["top"][1:])
    bottom_line = _line_from_segment(*chosen_edges["bottom"][1:])
    left_line = _line_from_segment(*chosen_edges["left"][1:])
    right_line = _line_from_segment(*chosen_edges["right"][1:])

    if any(line is None for line in (top_line, bottom_line, left_line, right_line)):
        return None

    corners = [
        _intersect_lines(top_line, left_line),
        _intersect_lines(top_line, right_line),
        _intersect_lines(bottom_line, right_line),
        _intersect_lines(bottom_line, left_line),
    ]

    if any(point is None for point in corners):
        return None

    assembled = order_points(np.array(corners, dtype=np.float32))
    return assembled if _validate_quad(assembled, image_shape) else None


def _choose_candidate(binary: np.ndarray, candidates: list[tuple[np.ndarray, str]]):
    scored = [
        (_perimeter_support(binary, points), abs(cv2.contourArea(points.astype(np.float32))), points, kind)
        for points, kind in candidates
    ]

    if not scored:
        return None

    best_support = max(support for support, _area, _points, _kind in scored)

    # The assembled candidate is deliberately built from the best side-by-side
    # evidence. Prefer it unless it is clearly weaker than another candidate.
    assembled = [item for item in scored if item[3] == "assembled"]
    if assembled and assembled[0][0] >= best_support - 0.10:
        return assembled[0]

    support_floor = best_support - 0.06
    strong = [item for item in scored if item[0] >= support_floor] or scored

    kind_rank = {"edge": 0, "mar": 1, "inner": 2, "rough": 3, "assembled": -1}
    strong.sort(key=lambda item: (kind_rank.get(item[3], 9), item[1], -item[0]))

    return strong[0]


# =============================================================================
# Deskew
# =============================================================================

def estimate_skew_angle(binary: np.ndarray, max_abs_deg: float = 8.0) -> float:
    """
    Estimate small global skew using long near-horizontal / near-vertical lines.

    Return the angle, in degrees, used by deskew().
    """
    h, w = binary.shape[:2]

    inverted = cv2.bitwise_not(binary)
    edges = cv2.Canny(inverted, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        150,
        minLineLength=int(0.4 * min(h, w)),
        maxLineGap=15,
    )

    if lines is None:
        return 0.0

    residual_angles = []

    for x1, y1, x2, y2 in lines[:, 0]:
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))

        for reference in (0.0, 90.0, -90.0, 180.0):
            residual = angle - reference
            if abs(residual) <= max_abs_deg:
                residual_angles.append(residual)
                break

    if len(residual_angles) < 5:
        return 0.0

    return float(np.median(residual_angles))


def deskew(binary: np.ndarray):
    """Return (deskewed_binary, original_to_deskewed_matrix, inverse_matrix)."""
    angle = estimate_skew_angle(binary)
    h, w = binary.shape[:2]

    if abs(angle) < 0.2:
        identity = np.eye(2, 3, dtype=np.float32)
        return binary, identity, identity

    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

    deskewed = cv2.warpAffine(
        binary,
        matrix,
        (w, h),
        flags=cv2.INTER_NEAREST,
        borderValue=255,
    )

    inverse = cv2.invertAffineTransform(matrix)
    return deskewed, matrix, inverse


# =============================================================================
# Debug helpers
# =============================================================================

def _save_debug_image(debug_dir: Path | None, filename: str, image: np.ndarray):
    if debug_dir is None:
        return

    debug_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(debug_dir / filename), image)


def _draw_quads(binary: np.ndarray, quads: list[tuple[np.ndarray, str]], filename: str, debug_dir: Path | None):
    if debug_dir is None:
        return

    image = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)

    for i, (quad, label) in enumerate(quads):
        points = order_points(quad).astype(int)
        cv2.polylines(image, [points], True, (0, 0, 255), 4)
        cv2.putText(
            image,
            f"{i}_{label}",
            tuple(points[0]),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.5,
            (0, 0, 255),
            3,
        )

    _save_debug_image(debug_dir, filename, image)


def _draw_chosen(binary: np.ndarray, points: np.ndarray, kind: str, support: float, debug_dir: Path | None):
    if debug_dir is None:
        return

    image = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
    pts = order_points(points).astype(int)

    cv2.polylines(image, [pts], True, (0, 0, 255), 8)
    cv2.putText(
        image,
        f"CHOSEN_{kind}_{support:.3f}",
        tuple(pts[0]),
        cv2.FONT_HERSHEY_SIMPLEX,
        2,
        (0, 0, 255),
        5,
    )

    _save_debug_image(debug_dir, "08_chosen.png", image)


# =============================================================================
# Main entry point
# =============================================================================

def detect_frame(binary: np.ndarray, debug: bool = True, debug_dir: str | Path = "outputs/debug/steps") -> FrameDetectionResult:
    """
    Detect a cadastral frame in a binary image.

    Pipeline:
    1. Deskew the image.
    2. Extract horizontal and vertical long-line masks.
    3. Create rough frame candidates with several fallback methods.
    4. Refine rough candidates into inner, edge-fitted and rotated candidates.
    5. Assemble a quad from the best individual side evidence.
    6. Choose the best-supported candidate and map it back to original coordinates.
    """
    work, _matrix, inverse_matrix = deskew(binary)
    binary = work
    shape = binary.shape
    debug_path = Path(debug_dir) if debug else None

    horizontal_lines, vertical_lines = _build_line_masks(binary)

    _save_debug_image(debug_path, "00_binary.png", binary)
    _save_debug_image(debug_path, "01_inverted.png", cv2.bitwise_not(binary))
    _save_debug_image(debug_path, "02_horizontal_lines.png", horizontal_lines)
    _save_debug_image(debug_path, "03_vertical_lines.png", vertical_lines)
    _save_debug_image(debug_path, "04_h_plus_v_lines.png", cv2.bitwise_or(horizontal_lines, vertical_lines))

    roughs: list[tuple[np.ndarray, str]] = []

    for result in (
        detect_frame_by_morphological_lines(binary, horizontal_lines, vertical_lines),
        detect_frame_by_contours(binary),
        detect_frame_by_hough(binary),
    ):
        if result.found:
            roughs.append((np.array(result.points, dtype=np.float32), result.method))

    min_area_rough = _rough_by_min_area_rect(binary)
    if min_area_rough is not None:
        roughs.append((min_area_rough, "min_area_rect"))

    if not roughs:
        return FrameDetectionResult(False, None, None, 0.0, "none")

    base_method = roughs[0][1]
    _draw_quads(binary, roughs, "05_roughs.png", debug_path)

    candidates: list[tuple[np.ndarray, str]] = []

    for rough, _method in roughs:
        rough = order_points(rough)
        candidates.append((rough, "rough"))

        inner = _find_inner_frame_box(rough, horizontal_lines, vertical_lines, shape)
        seed = inner if inner is not None else rough

        if inner is not None:
            candidates.append((inner, "inner"))

        edge_refined = _refine_quad_from_rough(
            seed,
            horizontal_lines,
            vertical_lines,
            shape,
            search_width=18,
            extend=35,
        )
        if edge_refined is not None:
            candidates.append((edge_refined, "edge"))

        mar_refined = _refine_via_min_area_rect(binary, rough, shape)
        if mar_refined is not None:
            candidates.append((mar_refined, "mar"))

            mar_refined_again = _refine_via_min_area_rect(binary, mar_refined, shape, border_band_frac=0.03)
            if mar_refined_again is not None:
                candidates.append((mar_refined_again, "mar"))

    candidates = _unique_candidates(candidates)

    assembled = _assemble_from_best_edges(binary, candidates, shape)
    if assembled is not None:
        candidates.append((assembled, "assembled"))

    _draw_quads(binary, candidates, "06_all_candidates.png", debug_path)

    chosen = _choose_candidate(binary, candidates)
    if chosen is None:
        return FrameDetectionResult(False, None, None, 0.0, "no_valid_candidate")

    support, _area, points, kind = chosen
    _draw_chosen(binary, points, kind, support, debug_path)

    # Map the result from deskewed image coordinates back to original coordinates.
    points = order_points(_apply_affine(points, inverse_matrix))
    bbox = _bbox_from_points(points)

    method = f"{kind if kind == 'assembled' else base_method}_refined"
    confidence = float(min(1.0, max(0.5, support)))

    return FrameDetectionResult(
        found=True,
        points=points.tolist(),
        bounding_box=bbox,
        confidence=confidence,
        method=method,
    )
