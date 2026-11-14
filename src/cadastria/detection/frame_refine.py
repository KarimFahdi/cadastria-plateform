"""Snap a detected frame onto the printed frame lines.

The frame detector straightens a scan only when it measures a rotation, and
its long-segment search misses rotations below about half a degree. On such
scans it returns a rectangle aligned with the image while the printed frame
is slightly turned: the corners can then be 10 to 20 px off, which is a few
metres on a 1/1000 plan. Each side is re-fitted here on the ink of the frame
line it lies on, and the corners are taken at the intersections.

A side is only moved when a long straight line clearly runs along it; any
doubt keeps the side as detected.
"""

from __future__ import annotations

import cv2
import numpy as np

SEARCH_BAND = 25      # px on each side of a detected side where its line is looked for
INLIER_BAND = 6       # px kept around the first fit for the final fit
STROKE_LENGTH = 100   # px, shortest straight run kept as part of a long line
END_MARGIN = 0.05     # share of each side ignored next to the corners
MIN_COVERAGE = 0.5    # share of the side the line must run along
MAX_TURN_DEG = 1.5    # largest change of direction accepted for a side
MAX_CORNER_SHIFT = 2 * SEARCH_BAND


def _order(points) -> np.ndarray:
    """4 corners as TL, TR, BR, BL (float64)."""
    pts = np.asarray(points, dtype=np.float64).reshape(4, 2)
    sums = pts.sum(axis=1)
    diffs = pts[:, 0] - pts[:, 1]
    return np.array(
        [pts[np.argmin(sums)], pts[np.argmax(diffs)], pts[np.argmax(sums)], pts[np.argmin(diffs)]],
        dtype=np.float64,
    )


def _intersect(line_a, line_b):
    (c1, v1), (c2, v2) = line_a, line_b
    matrix = np.array([[v1[0], -v2[0]], [v1[1], -v2[1]]], dtype=np.float64)
    if abs(np.linalg.det(matrix)) < 1e-9:
        return None
    t, _ = np.linalg.solve(matrix, np.asarray(c2, dtype=np.float64) - c1)
    return np.asarray(c1, dtype=np.float64) + t * np.asarray(v1, dtype=np.float64)


def _fit(points: np.ndarray):
    vx, vy, x0, y0 = cv2.fitLine(points.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    direction = np.array([vx, vy], dtype=np.float64)
    return np.array([x0, y0], dtype=np.float64), direction / np.linalg.norm(direction)


def fit_side(binary: np.ndarray, start, end, horizontal: bool):
    """
    Fit the frame line running along the side ``start`` -> ``end``.

    Returns (point, unit direction) of the fitted line, or None when no long
    straight line clearly follows the side.
    """
    start = np.asarray(start, dtype=np.float64)
    end = np.asarray(end, dtype=np.float64)
    direction = end - start
    length = float(np.linalg.norm(direction))
    if length < 10 * STROKE_LENGTH / 4:
        return None
    direction /= length
    normal = np.array([-direction[1], direction[0]])

    height, width = binary.shape[:2]
    pad = SEARCH_BAND + STROKE_LENGTH
    x0 = max(0, int(min(start[0], end[0]) - pad))
    x1 = min(width, int(max(start[0], end[0]) + pad) + 1)
    y0 = max(0, int(min(start[1], end[1]) - pad))
    y1 = min(height, int(max(start[1], end[1]) + pad) + 1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None

    # Long straight strokes only: text, ticks and symbols drop out.
    ink = (binary[y0:y1, x0:x1] < 128).astype(np.uint8) * 255
    shape = (STROKE_LENGTH, 1) if horizontal else (1, STROKE_LENGTH)
    lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, shape))

    ys, xs = np.nonzero(lines)
    if len(xs) == 0:
        return None
    points = np.column_stack([xs + x0, ys + y0]).astype(np.float64)

    relative = points - start
    along = relative @ direction
    across = relative @ normal
    keep = (along >= END_MARGIN * length) & (along <= (1 - END_MARGIN) * length) & (np.abs(across) <= SEARCH_BAND)
    points = points[keep]
    if len(points) < 0.5 * length:
        return None

    centre, line_dir = _fit(points)
    line_normal = np.array([-line_dir[1], line_dir[0]])
    inliers = points[np.abs((points - centre) @ line_normal) <= INLIER_BAND]
    if len(inliers) < 0.5 * length:
        return None
    centre, line_dir = _fit(inliers)

    turn = np.degrees(np.arccos(min(1.0, abs(float(line_dir @ direction)))))
    if turn > MAX_TURN_DEG:
        return None

    cells = np.unique(np.clip(((inliers - start) @ direction / length * 100).astype(int), 0, 99))
    if len(cells) < MIN_COVERAGE * 100 * (1 - 2 * END_MARGIN):
        return None

    if line_dir @ direction < 0:
        line_dir = -line_dir
    return centre, line_dir


def refine_frame(binary: np.ndarray, frame_points):
    """
    Snap the four sides of a detected frame onto the printed frame lines.

    Returns (corners TL, TR, BR, BL as a list of [x, y], number of sides
    moved). The detected corners come back unchanged when nothing could be
    fitted or when the result would move a corner implausibly far.
    """
    tl, tr, br, bl = _order(frame_points)
    sides = {
        "top": (tl, tr, True),
        "right": (tr, br, False),
        "bottom": (bl, br, True),
        "left": (tl, bl, False),
    }

    fitted = {}
    moved = 0
    for name, (a, b, horizontal) in sides.items():
        line = fit_side(binary, a, b, horizontal)
        if line is None:
            line = (a, (b - a) / np.linalg.norm(b - a))
        else:
            moved += 1
        fitted[name] = line

    original = [tl, tr, br, bl]
    corners = [
        _intersect(fitted["top"], fitted["left"]),
        _intersect(fitted["top"], fitted["right"]),
        _intersect(fitted["bottom"], fitted["right"]),
        _intersect(fitted["bottom"], fitted["left"]),
    ]

    if moved == 0 or any(c is None for c in corners):
        return [[float(x), float(y)] for x, y in original], 0

    shift = max(float(np.linalg.norm(c - o)) for c, o in zip(corners, original))
    if shift > MAX_CORNER_SHIFT:
        return [[float(x), float(y)] for x, y in original], 0

    return [[float(x), float(y)] for x, y in corners], moved
