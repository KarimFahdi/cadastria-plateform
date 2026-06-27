# """
# Tick detection along real quadrilateral frame edges.

# This version follows the detected frame points directly, so it works better
# when the cadastral frame is slightly rotated or skewed.
# """

# import cv2
# import numpy as np
# from scipy.signal import find_peaks
# from dataclasses import dataclass
# from typing import List, Tuple, Optional, Dict


# @dataclass
# class TickMark:
#     axis: str
#     position: float
#     strength: float
#     label_roi: Tuple[int, int, int, int] = (0, 0, 0, 0)
#     label_value: Optional[float] = None
#     point: Tuple[float, float] | None = None


# def order_points(points: np.ndarray) -> np.ndarray:
#     points = np.array(points, dtype=np.float32)

#     s = points.sum(axis=1)
#     diff = np.diff(points, axis=1).reshape(-1)

#     top_left = points[np.argmin(s)]
#     bottom_right = points[np.argmax(s)]
#     top_right = points[np.argmin(diff)]
#     bottom_left = points[np.argmax(diff)]

#     return np.array(
#         [top_left, top_right, bottom_right, bottom_left],
#         dtype=np.float32,
#     )


# def _inward_normal(p1: np.ndarray, p2: np.ndarray, centroid: np.ndarray) -> np.ndarray:
#     direction = p2 - p1
#     length = float(np.linalg.norm(direction))

#     if length == 0:
#         return np.array([0.0, 0.0], dtype=np.float32)

#     direction = direction / length

#     n1 = np.array([-direction[1], direction[0]], dtype=np.float32)
#     n2 = -n1

#     midpoint = (p1 + p2) / 2.0

#     if np.dot(centroid - midpoint, n1) > 0:
#         return n1

#     return n2


# def _clip_roi(roi, img_w, img_h):
#     x1, y1, x2, y2 = roi

#     x1 = max(0, min(img_w, int(round(x1))))
#     x2 = max(0, min(img_w, int(round(x2))))
#     y1 = max(0, min(img_h, int(round(y1))))
#     y2 = max(0, min(img_h, int(round(y2))))

#     return x1, y1, x2, y2


# def _compute_label_roi_from_point(
#     point: np.ndarray,
#     axis: str,
#     normal_in: np.ndarray,
#     img_w: int,
#     img_h: int,
# ) -> Tuple[int, int, int, int]:
#     """
#     Compute ROI around the expected coordinate label location.

#     Labels are usually inside the frame:
#     - right axis labels: left of the right border
#     - bottom axis labels: above the bottom border
#     """
#     point = np.array(point, dtype=np.float32)

#     if axis in ("right", "left"):
#         offset = 95
#         roi_w = 330
#         roi_h = 130

#     elif axis in ("bottom", "top"):
#         offset = 95
#         roi_w = 160
#         roi_h = 320

#     else:
#         offset = 90
#         roi_w = 250
#         roi_h = 160

#     center = point + normal_in * offset

#     x1 = center[0] - roi_w / 2
#     x2 = center[0] + roi_w / 2
#     y1 = center[1] - roi_h / 2
#     y2 = center[1] + roi_h / 2

#     return _clip_roi((x1, y1, x2, y2), img_w, img_h)


# def _detect_ticks_on_edge(
#     inverted: np.ndarray,
#     p1: np.ndarray,
#     p2: np.ndarray,
#     normal_in: np.ndarray,
#     axis: str,
#     search_inward: int = 40,
#     search_outward: int = 4,
#     min_peak_height: float = 5,
#     min_spacing: int = 50,
#     corner_margin: int = 35,
# ) -> List[Tuple[float, float, Tuple[float, float]]]:
#     """
#     Detect tick marks along one real frame edge.

#     Instead of scanning vertical/horizontal strips, this projects foreground pixels
#     into coordinates aligned with the actual slanted edge.
#     """
#     h, w = inverted.shape[:2]

#     p1 = np.array(p1, dtype=np.float32)
#     p2 = np.array(p2, dtype=np.float32)

#     direction = p2 - p1
#     length = float(np.linalg.norm(direction))

#     if length < 50:
#         return []

#     direction = direction / length

#     ys, xs = np.where(inverted > 127)

#     if len(xs) < 100:
#         return []

#     points = np.column_stack([xs, ys]).astype(np.float32)

#     rel = points - p1

#     along = rel @ direction
#     signed_dist = rel @ normal_in

#     mask = (
#         (along >= corner_margin)
#         & (along <= length - corner_margin)
#         & (signed_dist >= -search_outward)
#         & (signed_dist <= search_inward)
#     )

#     selected_along = along[mask]

#     if len(selected_along) < 20:
#         return []

#     bins = np.arange(0, int(length) + 2)
#     profile, _ = np.histogram(selected_along, bins=bins)

#     profile = profile.astype(float)

#     baseline = np.median(profile)
#     normalized = profile - baseline
#     normalized[normalized < 0] = 0

#     if len(normalized) >= 5:
#         kernel = np.ones(5) / 5.0
#         normalized = np.convolve(normalized, kernel, mode="same")

#     if len(normalized) < min_spacing:
#         return []

#     peaks, props = find_peaks(
#         normalized,
#         height=min_peak_height,
#         distance=min_spacing,
#         prominence=3,
#     )

#     results = []

#     for peak in peaks:
#         pos = float(peak)
#         strength = float(normalized[peak])
#         point = p1 + direction * pos

#         results.append(
#             (
#                 pos,
#                 strength,
#                 (float(point[0]), float(point[1])),
#             )
#         )

#     return results


# def _filter_regular_spacing(
#     ticks: List[Tuple[float, float, Tuple[float, float]]],
#     tolerance: float = 0.25,
# ) -> List[Tuple[float, float, Tuple[float, float]]]:
#     """
#     Keep only ticks that form a regular grid.
#     """
#     if len(ticks) <= 2:
#         return ticks

#     positions = np.array([t[0] for t in ticks], dtype=float)

#     best_inliers = []

#     for i in range(len(positions)):
#         for j in range(i + 1, len(positions)):
#             spacing = abs(positions[j] - positions[i])

#             if spacing < 30:
#                 continue

#             for divisor in [1, 2, 3]:
#                 base = spacing / divisor

#                 if base < 30:
#                     continue

#                 inliers = []

#                 for k, pos in enumerate(positions):
#                     offset = pos - positions[i]
#                     remainder = abs(offset % base)

#                     if remainder < tolerance * base or (base - remainder) < tolerance * base:
#                         inliers.append(k)

#                 if len(inliers) > len(best_inliers):
#                     best_inliers = inliers

#     if len(best_inliers) >= 2:
#         return [ticks[i] for i in best_inliers]

#     return ticks


# def detect_axis_ticks(
#     binary: np.ndarray,
#     frame_points: List[List[float]],
#     min_peak_height: float = 5,
#     min_spacing: int = 50,
# ) -> Dict[str, List[TickMark]]:
#     """
#     Detect ticks along the real frame edges.

#     frame_points must be ordered:
#     top-left, top-right, bottom-right, bottom-left
#     """
#     h, w = binary.shape[:2]

#     inverted = cv2.bitwise_not(binary) if np.mean(binary) > 127 else binary.copy()

#     pts = order_points(np.array(frame_points, dtype=np.float32))
#     tl, tr, br, bl = pts

#     centroid = np.mean(pts, axis=0)

#     edges = {
#         "right": (tr, br),
#         "bottom": (bl, br),
#         "left": (tl, bl),
#         "top": (tl, tr),
#     }

#     result = {}

#     for axis_name, (p1, p2) in edges.items():
#         normal_in = _inward_normal(p1, p2, centroid)

#         raw = _detect_ticks_on_edge(
#             inverted=inverted,
#             p1=p1,
#             p2=p2,
#             normal_in=normal_in,
#             axis=axis_name,
#             search_inward=40,
#             search_outward=4,
#             min_peak_height=min_peak_height,
#             min_spacing=min_spacing,
#             corner_margin=35,
#         )

#         filtered = _filter_regular_spacing(raw)

#         tick_list = []

#         for pos, strength, point_xy in filtered:
#             point = np.array(point_xy, dtype=np.float32)

#             roi = _compute_label_roi_from_point(
#                 point=point,
#                 axis=axis_name,
#                 normal_in=normal_in,
#                 img_w=w,
#                 img_h=h,
#             )

#             tick_list.append(
#                 TickMark(
#                     axis=axis_name,
#                     position=float(pos),
#                     strength=float(strength),
#                     label_roi=roi,
#                     label_value=None,
#                     point=(float(point[0]), float(point[1])),
#                 )
#             )

#         result[axis_name] = tick_list

#     return result


# def visualize_ticks(
#     image: np.ndarray,
#     ticks: Dict[str, List[TickMark]],
#     frame_points: List[List[float]],
# ) -> np.ndarray:
#     """Draw detected ticks and their OCR ROIs."""
#     vis = image.copy()

#     if len(vis.shape) == 2:
#         vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)

#     pts = order_points(np.array(frame_points, dtype=np.float32)).astype(np.int32)
#     cv2.polylines(vis, [pts], True, (0, 200, 0), 1)

#     colors = {
#         "right": (0, 0, 255),
#         "left": (0, 255, 0),
#         "bottom": (255, 0, 0),
#         "top": (255, 255, 0),
#     }

#     for axis_name, tick_list in ticks.items():
#         color = colors.get(axis_name, (128, 128, 128))

#         for tick in tick_list:
#             if tick.point is not None:
#                 x, y = tick.point
#                 cv2.circle(vis, (int(round(x)), int(round(y))), 8, color, 2)

#             x1, y1, x2, y2 = tick.label_roi
#             cv2.rectangle(vis, (x1, y1), (x2, y2), color, 1)

#             if tick.label_value is not None:
#                 cv2.putText(
#                     vis,
#                     f"{tick.label_value:.0f}",
#                     (x1, max(0, y1 - 4)),
#                     cv2.FONT_HERSHEY_SIMPLEX,
#                     0.45,
#                     color,
#                     1,
#                 )

#     return vis


# def ticks_to_json(ticks):
#     output = {}

#     for axis_name, tick_list in ticks.items():
#         output[axis_name] = []

#         for tick in tick_list:
#             output[axis_name].append(
#                 {
#                     "axis": tick.axis,
#                     "position": float(tick.position),
#                     "strength": float(tick.strength),
#                     "point": list(tick.point) if tick.point is not None else None,
#                     "label_roi": list(tick.label_roi),
#                     "label_value": tick.label_value,
#                 }
#             )

#     return output

"""
Tick detection along real quadrilateral frame edges.

This version follows the detected frame points directly, so it works better
when the cadastral frame is slightly rotated or skewed.

Extra rule added:
A tick candidate is kept only if the detected black pixels form a connected
component touching the frame line and extending inward from that line.
This rejects digits/letters/noise that create peaks near the axis but are not
physically connected to the black frame border.
"""

import cv2
import numpy as np
from scipy.signal import find_peaks
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict


@dataclass
class TickMark:
    axis: str
    position: float
    strength: float
    label_roi: Tuple[int, int, int, int] = (0, 0, 0, 0)
    label_value: Optional[float] = None
    point: Tuple[float, float] | None = None


def order_points(points: np.ndarray) -> np.ndarray:
    points = np.array(points, dtype=np.float32)

    s = points.sum(axis=1)
    diff = np.diff(points, axis=1).reshape(-1)

    top_left = points[np.argmin(s)]
    bottom_right = points[np.argmax(s)]
    top_right = points[np.argmin(diff)]
    bottom_left = points[np.argmax(diff)]

    return np.array(
        [top_left, top_right, bottom_right, bottom_left],
        dtype=np.float32,
    )


def _inward_normal(p1: np.ndarray, p2: np.ndarray, centroid: np.ndarray) -> np.ndarray:
    direction = p2 - p1
    length = float(np.linalg.norm(direction))

    if length == 0:
        return np.array([0.0, 0.0], dtype=np.float32)

    direction = direction / length

    n1 = np.array([-direction[1], direction[0]], dtype=np.float32)
    n2 = -n1

    midpoint = (p1 + p2) / 2.0

    if np.dot(centroid - midpoint, n1) > 0:
        return n1

    return n2


def _clip_roi(roi, img_w, img_h):
    x1, y1, x2, y2 = roi

    x1 = max(0, min(img_w, int(round(x1))))
    x2 = max(0, min(img_w, int(round(x2))))
    y1 = max(0, min(img_h, int(round(y1))))
    y2 = max(0, min(img_h, int(round(y2))))

    return x1, y1, x2, y2


def _compute_label_roi_from_point(
    point: np.ndarray,
    axis: str,
    normal_in: np.ndarray,
    img_w: int,
    img_h: int,
) -> Tuple[int, int, int, int]:
    """
    Compute ROI around the expected coordinate label location.

    Labels are usually inside the frame:
    - right axis labels: left of the right border
    - bottom axis labels: above the bottom border
    """
    point = np.array(point, dtype=np.float32)

    if axis in ("right", "left"):
        offset = 95
        roi_w = 330
        roi_h = 130

    elif axis in ("bottom", "top"):
        offset = 95
        roi_w = 160
        roi_h = 320

    else:
        offset = 90
        roi_w = 250
        roi_h = 160

    center = point + normal_in * offset

    x1 = center[0] - roi_w / 2
    x2 = center[0] + roi_w / 2
    y1 = center[1] - roi_h / 2
    y2 = center[1] + roi_h / 2

    return _clip_roi((x1, y1, x2, y2), img_w, img_h)


def _candidate_is_connected_to_frame(
    along: np.ndarray,
    signed_dist: np.ndarray,
    candidate_pos: float,
    search_inward: int,
    search_outward: int,
    along_half_width: int = 14,
    contact_tolerance: int = 3,
    min_inward_reach: int = 9,
    dilation_size: int = 3,
) -> bool:
    """
    Return True only when a candidate is physically connected to the frame line.

    The local coordinate system is:
    - x/u: position along the frame edge
    - y/v: distance perpendicular to the edge
      signed_dist ~= 0 means the frame line.
      positive signed_dist means inside the frame.

    A real tick should have one connected foreground component that:
    1. touches the frame line region, and
    2. extends inward by at least `min_inward_reach` pixels.

    A digit/letter close to the border may create a peak, but usually fails
    because it is not connected to the frame-line component.
    """
    local = (
        (np.abs(along - candidate_pos) <= along_half_width)
        & (signed_dist >= -search_outward)
        & (signed_dist <= search_inward)
    )

    if np.count_nonzero(local) < 3:
        return False

    local_along = along[local]
    local_dist = signed_dist[local]

    width = 2 * along_half_width + 1
    height = search_outward + search_inward + 1

    canvas = np.zeros((height, width), dtype=np.uint8)

    u = np.round(local_along - candidate_pos + along_half_width).astype(int)
    v = np.round(local_dist + search_outward).astype(int)

    valid = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    canvas[v[valid], u[valid]] = 255

    # Small dilation makes the test tolerant to one-pixel breaks caused by
    # thresholding, anti-aliasing, or slightly broken scanned lines.
    if dilation_size and dilation_size > 1:
        kernel = np.ones((dilation_size, dilation_size), dtype=np.uint8)
        canvas = cv2.dilate(canvas, kernel, iterations=1)

    num_labels, labels = cv2.connectedComponents(canvas, connectivity=8)

    if num_labels <= 1:
        return False

    frame_limit = search_outward + contact_tolerance
    inward_limit = search_outward + min_inward_reach

    for label_id in range(1, num_labels):
        ys, xs = np.where(labels == label_id)

        if len(xs) == 0:
            continue

        touches_frame = np.any(ys <= frame_limit)
        reaches_inside = np.any(ys >= inward_limit)

        if touches_frame and reaches_inside:
            return True

    return False


def _detect_ticks_on_edge(
    inverted: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    normal_in: np.ndarray,
    axis: str,
    search_inward: int = 40,
    search_outward: int = 4,
    min_peak_height: float = 5,
    min_spacing: int = 50,
    corner_margin: int = 35,
) -> List[Tuple[float, float, Tuple[float, float]]]:
    """
    Detect tick marks along one real frame edge.

    Instead of scanning vertical/horizontal strips, this projects foreground pixels
    into coordinates aligned with the actual slanted edge.
    """
    p1 = np.array(p1, dtype=np.float32)
    p2 = np.array(p2, dtype=np.float32)

    direction = p2 - p1
    length = float(np.linalg.norm(direction))

    if length < 50:
        return []

    direction = direction / length

    ys, xs = np.where(inverted > 127)

    if len(xs) < 100:
        return []

    points = np.column_stack([xs, ys]).astype(np.float32)

    rel = points - p1

    along = rel @ direction
    signed_dist = rel @ normal_in

    mask = (
        (along >= corner_margin)
        & (along <= length - corner_margin)
        & (signed_dist >= -search_outward)
        & (signed_dist <= search_inward)
    )

    selected_along = along[mask]

    if len(selected_along) < 20:
        return []

    bins = np.arange(0, int(length) + 2)
    profile, _ = np.histogram(selected_along, bins=bins)

    profile = profile.astype(float)

    baseline = np.median(profile)
    normalized = profile - baseline
    normalized[normalized < 0] = 0

    if len(normalized) >= 5:
        kernel = np.ones(5) / 5.0
        normalized = np.convolve(normalized, kernel, mode="same")

    if len(normalized) < min_spacing:
        return []

    peaks, _ = find_peaks(
        normalized,
        height=min_peak_height,
        distance=min_spacing,
        prominence=3,
    )

    results = []

    for peak in peaks:
        pos = float(peak)

        # New criterion: reject candidates that are not connected to the frame line.
        if not _candidate_is_connected_to_frame(
            along=along,
            signed_dist=signed_dist,
            candidate_pos=pos,
            search_inward=search_inward,
            search_outward=search_outward,
            along_half_width=14,
            contact_tolerance=3,
            min_inward_reach=9,
            dilation_size=3,
        ):
            continue

        strength = float(normalized[peak])
        point = p1 + direction * pos

        results.append(
            (
                pos,
                strength,
                (float(point[0]), float(point[1])),
            )
        )

    return results


def _filter_regular_spacing(
    ticks: List[Tuple[float, float, Tuple[float, float]]],
    tolerance: float = 0.25,
) -> List[Tuple[float, float, Tuple[float, float]]]:
    """
    Keep only ticks that form a regular grid.
    """
    if len(ticks) <= 2:
        return ticks

    positions = np.array([t[0] for t in ticks], dtype=float)

    best_inliers = []

    for i in range(len(positions)):
        for j in range(i + 1, len(positions)):
            spacing = abs(positions[j] - positions[i])

            if spacing < 30:
                continue

            for divisor in [1, 2, 3]:
                base = spacing / divisor

                if base < 30:
                    continue

                inliers = []

                for k, pos in enumerate(positions):
                    offset = pos - positions[i]
                    remainder = abs(offset % base)

                    if remainder < tolerance * base or (base - remainder) < tolerance * base:
                        inliers.append(k)

                if len(inliers) > len(best_inliers):
                    best_inliers = inliers

    if len(best_inliers) >= 2:
        return [ticks[i] for i in best_inliers]

    return ticks


def detect_axis_ticks(
    binary: np.ndarray,
    frame_points: List[List[float]],
    min_peak_height: float = 5,
    min_spacing: int = 50,
) -> Dict[str, List[TickMark]]:
    """
    Detect ticks along the real frame edges.

    frame_points must be ordered:
    top-left, top-right, bottom-right, bottom-left
    """
    h, w = binary.shape[:2]

    inverted = cv2.bitwise_not(binary) if np.mean(binary) > 127 else binary.copy()

    pts = order_points(np.array(frame_points, dtype=np.float32))
    tl, tr, br, bl = pts

    centroid = np.mean(pts, axis=0)

    edges = {
        "right": (tr, br),
        "bottom": (bl, br),
        "left": (tl, bl),
        "top": (tl, tr),
    }

    result = {}

    for axis_name, (p1, p2) in edges.items():
        normal_in = _inward_normal(p1, p2, centroid)

        raw = _detect_ticks_on_edge(
            inverted=inverted,
            p1=p1,
            p2=p2,
            normal_in=normal_in,
            axis=axis_name,
            search_inward=40,
            search_outward=4,
            min_peak_height=min_peak_height,
            min_spacing=min_spacing,
            corner_margin=35,
        )

        filtered = _filter_regular_spacing(raw)

        tick_list = []

        for pos, strength, point_xy in filtered:
            point = np.array(point_xy, dtype=np.float32)

            roi = _compute_label_roi_from_point(
                point=point,
                axis=axis_name,
                normal_in=normal_in,
                img_w=w,
                img_h=h,
            )

            tick_list.append(
                TickMark(
                    axis=axis_name,
                    position=float(pos),
                    strength=float(strength),
                    label_roi=roi,
                    label_value=None,
                    point=(float(point[0]), float(point[1])),
                )
            )

        result[axis_name] = tick_list

    return result


def visualize_ticks(
    image: np.ndarray,
    ticks: Dict[str, List[TickMark]],
    frame_points: List[List[float]],
) -> np.ndarray:
    """Draw detected ticks and their OCR ROIs."""
    vis = image.copy()

    if len(vis.shape) == 2:
        vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)

    pts = order_points(np.array(frame_points, dtype=np.float32)).astype(np.int32)
    cv2.polylines(vis, [pts], True, (0, 200, 0), 1)

    colors = {
        "right": (0, 0, 255),
        "left": (0, 255, 0),
        "bottom": (255, 0, 0),
        "top": (255, 255, 0),
    }

    for axis_name, tick_list in ticks.items():
        color = colors.get(axis_name, (128, 128, 128))

        for tick in tick_list:
            if tick.point is not None:
                x, y = tick.point
                cv2.circle(vis, (int(round(x)), int(round(y))), 8, color, 2)

            x1, y1, x2, y2 = tick.label_roi
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 1)

            if tick.label_value is not None:
                cv2.putText(
                    vis,
                    f"{tick.label_value:.0f}",
                    (x1, max(0, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    color,
                    1,
                )

    return vis


def ticks_to_json(ticks):
    output = {}

    for axis_name, tick_list in ticks.items():
        output[axis_name] = []

        for tick in tick_list:
            output[axis_name].append(
                {
                    "axis": tick.axis,
                    "position": float(tick.position),
                    "strength": float(tick.strength),
                    "point": list(tick.point) if tick.point is not None else None,
                    "label_roi": list(tick.label_roi),
                    "label_value": tick.label_value,
                }
            )

    return output
