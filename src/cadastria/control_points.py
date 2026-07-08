import cv2
import numpy as np
from pathlib import Path
from numbers import Integral

from cadastria.detection.tick_detector import visualize_ticks


X_AXES = ("bottom", "top")
Y_AXES = ("left", "right")


def _is_int(value):
    return isinstance(value, Integral) and not isinstance(value, bool)


def _tick_strength(tick):
    return float(getattr(tick, "strength", 0.0) or 0.0)


def _normalize(vector):
    vector = np.array(vector, dtype=np.float64)
    norm = np.linalg.norm(vector)

    if norm == 0:
        return vector

    return vector / norm


def _order_frame_points(frame_points):
    """
    Return frame points ordered as:
        top-left, top-right, bottom-right, bottom-left
    """

    pts = np.array(frame_points, dtype=np.float64)

    if pts.shape != (4, 2):
        raise ValueError("frame_points must contain exactly 4 points.")

    sums = pts[:, 0] + pts[:, 1]
    diffs = pts[:, 0] - pts[:, 1]

    top_left = pts[np.argmin(sums)]
    bottom_right = pts[np.argmax(sums)]
    top_right = pts[np.argmax(diffs)]
    bottom_left = pts[np.argmin(diffs)]

    return top_left, top_right, bottom_right, bottom_left


def _frame_geometry(frame_points):
    top_left, top_right, bottom_right, bottom_left = _order_frame_points(
        frame_points
    )

    return {
        "top_left": top_left,
        "top_right": top_right,
        "bottom_right": bottom_right,
        "bottom_left": bottom_left,
        "polygon": [
            top_left,
            top_right,
            bottom_right,
            bottom_left,
        ],
        "edges": {
            "top": (top_left, top_right),
            "right": (top_right, bottom_right),
            "bottom": (bottom_left, bottom_right),
            "left": (top_left, bottom_left),
        },
    }


def _edge_length(edge):
    p0, p1 = edge
    return float(np.linalg.norm(p1 - p0))


def _edge_direction(edge):
    p0, p1 = edge
    return _normalize(p1 - p0)


def _edge_normal(edge):
    direction = _edge_direction(edge)
    return np.array([-direction[1], direction[0]], dtype=np.float64)


def _anchor_from_local_tick_position(edge, tick_position):
    """
    Convert tick.position into a real point on the detected frame edge.

    Important:
    In your detector, tick.position is not an absolute image x/y.
    It is the distance along the corresponding frame edge.

    Example:
      bottom axis:
        position = distance from bottom-left corner along bottom edge

      right axis:
        position = distance from top-right corner along right edge
    """

    p0, p1 = edge
    direction = _edge_direction(edge)
    length = _edge_length(edge)

    position = float(tick_position)

    # Keep the anchor on the actual detected frame segment.
    position = max(0.0, min(length, position))

    return p0 + position * direction


def _line_intersection(line1_point, line1_direction, line2_point, line2_direction):
    d1 = np.array(line1_direction, dtype=np.float64)
    d2 = np.array(line2_direction, dtype=np.float64)

    matrix = np.array(
        [
            [d1[0], -d2[0]],
            [d1[1], -d2[1]],
        ],
        dtype=np.float64,
    )

    rhs = np.array(
        [
            line2_point[0] - line1_point[0],
            line2_point[1] - line1_point[1],
        ],
        dtype=np.float64,
    )

    det = np.linalg.det(matrix)

    if abs(det) < 1e-8:
        return None

    t, _ = np.linalg.solve(matrix, rhs)
    return line1_point + t * d1


def _line_segment_intersection(line_point, line_direction, seg_a, seg_b):
    """
    Intersect an infinite line with a finite segment.
    """

    d = np.array(line_direction, dtype=np.float64)
    e = np.array(seg_b - seg_a, dtype=np.float64)

    matrix = np.array(
        [
            [d[0], -e[0]],
            [d[1], -e[1]],
        ],
        dtype=np.float64,
    )

    rhs = np.array(
        [
            seg_a[0] - line_point[0],
            seg_a[1] - line_point[1],
        ],
        dtype=np.float64,
    )

    det = np.linalg.det(matrix)

    if abs(det) < 1e-8:
        return None

    t, u = np.linalg.solve(matrix, rhs)

    if u < -1e-6 or u > 1.0 + 1e-6:
        return None

    return line_point + t * d


def _unique_points(points, tolerance=2.0):
    unique = []

    for point in points:
        if point is None:
            continue

        already_exists = False

        for kept in unique:
            if np.linalg.norm(point - kept) <= tolerance:
                already_exists = True
                break

        if not already_exists:
            unique.append(point)

    return unique


def _clip_line_to_frame(line_point, line_direction, frame_geom):
    """
    Clip an infinite construction line to the detected frame polygon.
    """

    polygon = frame_geom["polygon"]

    frame_edges = [
        (polygon[0], polygon[1]),
        (polygon[1], polygon[2]),
        (polygon[2], polygon[3]),
        (polygon[3], polygon[0]),
    ]

    intersections = []

    for seg_a, seg_b in frame_edges:
        inter = _line_segment_intersection(
            line_point=line_point,
            line_direction=line_direction,
            seg_a=seg_a,
            seg_b=seg_b,
        )

        if inter is not None:
            intersections.append(inter)

    intersections = _unique_points(intersections)

    if len(intersections) < 2:
        return None

    if len(intersections) == 2:
        return intersections

    best_pair = None
    best_distance = -1.0

    for i in range(len(intersections)):
        for j in range(i + 1, len(intersections)):
            distance = np.linalg.norm(intersections[i] - intersections[j])

            if distance > best_distance:
                best_distance = distance
                best_pair = [intersections[i], intersections[j]]

    return best_pair


def _point_inside_frame(point, frame_geom):
    contour = np.array(
        frame_geom["polygon"],
        dtype=np.float32,
    ).reshape((-1, 1, 2))

    return cv2.pointPolygonTest(
        contour,
        (float(point[0]), float(point[1])),
        False,
    ) >= -1e-3


def _collect_labeled_ticks(ticks, axes):
    candidates = []

    for axis_name in axes:
        for tick in ticks.get(axis_name, []):
            value = getattr(tick, "label_value", None)
            position = getattr(tick, "position", None)

            if not _is_int(value):
                continue

            try:
                position = float(position)
            except (TypeError, ValueError):
                continue

            candidates.append(
                {
                    "axis": axis_name,
                    "position": position,
                    "value": int(value),
                    "strength": _tick_strength(tick),
                }
            )

    # Keep only one tick per coordinate value.
    unique = {}

    for item in candidates:
        value = item["value"]

        if value not in unique:
            unique[value] = item
        elif item["strength"] > unique[value]["strength"]:
            unique[value] = item

    return sorted(unique.values(), key=lambda item: item["position"])


def _choose_two_ticks(tick_list, min_pixel_gap=20):
    """
    Choose two ticks far apart.
    2 X ticks + 2 Y ticks produce 4 intersections.
    """

    if len(tick_list) < 2:
        return []

    ordered = sorted(tick_list, key=lambda item: item["position"])

    first = ordered[0]
    last = ordered[-1]

    if abs(last["position"] - first["position"]) < min_pixel_gap:
        return []

    if first["value"] == last["value"]:
        return []

    return [first, last]


def _tick_to_construction_line(tick, frame_geom):
    """
    Convert a selected tick into a construction line.

    Correct logic:
      - find the real anchor point on the detected frame edge
      - the line passes through this anchor
      - the line is perpendicular to the tick axis

    This fixes the previous error where tick.position was treated as an
    absolute image coordinate.
    """

    axis = tick["axis"]
    tick_position = float(tick["position"])
    coord_value = int(tick["value"])

    if axis == "bottom":
        edge = frame_geom["edges"]["bottom"]
        anchor = _anchor_from_local_tick_position(edge, tick_position)
        direction = _edge_normal(edge)

    elif axis == "top":
        edge = frame_geom["edges"]["top"]
        anchor = _anchor_from_local_tick_position(edge, tick_position)
        direction = _edge_normal(edge)

    elif axis == "left":
        edge = frame_geom["edges"]["left"]
        anchor = _anchor_from_local_tick_position(edge, tick_position)
        direction = _edge_normal(edge)

    elif axis == "right":
        edge = frame_geom["edges"]["right"]
        anchor = _anchor_from_local_tick_position(edge, tick_position)
        direction = _edge_normal(edge)

    else:
        raise ValueError(f"Unsupported axis: {axis}")

    direction = _normalize(direction)

    clipped_segment = _clip_line_to_frame(
        line_point=anchor,
        line_direction=direction,
        frame_geom=frame_geom,
    )

    return {
        "axis": axis,
        "coord_value": coord_value,
        "tick_position": tick_position,
        "anchor_point": anchor,
        "direction": direction,
        "clipped_segment": clipped_segment,
    }


def _serialize_line(line):
    clipped = line["clipped_segment"]

    if clipped is None:
        clipped_json = None
    else:
        clipped_json = [
            [
                float(clipped[0][0]),
                float(clipped[0][1]),
            ],
            [
                float(clipped[1][0]),
                float(clipped[1][1]),
            ],
        ]

    return {
        "axis": line["axis"],
        "coord_value": int(line["coord_value"]),
        "tick_position": float(line["tick_position"]),
        "anchor_point": [
            float(line["anchor_point"][0]),
            float(line["anchor_point"][1]),
        ],
        "direction": [
            float(line["direction"][0]),
            float(line["direction"][1]),
        ],
        "clipped_segment": clipped_json,
    }


def select_control_points(
    ticks,
    frame_points=None,
    min_points=3,
    max_points=4,
):
    """
    Select control points from detected ticks.

    Steps:
      1. Select 2 X ticks from bottom/top axes.
      2. Select 2 Y ticks from left/right axes.
      3. Draw lines through those ticks, perpendicular to their axes.
      4. Intersect X-lines with Y-lines.
      5. Return the inside-frame intersections.

    If 2 X ticks and 2 Y ticks are available, this returns 4 points.
    """

    if frame_points is None or len(frame_points) != 4:
        return {
            "ok": False,
            "reason": "frame_points must contain exactly 4 frame corners.",
            "points": [],
        }

    frame_geom = _frame_geometry(frame_points)

    x_ticks_all = _collect_labeled_ticks(ticks, X_AXES)
    y_ticks_all = _collect_labeled_ticks(ticks, Y_AXES)

    x_ticks = _choose_two_ticks(x_ticks_all)
    y_ticks = _choose_two_ticks(y_ticks_all)

    if len(x_ticks) < 2 or len(y_ticks) < 2:
        return {
            "ok": False,
            "reason": "Need at least 2 valid X ticks and 2 valid Y ticks.",
            "points": [],
            "available": {
                "x_ticks": len(x_ticks_all),
                "y_ticks": len(y_ticks_all),
            },
        }

    x_lines = [
        _tick_to_construction_line(tick, frame_geom)
        for tick in x_ticks
    ]

    y_lines = [
        _tick_to_construction_line(tick, frame_geom)
        for tick in y_ticks
    ]

    x_lines = [
        line for line in x_lines
        if line["clipped_segment"] is not None
    ]

    y_lines = [
        line for line in y_lines
        if line["clipped_segment"] is not None
    ]

    if len(x_lines) < 2 or len(y_lines) < 2:
        return {
            "ok": False,
            "reason": "Could not build enough construction lines inside the frame.",
            "points": [],
            "available": {
                "x_ticks": len(x_ticks_all),
                "y_ticks": len(y_ticks_all),
            },
        }

    points = []

    for x_index, x_line in enumerate(x_lines):
        for y_index, y_line in enumerate(y_lines):
            intersection = _line_intersection(
                line1_point=x_line["anchor_point"],
                line1_direction=x_line["direction"],
                line2_point=y_line["anchor_point"],
                line2_direction=y_line["direction"],
            )

            if intersection is None:
                continue

            if not _point_inside_frame(intersection, frame_geom):
                continue

            points.append(
                {
                    "id": f"cp{len(points) + 1}",
                    "pixel": {
                        "x": int(round(intersection[0])),
                        "y": int(round(intersection[1])),
                    },
                    "coord": {
                        "x": int(x_line["coord_value"]),
                        "y": int(y_line["coord_value"]),
                    },
                    "inside_frame": True,
                    "from_lines": {
                        "x_line_index": x_index,
                        "y_line_index": y_index,
                        "x_tick": {
                            "axis": x_line["axis"],
                            "coord_value": int(x_line["coord_value"]),
                            "tick_position": float(x_line["tick_position"]),
                        },
                        "y_tick": {
                            "axis": y_line["axis"],
                            "coord_value": int(y_line["coord_value"]),
                            "tick_position": float(y_line["tick_position"]),
                        },
                    },
                }
            )

    points = points[:max_points]
    ok = len(points) >= min_points

    return {
        "ok": ok,
        "reason": None if ok else "Could not create at least 3 inside-frame control points.",
        "points": points,
        "x_ticks_used": x_ticks,
        "y_ticks_used": y_ticks,
        "construction_lines": {
            "x_lines": [_serialize_line(line) for line in x_lines],
            "y_lines": [_serialize_line(line) for line in y_lines],
        },
        "available": {
            "x_ticks": len(x_ticks_all),
            "y_ticks": len(y_ticks_all),
        },
    }


def _draw_segment(image, segment, color, thickness=2):
    if segment is None:
        return

    p1 = segment[0]
    p2 = segment[1]

    p1 = (int(round(p1[0])), int(round(p1[1])))
    p2 = (int(round(p2[0])), int(round(p2[1])))

    cv2.line(
        image,
        p1,
        p2,
        color,
        thickness,
        cv2.LINE_AA,
    )


def _draw_cross(image, center, color=(0, 0, 255), size=22, thickness=5):
    x, y = center

    cv2.line(
        image,
        (x - size, y - size),
        (x + size, y + size),
        (0, 0, 0),
        thickness + 2,
        cv2.LINE_AA,
    )

    cv2.line(
        image,
        (x - size, y + size),
        (x + size, y - size),
        (0, 0, 0),
        thickness + 2,
        cv2.LINE_AA,
    )

    cv2.line(
        image,
        (x - size, y - size),
        (x + size, y + size),
        color,
        thickness,
        cv2.LINE_AA,
    )

    cv2.line(
        image,
        (x - size, y + size),
        (x + size, y - size),
        color,
        thickness,
        cv2.LINE_AA,
    )


def visualize_control_points(
    image,
    control_points_result,
    path,
    ticks=None,
    frame_points=None,
    show_labels=True,
):
    """
    Save image with:
      - detected frame
      - detected tick annotations
      - construction lines clipped to the frame
      - selected control points as big red crosses
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if ticks is not None and frame_points is not None:
        debug = visualize_ticks(
            image=image,
            ticks=ticks,
            frame_points=frame_points,
        )
    else:
        if image.ndim == 2:
            debug = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        else:
            debug = image.copy()

    construction_lines = control_points_result.get("construction_lines", {})

    for line_info in construction_lines.get("x_lines", []):
        segment = line_info.get("clipped_segment")

        if segment is None:
            continue

        segment = [
            np.array(segment[0], dtype=np.float64),
            np.array(segment[1], dtype=np.float64),
        ]

        _draw_segment(
            image=debug,
            segment=segment,
            color=(255, 0, 0),
            thickness=2,
        )

    for line_info in construction_lines.get("y_lines", []):
        segment = line_info.get("clipped_segment")

        if segment is None:
            continue

        segment = [
            np.array(segment[0], dtype=np.float64),
            np.array(segment[1], dtype=np.float64),
        ]

        _draw_segment(
            image=debug,
            segment=segment,
            color=(0, 0, 255),
            thickness=2,
        )

    for point in control_points_result.get("points", []):
        x = int(point["pixel"]["x"])
        y = int(point["pixel"]["y"])

        _draw_cross(
            image=debug,
            center=(x, y),
            color=(0, 0, 255),
            size=22,
            thickness=5,
        )

        if show_labels:
            label = f'{point["id"]}: ({point["coord"]["x"]}, {point["coord"]["y"]})'

            cv2.putText(
                debug,
                label,
                (x + 15, y - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 0),
                3,
                cv2.LINE_AA,
            )

            cv2.putText(
                debug,
                label,
                (x + 15, y - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

    cv2.imwrite(str(path), debug)
    return str(path)