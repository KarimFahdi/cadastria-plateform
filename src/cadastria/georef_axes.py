"""Georeferencing from labelled frame graduations, one axis at a time.

Model
-----
The printed frame is a rectangle aligned with the coordinate grid. A homography
maps its four detected corners onto the unit square: pixel (x, y) -> (u, v),
with u running left to right and v top to bottom. Easting then depends only on
u and northing only on v:

    X = ax * u + bx          Y = ay * v + by

Every labelled graduation on the bottom/top edge is one observation of X at a
known u; every one on the left/right edge is one observation of Y at a known v.
Each axis is a straight-line fit through all of its graduations, so a misread
label shows up as a residual instead of silently bending the result.

Pixel -> world is therefore a single 3x3 homography ``G = A @ H``. It absorbs
the rotation, shear and slight keystone of a scan, which a plain affine cannot.

The module also solves the fallback case where the user clicks points and types
their coordinates (``solve_from_points``).
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

X_AXES = ("bottom", "top")
Y_AXES = ("left", "right")

MIN_TICK_GAP_PX = 20.0
MAX_FRAME_SKEW_DEG = 0.6


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def order_frame(frame_points) -> np.ndarray:
    """Return the 4 frame corners as TL, TR, BR, BL (float64, shape (4, 2))."""
    pts = np.asarray(frame_points, dtype=np.float64).reshape(-1, 2)
    if pts.shape != (4, 2):
        raise ValueError("frame_points must contain exactly 4 points.")

    sums = pts[:, 0] + pts[:, 1]
    diffs = pts[:, 0] - pts[:, 1]

    return np.array(
        [
            pts[np.argmin(sums)],   # top-left
            pts[np.argmax(diffs)],  # top-right
            pts[np.argmax(sums)],   # bottom-right
            pts[np.argmin(diffs)],  # bottom-left
        ],
        dtype=np.float64,
    )


def homography_from_4_points(src, dst) -> np.ndarray:
    """Exact homography mapping 4 source points onto 4 destination points."""
    src = np.asarray(src, dtype=np.float64).reshape(4, 2)
    dst = np.asarray(dst, dtype=np.float64).reshape(4, 2)

    rows = []
    rhs = []
    for (x, y), (u, v) in zip(src, dst):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        rhs.append(u)
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        rhs.append(v)

    h = np.linalg.solve(np.array(rows, dtype=np.float64), np.array(rhs, dtype=np.float64))
    return np.append(h, 1.0).reshape(3, 3)


def apply_homography(matrix, points) -> np.ndarray:
    """Apply a 3x3 homography to (N, 2) points."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    homogeneous = np.column_stack([pts, np.ones(len(pts))]) @ np.asarray(matrix, dtype=np.float64).T
    return homogeneous[:, :2] / homogeneous[:, 2:3]


def frame_to_unit_square(frame_points) -> np.ndarray:
    """Homography sending the frame corners TL, TR, BR, BL to the unit square."""
    return homography_from_4_points(
        order_frame(frame_points),
        [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
    )


def frame_edge_lengths(frame_points) -> tuple[float, float]:
    """Mean pixel length of the horizontal and of the vertical frame edges."""
    tl, tr, br, bl = order_frame(frame_points)
    horizontal = 0.5 * (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl))
    vertical = 0.5 * (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr))
    return float(horizontal), float(vertical)


def frame_skew_degrees(frame_points) -> float:
    """Largest angle between two opposite sides of the frame, in degrees."""
    tl, tr, br, bl = order_frame(frame_points)

    def angle(a, b):
        return float(np.degrees(np.arctan2(b[1] - a[1], b[0] - a[0])))

    horizontal = abs(angle(tl, tr) - angle(bl, br))
    vertical = abs(angle(tl, bl) - angle(tr, br))
    return max(horizontal, vertical)


class PolynomialModel:
    """
    Second-order polynomial pixel <-> world mapping.

    Follows a gently bent sheet (paper or scan distortion), which a single
    homography cannot. The two directions are fitted separately on the same
    control points, each on coordinates centred and scaled for stability.
    """

    def __init__(self, forward: dict, inverse: dict):
        self.forward = forward
        self.inverse = inverse

    @staticmethod
    def _design(points, part: dict) -> np.ndarray:
        pts = (np.asarray(points, dtype=np.float64).reshape(-1, 2) - part["centre"]) / part["scale"]
        u, v = pts[:, 0], pts[:, 1]
        return np.column_stack([np.ones(len(pts)), u, v, u * u, u * v, v * v])

    @classmethod
    def _fit_one(cls, src: np.ndarray, dst: np.ndarray) -> dict:
        part = {"centre": src.mean(axis=0).tolist(), "scale": (src.std(axis=0) + 1e-9).tolist()}
        coef, *_ = np.linalg.lstsq(cls._design(src, part), dst, rcond=None)
        part["coef"] = coef.tolist()
        return part

    @classmethod
    def fit(cls, pixels, world) -> "PolynomialModel":
        pixels = np.asarray(pixels, dtype=np.float64)
        world = np.asarray(world, dtype=np.float64)
        return cls(cls._fit_one(pixels, world), cls._fit_one(world, pixels))

    def to_world(self, points) -> np.ndarray:
        return self._design(points, self.forward) @ np.asarray(self.forward["coef"])

    def to_pixel(self, points) -> np.ndarray:
        return self._design(points, self.inverse) @ np.asarray(self.inverse["coef"])

    def metres_per_pixel(self, at) -> tuple[float, float]:
        at = np.asarray(at, dtype=np.float64).reshape(1, 2)
        base, dx, dy = self.to_world(np.vstack([at, at + [1.0, 0.0], at + [0.0, 1.0]]))
        return float(np.linalg.norm(dx - base)), float(np.linalg.norm(dy - base))

    def as_dict(self) -> dict:
        return {"forward": self.forward, "inverse": self.inverse}

    @classmethod
    def from_dict(cls, data: dict) -> "PolynomialModel":
        return cls(data["forward"], data["inverse"])


class GeorefModel:
    """Pixel <-> world mapping held as one homography."""

    def __init__(self, pixel_to_world):
        self.matrix = np.asarray(pixel_to_world, dtype=np.float64).reshape(3, 3)
        self.inverse = np.linalg.inv(self.matrix)

    def to_world(self, points) -> np.ndarray:
        return apply_homography(self.matrix, points)

    def to_pixel(self, points) -> np.ndarray:
        return apply_homography(self.inverse, points)

    def metres_per_pixel(self, at) -> tuple[float, float]:
        """Local ground size of one pixel step in x and in y around ``at``."""
        at = np.asarray(at, dtype=np.float64).reshape(1, 2)
        base, dx, dy = self.to_world(np.vstack([at, at + [1.0, 0.0], at + [0.0, 1.0]]))
        return float(np.linalg.norm(dx - base)), float(np.linalg.norm(dy - base))


# ---------------------------------------------------------------------------
# One axis: straight line through the graduations, with a consensus step
# ---------------------------------------------------------------------------

def _line(t, v):
    design = np.column_stack([t, np.ones(len(t))])
    (slope, intercept), *_ = np.linalg.lstsq(design, v, rcond=None)
    return float(slope), float(intercept)


def _fit_axis(ticks, coords, unit_px, tol_px, sign, expected_abs_slope=None):
    """
    Fit value = slope * coord + intercept over one axis.

    ticks  : list of dicts with at least "id" and "value"
    coords : unit-square coordinate (u or v) of each tick
    unit_px: pixel length of one unit of coord (frame edge length)
    sign   : expected sign of the slope (+1 easting grows to the right,
             -1 northing shrinks downwards); lines going the other way are
             only kept when nothing else is available

    Residuals are reported in metres and in pixels along the edge. With three
    or more graduations the line supported by the most of them wins and the
    others are excluded; ``ambiguous`` is set when that choice cannot be made
    from this axis alone (for instance three graduations, one inconsistent).
    """
    n = len(ticks)
    t = np.asarray(coords, dtype=np.float64)
    v = np.array([float(tick["value"]) for tick in ticks], dtype=np.float64)

    result = {
        "n": n,
        "ok": False,
        "source": "fit",
        "slope": None,
        "intercept": None,
        "used": [],
        "excluded": [],
        "ambiguous": False,
        "residuals": {},
    }

    if n < 2:
        return result

    candidates = []
    for i, j in combinations(range(n), 2):
        if abs(t[j] - t[i]) * unit_px < MIN_TICK_GAP_PX or v[i] == v[j]:
            continue

        slope = (v[j] - v[i]) / (t[j] - t[i])
        intercept = v[i] - slope * t[i]
        residual_px = np.abs(slope * t + intercept - v) / abs(slope) * unit_px
        inliers = residual_px <= tol_px

        mismatch = 0.0
        if expected_abs_slope:
            mismatch = abs(abs(slope) - expected_abs_slope) / expected_abs_slope

        wrong_way = 0 if slope * sign > 0 else 1
        candidates.append(
            (wrong_way, -int(inliers.sum()), round(mismatch, 4), float(residual_px[inliers].sum()), inliers)
        )

    if not candidates:
        return result

    candidates.sort(key=lambda item: item[:4])
    best_way = candidates[0][0]
    best_count = -candidates[0][1]
    inliers = candidates[0][4]

    # Three graduations with one off: several pairs fit perfectly, so this
    # axis alone cannot tell which label is wrong.
    tied = [c for c in candidates if c[0] == best_way and -c[1] == best_count]
    if best_count < n and best_count == 2 and len(tied) > 1 and not expected_abs_slope:
        result["ambiguous"] = True

    slope, intercept = _line(t[inliers], v[inliers])
    residual_m = slope * t + intercept - v
    residual_px = np.abs(residual_m) / abs(slope) * unit_px

    result.update(
        ok=True,
        slope=slope,
        intercept=intercept,
        used=[ticks[k]["id"] for k in range(n) if inliers[k]],
        excluded=[ticks[k]["id"] for k in range(n) if not inliers[k]],
        residuals={
            ticks[k]["id"]: {"m": round(float(residual_m[k]), 3), "px": round(float(residual_px[k]), 1)}
            for k in range(n)
        },
    )
    return result


def _fit_from_scale(ticks, coords, slope):
    """Single graduation on this axis: take the scale from the other axis."""
    value = float(ticks[0]["value"])
    intercept = value - slope * float(coords[0])
    return {
        "n": len(ticks),
        "ok": True,
        "source": "scale_from_other_axis",
        "slope": float(slope),
        "intercept": float(intercept),
        "used": [ticks[0]["id"]],
        "excluded": [tick["id"] for tick in ticks[1:]],
        "ambiguous": False,
        "residuals": {ticks[0]["id"]: {"m": 0.0, "px": 0.0}},
    }


# ---------------------------------------------------------------------------
# Public: solve from graduations
# ---------------------------------------------------------------------------

def solve_from_ticks(frame_points, ticks, tol_px=None, max_scale_mismatch=0.02):
    """
    Build the pixel -> world mapping from labelled graduations.

    frame_points : 4 frame corners (any order)
    ticks        : iterable of dicts {"id", "axis", "x", "y", "value"}; ticks
                   whose value is None are ignored.

    Returns a JSON-serialisable dict. ``ok`` tells whether a mapping could be
    built; ``warnings`` lists what a human should look at.
    """
    frame = order_frame(frame_points)
    to_unit = frame_to_unit_square(frame)
    edge_h, edge_v = frame_edge_lengths(frame)

    if tol_px is None:
        tol_px = max(6.0, 0.001 * max(edge_h, edge_v))

    labelled = [dict(t) for t in ticks if t.get("value") is not None]
    x_ticks = [t for t in labelled if t["axis"] in X_AXES]
    y_ticks = [t for t in labelled if t["axis"] in Y_AXES]

    def unit_coords(items, index):
        if not items:
            return np.zeros(0)
        return apply_homography(to_unit, [[t["x"], t["y"]] for t in items])[:, index]

    u = unit_coords(x_ticks, 0)
    v = unit_coords(y_ticks, 1)

    fit_x = _fit_axis(x_ticks, u, edge_h, tol_px, +1)
    fit_y = _fit_axis(y_ticks, v, edge_v, tol_px, -1)

    # An ambiguous axis is settled with the scale of the other one.
    if fit_x["ambiguous"] and fit_y["ok"] and not fit_y["ambiguous"]:
        fit_x = _fit_axis(x_ticks, u, edge_h, tol_px, +1, abs(fit_y["slope"]) / edge_v * edge_h)
    if fit_y["ambiguous"] and fit_x["ok"] and not fit_x["ambiguous"]:
        fit_y = _fit_axis(y_ticks, v, edge_v, tol_px, -1, abs(fit_x["slope"]) / edge_h * edge_v)

    # One graduation only on an axis: same ground size per pixel as the other
    # axis, easting growing to the right and northing growing upwards.
    if not fit_x["ok"] and fit_y["ok"] and len(x_ticks) >= 1:
        fit_x = _fit_from_scale(x_ticks, u, abs(fit_y["slope"]) / edge_v * edge_h)
    if not fit_y["ok"] and fit_x["ok"] and len(y_ticks) >= 1:
        fit_y = _fit_from_scale(y_ticks, v, -abs(fit_x["slope"]) / edge_h * edge_v)

    solution = {
        "ok": False,
        "reason": None,
        "mode": "ticks",
        "axes": {"x": fit_x, "y": fit_y},
        "tolerance_px": round(float(tol_px), 1),
        "warnings": [],
        "pixel_to_world": None,
    }

    if not (fit_x["ok"] and fit_y["ok"]):
        solution["reason"] = "not_enough_ticks"
        solution["available"] = {"x": len(x_ticks), "y": len(y_ticks)}
        return solution

    ax, bx = fit_x["slope"], fit_x["intercept"]
    ay, by = fit_y["slope"], fit_y["intercept"]

    if ax <= 0 or ay >= 0:
        solution["reason"] = "axis_direction"
        solution["warnings"].append(
            {
                "code": "axis_direction",
                "x_increases_right": bool(ax > 0),
                "y_increases_up": bool(ay < 0),
            }
        )
        return solution

    world_from_unit = np.array([[ax, 0.0, bx], [0.0, ay, by], [0.0, 0.0, 1.0]])
    pixel_to_world = world_from_unit @ to_unit

    metres_x = ax / edge_h
    metres_y = -ay / edge_v
    mean_metres = 0.5 * (metres_x + metres_y)
    mismatch = abs(metres_x - metres_y) / mean_metres

    tl, tr, br, bl = frame
    across = (tr - tl) + (br - bl)
    rotation = float(np.degrees(np.arctan2(across[1], across[0])))

    warnings = solution["warnings"]

    # A printed frame is a rectangle: after scanning, opposite sides stay
    # parallel to a fraction of a degree. More than that usually means one
    # side was snapped onto something else (a parcel boundary, a text line).
    skew = frame_skew_degrees(frame)
    if skew > MAX_FRAME_SKEW_DEG:
        warnings.append({"code": "frame_shape", "degrees": round(skew, 2)})

    both_fitted = fit_x["source"] == "fit" and fit_y["source"] == "fit"
    if both_fitted and mismatch > max_scale_mismatch:
        warnings.append({"code": "scale_mismatch", "percent": round(100 * mismatch, 2)})

    for name, fit in (("x", fit_x), ("y", fit_y)):
        if fit["source"] == "scale_from_other_axis":
            warnings.append({"code": "single_tick", "axis": name})
        if fit["excluded"]:
            warnings.append({"code": "excluded_ticks", "axis": name, "ids": fit["excluded"]})
        if fit["ambiguous"]:
            warnings.append({"code": "ambiguous_axis", "axis": name})
        if fit["source"] == "fit" and len(fit["used"]) == 2:
            warnings.append({"code": "unchecked_axis", "axis": name})

    solution.update(
        ok=True,
        pixel_to_world=pixel_to_world.tolist(),
        metres_per_pixel={
            "x": round(float(metres_x), 6),
            "y": round(float(metres_y), 6),
            "mean": round(float(mean_metres), 6),
        },
        scale_mismatch_percent=round(100 * float(mismatch), 2),
        rotation_deg=round(rotation, 3),
    )
    return solution


# ---------------------------------------------------------------------------
# Public: solve from clicked points
# ---------------------------------------------------------------------------

def solve_from_points(points):
    """
    Build the mapping from points clicked on the plan.

    points : iterable of dicts {"x", "y", "X", "Y"} (pixel and ground coords).

    Two or three points give a similarity (one scale, one rotation, north up
    and east to the right). Four or more give an affine fit.
    """
    pts = [p for p in points if all(p.get(k) is not None for k in ("x", "y", "X", "Y"))]
    n = len(pts)

    solution = {
        "ok": False,
        "reason": None,
        "mode": "points",
        "warnings": [],
        "pixel_to_world": None,
        "n_points": n,
    }

    if n < 2:
        solution["reason"] = "not_enough_points"
        return solution

    pixel = np.array([[p["x"], p["y"]] for p in pts], dtype=np.float64)
    world = np.array([[p["X"], p["Y"]] for p in pts], dtype=np.float64)

    if np.linalg.norm(pixel.max(axis=0) - pixel.min(axis=0)) < MIN_TICK_GAP_PX:
        solution["reason"] = "points_too_close"
        return solution

    centred = pixel - pixel.mean(axis=0)
    collinear = np.linalg.matrix_rank(centred, tol=1.0) < 2
    use_affine = n >= 4 and not collinear

    col, row = pixel[:, 0], pixel[:, 1]

    if use_affine:
        design = np.column_stack([col, row, np.ones(n)])
        cx, *_ = np.linalg.lstsq(design, world[:, 0], rcond=None)
        cy, *_ = np.linalg.lstsq(design, world[:, 1], rcond=None)
        matrix = np.array([[cx[0], cx[1], cx[2]], [cy[0], cy[1], cy[2]], [0.0, 0.0, 1.0]])
        solution["transform"] = "affine"
    else:
        # X = p*col + q*row + tx ;  Y = q*col - p*row + ty
        zeros, ones = np.zeros(n), np.ones(n)
        design = np.vstack(
            [
                np.column_stack([col, row, ones, zeros]),
                np.column_stack([-row, col, zeros, ones]),
            ]
        )
        target = np.concatenate([world[:, 0], world[:, 1]])
        (p, q, tx, ty), *_ = np.linalg.lstsq(design, target, rcond=None)
        matrix = np.array([[p, q, tx], [q, -p, ty], [0.0, 0.0, 1.0]])
        solution["transform"] = "similarity"

    model = GeorefModel(matrix)
    metres_x, metres_y = model.metres_per_pixel(pixel.mean(axis=0))

    if not (metres_x > 0 and metres_y > 0) or matrix[0, 0] <= 0 or matrix[1, 1] >= 0:
        solution["reason"] = "axis_direction"
        solution["warnings"].append({"code": "axis_direction"})
        return solution

    mean_metres = 0.5 * (metres_x + metres_y)
    fitted = model.to_world(pixel)
    residual_m = np.linalg.norm(fitted - world, axis=1)

    solution.update(
        ok=True,
        pixel_to_world=matrix.tolist(),
        metres_per_pixel={
            "x": round(metres_x, 6),
            "y": round(metres_y, 6),
            "mean": round(mean_metres, 6),
        },
        scale_mismatch_percent=round(100 * abs(metres_x - metres_y) / mean_metres, 2),
        # Same convention as the graduation mode: angle of the page's "east"
        # direction in image coordinates (positive = tilting down to the right).
        rotation_deg=round(float(np.degrees(np.arctan2(matrix[1, 0], -matrix[1, 1]))), 3),
        residuals=[
            {"m": round(float(r), 3), "px": round(float(r / mean_metres), 1)} for r in residual_m
        ],
    )

    if n == 2:
        solution["warnings"].append({"code": "unchecked_points"})
    elif float(residual_m.max()) / mean_metres > 8.0:
        solution["warnings"].append(
            {"code": "point_residual", "max_m": round(float(residual_m.max()), 2)}
        )

    return solution


# ---------------------------------------------------------------------------
# Control points for export
# ---------------------------------------------------------------------------

def _spread(values, limit):
    values = sorted(set(values))
    if len(values) <= limit:
        return values
    picks = np.linspace(0, len(values) - 1, limit).round().astype(int)
    return [values[i] for i in sorted(set(picks))]


def control_points_from_solution(solution, ticks=None, points=None, per_axis=4):
    """
    Control points in the shape produced by ``select_control_points`` so the
    existing GeoJSON export can be reused.

    Graduation mode: grid crossings of the easting and northing values that
    were used. Point mode: the clicked points themselves.
    """
    if not solution.get("ok"):
        return {"ok": False, "reason": solution.get("reason"), "points": []}

    model = GeorefModel(solution["pixel_to_world"])
    output = []

    if solution["mode"] == "points":
        for point in points or []:
            output.append(
                {
                    "id": f"cp{len(output) + 1}",
                    "pixel": {"x": float(point["x"]), "y": float(point["y"])},
                    "coord": {"x": float(point["X"]), "y": float(point["Y"])},
                }
            )
        return {"ok": len(output) >= 2, "reason": None, "points": output}

    by_id = {t["id"]: t for t in (ticks or [])}
    axes = solution["axes"]
    eastings = [float(by_id[i]["value"]) for i in axes["x"]["used"] if i in by_id]
    northings = [float(by_id[i]["value"]) for i in axes["y"]["used"] if i in by_id]

    # A lone graduation on one axis: add a second line one grid step away so
    # the exported points are not all on one line.
    def widen(values, other):
        if len(set(values)) >= 2 or not values:
            return values
        step = abs(other[1] - other[0]) if len(set(other)) >= 2 else 100.0
        return values + [values[0] + step]

    eastings = widen(eastings, sorted(set(northings)))
    northings = widen(northings, sorted(set(eastings)))

    for x in _spread(eastings, per_axis):
        for y in _spread(northings, per_axis):
            col, row = model.to_pixel([[x, y]])[0]
            output.append(
                {
                    "id": f"cp{len(output) + 1}",
                    "pixel": {"x": round(float(col), 2), "y": round(float(row), 2)},
                    "coord": {"x": x, "y": y},
                }
            )

    return {"ok": len(output) >= 3, "reason": None, "points": output}
