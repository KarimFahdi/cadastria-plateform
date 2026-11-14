"""Refine a georeferencing with the grid crosses printed on the plan.

Cadastral plans print a small "+" at every grid node inside the frame. Once
the graduations give a first calibration, the position of each node on the
page is predicted, the cross printed near it is looked for, and the crosses
found (exact ground coordinates, measured pixel positions) become control
points for a least-squares fit. This absorbs paper and scan distortion that
the four frame corners cannot describe.

The crosses also give an independent accuracy check: each one is left out in
turn, the model is fitted on the others, and the distance between the cross
and where the model puts it is measured (leave-one-out). The refined model is
kept only when that check beats the graduation-based calibration.
"""

from __future__ import annotations

import cv2
import numpy as np

from cadastria.georef_axes import GeorefModel, PolynomialModel

SEARCH_SHARE = 0.12      # search radius around a node, as a share of the grid step
MIN_RADIUS = 40          # px
MAX_RADIUS = 260         # px
INK_LEVEL = 140          # gray level below which a pixel is ink
MIN_CROSSES = 4
TIE_SHARE = 0.10         # a richer model must be this much better to be preferred


# ---------------------------------------------------------------------------
# Finding the crosses
# ---------------------------------------------------------------------------

def grid_step(solution: dict, ticks: list) -> float | None:
    """Grid spacing in metres, from the label values used on the two axes."""
    by_id = {tick["id"]: tick for tick in ticks}
    steps = []
    for axis in ("x", "y"):
        values = sorted({by_id[i]["value"] for i in solution["axes"][axis]["used"] if i in by_id})
        if len(values) >= 2:
            steps.append(float(np.min(np.diff(values))))
    return min(steps) if steps else None


def _cross_candidates(gray: np.ndarray, c: float, r: float, radius: int) -> list:
    """Shapes looking like a "+" around (c, r): [(x, y, size)] in page pixels."""
    x0, y0 = int(round(c)) - radius, int(round(r)) - radius
    if x0 < 0 or y0 < 0:
        return []
    crop = gray[y0:y0 + 2 * radius + 1, x0:x0 + 2 * radius + 1]
    if crop.shape != (2 * radius + 1, 2 * radius + 1):
        return []

    ink = (crop < INK_LEVEL).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)

    found = []
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        # Roughly square, sparse (two thin strokes)...
        if not (12 <= w <= 260 and 12 <= h <= 260 and 0.7 <= w / h <= 1.43 and area <= 0.4 * w * h):
            continue
        shape = labels[y:y + h, x:x + w] == i
        rows, cols = shape.sum(axis=1), shape.sum(axis=0)
        # ... with one stroke across the full width and one across the full height ...
        if rows.max() < 0.75 * w or cols.max() < 0.75 * h:
            continue
        arm_row = float(np.flatnonzero(rows >= 0.75 * rows.max()).mean())
        arm_col = float(np.flatnonzero(cols >= 0.75 * cols.max()).mean())
        # ... crossing near their middles (a "+", not a "T", "L" or letter).
        if abs(arm_row - h / 2) > 0.15 * h or abs(arm_col - w / 2) > 0.15 * w:
            continue
        found.append((x0 + x + arm_col, y0 + y + arm_row, float(max(w, h))))
    return found


def find_crosses(gray: np.ndarray, pixel_to_world, frame_points, step: float) -> list:
    """
    Look for the printed cross near each grid node inside the frame.

    Returns [{"X", "Y", "x", "y", "size", "px", "py"}]: ground coordinates of
    the node, measured cross centre, cross size, and predicted position.
    """
    model = GeorefModel(pixel_to_world)
    metres_per_pixel = float(np.mean(model.metres_per_pixel(np.mean(frame_points, axis=0))))
    radius = int(np.clip(SEARCH_SHARE * step / metres_per_pixel, MIN_RADIUS, MAX_RADIUS))

    frame = np.asarray(frame_points, dtype=np.float32).reshape(-1, 1, 2)
    corners = model.to_world(frame_points)
    xs = np.arange(np.ceil(corners[:, 0].min() / step) * step, corners[:, 0].max(), step)
    ys = np.arange(np.ceil(corners[:, 1].min() / step) * step, corners[:, 1].max(), step)

    found = []
    for X in xs:
        for Y in ys:
            c, r = model.to_pixel([[X, Y]])[0]
            # Nodes next to the frame line hold graduations, not crosses.
            if cv2.pointPolygonTest(frame, (float(c), float(r)), True) < 0.5 * radius:
                continue
            candidates = _cross_candidates(gray, c, r, radius)
            if not candidates:
                continue
            x, y, size = min(candidates, key=lambda t: np.hypot(t[0] - c, t[1] - r))
            found.append({"X": float(X), "Y": float(Y), "x": float(x), "y": float(y),
                          "size": size, "px": float(c), "py": float(r)})

    if not found:
        return []

    # All crosses of a plan are drawn the same size.
    median = float(np.median([f["size"] for f in found]))
    return [f for f in found if 0.6 * median <= f["size"] <= 1.6 * median]


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------

def _affine_matrix(pixels: np.ndarray, world: np.ndarray) -> np.ndarray:
    design = np.column_stack([pixels, np.ones(len(pixels))])
    coef, *_ = np.linalg.lstsq(design, world, rcond=None)
    return np.vstack([coef.T, [0.0, 0.0, 1.0]])


def _affine(pixels: np.ndarray, world: np.ndarray) -> GeorefModel:
    return GeorefModel(_affine_matrix(pixels, world))


def _homography(pixels: np.ndarray, world: np.ndarray) -> GeorefModel:
    # Least squares on all points (method 0); OpenCV normalises the data.
    matrix, _ = cv2.findHomography(pixels.astype(np.float64), world.astype(np.float64), 0)
    if matrix is None:
        raise np.linalg.LinAlgError("homography")
    return GeorefModel(matrix / matrix[2, 2])


def _poly2(pixels: np.ndarray, world: np.ndarray) -> PolynomialModel:
    return PolynomialModel.fit(pixels, world)


def _enough_levels(world: np.ndarray, levels: int) -> bool:
    return len(np.unique(world[:, 0])) >= levels and len(np.unique(world[:, 1])) >= levels


# From the simplest to the richest. name: (fit, crosses needed to compare it,
# distinct easting and northing values needed). A second-order model needs
# three grid lines each way and a few spare points to be trusted.
MODELS = {
    "affine": (_affine, 4, 2),
    "homography": (_homography, 6, 2),
    "poly2": (_poly2, 8, 3),
}


def _apply(model, pixels: np.ndarray) -> np.ndarray:
    return model.to_world(pixels)


def _drop_outliers(pixels: np.ndarray, world: np.ndarray, metres_per_pixel: float) -> np.ndarray:
    """
    Remove crosses that do not fit with the others (a letter or symbol taken
    for a cross): worst residual of an affine fit, one at a time.
    """
    keep = np.ones(len(pixels), dtype=bool)
    while keep.sum() > MIN_CROSSES:
        model = _affine(pixels[keep], world[keep])
        residual = np.linalg.norm(_apply(model, pixels) - world, axis=1) / metres_per_pixel
        residual[~keep] = 0.0
        worst = int(np.argmax(residual))
        if residual[worst] > max(4.0 * float(np.median(residual[keep])), 8.0):
            keep[worst] = False
        else:
            break
    return keep


def _leave_one_out(fit, pixels: np.ndarray, world: np.ndarray) -> np.ndarray:
    errors = []
    for i in range(len(pixels)):
        others = np.arange(len(pixels)) != i
        model = fit(pixels[others], world[others])
        errors.append(float(np.linalg.norm(_apply(model, pixels[i:i + 1])[0] - world[i])))
    return np.asarray(errors)


def _stats_cm(errors_m: np.ndarray) -> dict:
    cm = np.asarray(errors_m) * 100
    return {"median_cm": round(float(np.median(cm)), 1), "max_cm": round(float(cm.max()), 1)}


def refine_with_crosses(gray: np.ndarray, solution: dict, ticks: list, frame_points) -> dict:
    """
    Try to improve a graduation-based solution with the printed crosses.

    Returns a JSON-serialisable report:
      found      : crosses found (before removing outliers)
      used       : True when the cross-based model replaces the solution
      check      : accuracy of the graduation-based model on the crosses
      model, loo : chosen model and its leave-one-out accuracy, when used
      points     : the crosses kept, when used
      pixel_to_world : refined matrix (for "poly2", the affine fit on the same
                   crosses, kept as a plain-matrix approximation)
      poly       : the second-order model, when that is the one chosen
    """
    report = {"found": 0, "used": False, "reason": None}

    step = grid_step(solution, ticks)
    if not step:
        report["reason"] = "no_grid_step"
        return report

    crosses = find_crosses(gray, solution["pixel_to_world"], frame_points, step)
    report["found"] = len(crosses)
    if not crosses:
        report["reason"] = "no_crosses"
        return report

    pixels = np.array([[c["x"], c["y"]] for c in crosses], dtype=np.float64)
    world = np.array([[c["X"], c["Y"]] for c in crosses], dtype=np.float64)
    metres_per_pixel = float(np.mean(GeorefModel(solution["pixel_to_world"]).metres_per_pixel(pixels.mean(axis=0))))

    keep = _drop_outliers(pixels, world, metres_per_pixel)
    pixels, world = pixels[keep], world[keep]
    report["excluded"] = int((~keep).sum())

    # Accuracy of the graduation-based calibration on the crosses it did not
    # use: worth showing even when there are too few crosses to refine.
    baseline = np.linalg.norm(_apply(GeorefModel(solution["pixel_to_world"]), pixels) - world, axis=1)
    report["check"] = {"crosses": int(len(pixels)), **_stats_cm(baseline)}

    if len(pixels) < MIN_CROSSES:
        report["reason"] = "not_enough_crosses"
        return report

    if len(np.unique(world[:, 0])) < 2 or len(np.unique(world[:, 1])) < 2:
        report["reason"] = "crosses_on_one_line"
        return report

    # Richer models must earn their place: each is kept over the simpler
    # best only when clearly better on crosses it was not fitted on.
    best = None
    for name, (fit, compare, levels) in MODELS.items():
        if len(pixels) < compare or not _enough_levels(world, levels):
            continue
        try:
            errors = _leave_one_out(fit, pixels, world)
        except (np.linalg.LinAlgError, cv2.error):
            continue
        score = float(np.median(errors))
        if best is None or score < (1 - TIE_SHARE) * best[1]:
            best = (name, score, errors)

    if best is None:
        report["reason"] = "not_enough_crosses"
        return report

    name, score, errors = best
    if score >= float(np.median(baseline)):
        report["reason"] = "no_improvement"
        report["loo"] = {"model": name, **_stats_cm(errors)}
        return report

    model = MODELS[name][0](pixels, world)
    if isinstance(model, PolynomialModel):
        report["poly"] = model.as_dict()
        matrix = _affine_matrix(pixels, world)
    else:
        matrix = model.matrix

    report.update(
        used=True,
        model=name,
        loo=_stats_cm(errors),
        pixel_to_world=[list(map(float, row)) for row in matrix],
        points=[
            {"x": round(float(px), 2), "y": round(float(py), 2), "X": float(gx), "Y": float(gy)}
            for (px, py), (gx, gy) in zip(pixels, world)
        ],
    )
    return report


def model_from_report(report: dict):
    """The model a cross report chose: polynomial or plain matrix."""
    if report.get("poly"):
        return PolynomialModel.from_dict(report["poly"])
    return GeorefModel(report["pixel_to_world"])
