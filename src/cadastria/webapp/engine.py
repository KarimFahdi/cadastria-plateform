"""The two steps behind the web platform.

``analyze_plan``      : page -> frame, graduations and the numbers read on them.
``georeference_plan`` : graduations (or clicked points) -> GeoTIFF, control
                        points and a web-map overlay.

Both return plain dicts that can be sent to the browser as JSON.
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from cadastria.detection.frame_detector import FrameDetectionResult, detect_frame
from cadastria.detection.frame_refine import refine_frame
from cadastria.detection.tick_detector import detect_axis_ticks
from cadastria.export import build_gcp_geojson, save_geojson
from cadastria.georef_crosses import model_from_report, refine_with_crosses
from cadastria.places import ZoneVote, zone_from_position
from cadastria.georef_axes import (
    GeorefModel,
    X_AXES,
    control_points_from_solution,
    order_frame,
    solve_from_points,
    solve_from_ticks,
)
from cadastria.georef_export import (
    DEFAULT_EPSG,
    ZONES,
    read_image,
    rectify,
    to_latlon,
    write_geotiff,
    write_image,
    write_web_overlay,
)
from cadastria.io_utils import load_image
from cadastria.ocr.paddle_reader import axis_geometry, label_strip
from cadastria.preprocessing import preprocess_image
from cadastria.runners.tick_runner import filter_ticks_before_ocr

PREVIEW_SIDE = 2000
CONTENT_FILL_LIMIT = 0.75   # below this share of the page, the frame is searched on the drawing only
CONTENT_MARGIN = 0.04       # margin kept around the drawing, as a share of its size
OVERLAY_SIDE = 2400
STRIP_SCALE = 0.6
AXIS_ORDER = ("bottom", "top", "left", "right")


def _noop(_stage: str) -> None:
    return None


def load_page(source_path, dpi: int = 300) -> np.ndarray:
    """Page as a BGR image: first page of a PDF, or the image file itself."""
    source_path = Path(source_path)
    if source_path.suffix.lower() == ".pdf":
        return load_image(str(source_path), None, dpi=dpi)
    return read_image(source_path)


def content_box(binary: np.ndarray, min_ink: float = 0.0005):
    """
    Part of the page that holds the drawing, as (x0, y0, x1, y1), and the
    share of the page it covers.

    Some PDFs place the scanned sheet on a larger blank page. Rows and
    columns with almost no ink (less than ``min_ink`` of their pixels) are
    treated as empty paper.
    """
    ink = binary < 128
    height, width = ink.shape
    rows = np.flatnonzero(ink.mean(axis=1) > min_ink)
    cols = np.flatnonzero(ink.mean(axis=0) > min_ink)

    if len(rows) == 0 or len(cols) == 0:
        return (0, 0, width, height), 1.0

    x0, x1 = int(cols[0]), int(cols[-1]) + 1
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    fill = (x1 - x0) * (y1 - y0) / float(width * height)

    mx = int(CONTENT_MARGIN * (x1 - x0))
    my = int(CONTENT_MARGIN * (y1 - y0))
    box = (max(0, x0 - mx), max(0, y0 - my), min(width, x1 + mx), min(height, y1 + my))
    return box, fill


def find_frame(binary: np.ndarray, snap: bool = True) -> FrameDetectionResult:
    """
    Detect the plan's frame.

    The frame detector judges a candidate by its size relative to the image,
    so on a page where the drawing fills only part of the sheet it rejects
    the real frame and settles for a looser rectangle. In that case the
    search runs on the drawing alone and the result is moved back to page
    coordinates. Pages filled by the drawing are searched as before.

    snap : re-fit each side on the printed frame line (see frame_refine),
           which fixes the corners of slightly rotated scans.
    """
    (x0, y0, x1, y1), fill = content_box(binary)
    frame = None

    if fill < CONTENT_FILL_LIMIT:
        found = detect_frame(np.ascontiguousarray(binary[y0:y1, x0:x1]), debug=False)
        if found.found:
            bx, by, bw, bh = found.bounding_box
            frame = FrameDetectionResult(
                found=True,
                points=[[float(x) + x0, float(y) + y0] for x, y in found.points],
                bounding_box=(bx + x0, by + y0, bw, bh),
                confidence=found.confidence,
                method=f"{found.method}_content",
            )

    if frame is None:
        frame = detect_frame(binary, debug=False)

    if not (snap and frame.found):
        return frame

    points, moved = refine_frame(binary, frame.points)
    if not moved:
        return frame

    xs = [x for x, _y in points]
    ys = [y for _x, y in points]
    return FrameDetectionResult(
        found=True,
        points=points,
        bounding_box=(int(min(xs)), int(min(ys)), int(max(xs) - min(xs)), int(max(ys) - min(ys))),
        confidence=frame.confidence,
        method=f"{frame.method}_snapped{moved}",
    )


def safe_stem(name: str) -> str:
    """
    File stem reduced to plain ASCII letters, digits, "-" and "_".

    Output file names end up in HTTP headers and on disk, where accented or
    Arabic characters cause trouble, so anything else becomes "_".
    """
    stem = Path(name).stem
    cleaned = "".join(ch if (ch.isascii() and ch.isalnum()) or ch in "-_" else "_" for ch in stem).strip("_")
    return cleaned or "plan"


def auto_eligible(solution: dict) -> bool:
    """
    True when a solution is trustworthy enough to skip the review screen:
    both axes are real fits and nothing looks off. An axis that leans on the
    other one for its scale, or that could not be settled, needs a human.
    """
    if not solution.get("ok"):
        return False

    blocking = {"scale_mismatch", "single_tick", "ambiguous_axis", "axis_direction", "frame_shape"}
    return not any(warning["code"] in blocking for warning in solution.get("warnings", []))


# ---------------------------------------------------------------------------
# Step 1: analysis
# ---------------------------------------------------------------------------

def analyze_plan(source_path, job_dir, reader=None, progress=_noop, dpi: int = 300) -> dict:
    """
    Render the plan, find its frame and graduations, read their numbers.

    reader   : object with ``read(image, frame_points, ticks)`` (see
               ``PaddleLabelReader``) or None to leave the numbers empty.
    progress : callback receiving the current stage name.
    """
    job_dir = Path(job_dir)
    job_dir.mkdir(parents=True, exist_ok=True)
    timings = {}

    started = time.time()
    progress("render")
    image = load_page(source_path, dpi=dpi)
    height, width = image.shape[:2]
    timings["render"] = round(time.time() - started, 1)

    scale = min(1.0, PREVIEW_SIDE / float(max(height, width)))
    preview = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1.0 else image
    write_image(job_dir / "preview.jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 85])

    started = time.time()
    progress("binarize")
    binary = preprocess_image(image)["cleaned"]
    timings["binarize"] = round(time.time() - started, 1)

    started = time.time()
    progress("frame")
    frame = find_frame(binary)
    timings["frame"] = round(time.time() - started, 1)

    analysis = {
        "image": {"width": int(width), "height": int(height), "preview": "preview.jpg", "preview_scale": scale},
        "frame": {"found": bool(frame.found), "points": None, "method": frame.method,
                  "confidence": round(float(frame.confidence), 3)},
        "ticks": [],
        "reader": getattr(reader, "name", None),
        "proposal": {"ok": False, "reason": "no_frame", "warnings": []},
        "auto": False,
        "zone": {"epsg": None, "reason": "no_frame"},
        "timings": timings,
    }

    if not frame.found:
        return analysis

    frame_points = order_frame(frame.points)
    analysis["frame"]["points"] = [[round(float(x), 2), round(float(y), 2)] for x, y in frame_points]

    started = time.time()
    progress("ticks")
    raw = detect_axis_ticks(binary=binary, frame_points=frame.points, min_peak_height=4, min_spacing=60)
    ticks = filter_ticks_before_ocr(raw, max_ticks_per_axis=8)
    timings["ticks"] = round(time.time() - started, 1)

    started = time.time()
    progress("ocr")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    readings = reader.read(gray, frame.points, ticks) if reader is not None else {}
    timings["ocr"] = round(time.time() - started, 1)

    geometry = axis_geometry(frame.points)

    for axis in AXIS_ORDER:
        for index, tick in enumerate(ticks.get(axis, [])):
            reading = (readings.get(axis) or [None] * (index + 1))[index] or {}
            strip = reading.get("strip")
            if strip is None:
                strip = label_strip(gray, tick.point, axis, geometry[axis]["normal_in"])

            strip_name = f"tick_{axis}_{index}.jpg"
            small = cv2.resize(strip, None, fx=STRIP_SCALE, fy=STRIP_SCALE, interpolation=cv2.INTER_AREA)
            write_image(job_dir / strip_name, small, [cv2.IMWRITE_JPEG_QUALITY, 80])

            analysis["ticks"].append(
                {
                    "id": f"{axis}-{index}",
                    "axis": axis,
                    "kind": "x" if axis in X_AXES else "y",
                    "x": round(float(tick.point[0]), 2),
                    "y": round(float(tick.point[1]), 2),
                    "strength": round(float(tick.strength), 1),
                    "value": reading.get("value"),
                    "text": reading.get("text", ""),
                    "score": reading.get("score", 0.0),
                    "strip": strip_name,
                }
            )

    proposal = solve_from_ticks(analysis["frame"]["points"], analysis["ticks"])
    analysis["proposal"] = proposal
    analysis["auto"] = auto_eligible(proposal)

    # Lambert zone, from the place names written in the title block.
    started = time.time()
    progress("place")
    analysis["zone"] = guess_zone(gray, analysis, reader)
    timings["place"] = round(time.time() - started, 1)
    return analysis


TITLE_ABOVE = 0.22   # share of the frame height read above the frame
TITLE_BELOW = 0.16   # ... and below it
TITLE_SIDES = 0.06   # extra width on each side, as a share of the frame width
TITLE_SMALL_WIDTH = 3000   # px; narrower title blocks come from poor scans and are enlarged


def title_block_bands(gray: np.ndarray, frame_points) -> list[np.ndarray]:
    """The page just above and just below the frame, where the title block is."""
    tl, tr, br, bl = order_frame(frame_points)
    left, right = min(tl[0], bl[0]), max(tr[0], br[0])
    top, bottom = min(tl[1], tr[1]), max(bl[1], br[1])
    width, height = right - left, bottom - top
    page_h, page_w = gray.shape[:2]

    x0 = int(max(0, left - TITLE_SIDES * width))
    x1 = int(min(page_w, right + TITLE_SIDES * width))
    limits = [
        (top - TITLE_ABOVE * height, top + 0.03 * height),
        (bottom - 0.03 * height, bottom + TITLE_BELOW * height),
    ]

    bands = []
    for y_start, y_end in limits:
        y0, y1 = int(max(0, y_start)), int(min(page_h, y_end))
        if y1 - y0 > 10 and x1 - x0 > 10:
            crop = np.ascontiguousarray(gray[y0:y1, x0:x1])
            if crop.shape[1] < TITLE_SMALL_WIDTH:
                # Poor scans: the small print of the title block reads better enlarged.
                crop = cv2.resize(crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            bands.append(crop)
    return bands


def title_block_lines(gray: np.ndarray, frame_points, reader) -> list[str]:
    """Every text line printed just above and just below the frame."""
    lines = []
    for band in title_block_bands(gray, frame_points):
        lines += reader.read_block(band)
    return lines


def plan_position(analysis: dict):
    """
    Rough ground position of the plan (x, y), zone not known: the frame
    centre if the graduations give a solution, else the median of the
    numbers read on each axis.
    """
    proposal = analysis.get("proposal") or {}
    if proposal.get("ok"):
        centre = np.mean(np.asarray(analysis["frame"]["points"], dtype=np.float64), axis=0)
        return GeorefModel(proposal["pixel_to_world"]).to_world([centre])[0]

    xs = [t["value"] for t in analysis["ticks"] if t["kind"] == "x" and t["value"] is not None]
    ys = [t["value"] for t in analysis["ticks"] if t["kind"] == "y" and t["value"] is not None]
    if xs and ys:
        return float(np.median(xs)), float(np.median(ys))
    return None


def guess_zone(gray: np.ndarray, analysis: dict, reader) -> dict:
    """
    Choose the Lambert zone before any georeferencing, so the plan is shown
    once, in the right place.

    1. From the places named on the plan (see cadastria.places).
    2. Otherwise from the position alone: zones that would put the plan at
       sea or far from any Moroccan place are ruled out.

    ``epsg`` is None only when neither can tell (no coordinates read, or no
    zone puts the plan in Morocco).
    """
    if not analysis["frame"]["found"]:
        return {"epsg": None, "reason": "no_frame"}

    position = plan_position(analysis)
    if position is None:
        return {"epsg": None, "reason": "no_coordinates"}
    x, y = float(position[0]), float(position[1])

    report = {"epsg": None, "reason": "no_reader"}
    if reader is not None:
        vote = ZoneVote(x, y)
        try:
            # Line by line, top block first ("Située à ..."), then the bottom
            # one ("Carte topographique au 1/50 000 ..."), stopping once clear.
            for band in title_block_bands(gray, analysis["frame"]["points"]):
                for line in reader.iter_block_lines(band):
                    vote.add_line(line)
                    if vote.decided():
                        return vote.result()
            report = vote.result()
        except Exception as exc:  # reading the title block must never block the analysis
            report = vote.result()
            report.setdefault("message", f"{type(exc).__name__}: {exc}")

        if report.get("epsg"):
            return report

    fallback = zone_from_position(x, y)
    fallback["place_reason"] = report.get("reason")
    return fallback


def full_overlay_name(epsg: int) -> str:
    """File name of the map overlay that keeps the paper of the sheet."""
    return f"overlay_full_epsg{epsg}.png"


def ensure_full_overlay(source_path, job_dir, result: dict, dpi: int = 300) -> str:
    """
    Make sure the paper-kept overlay of a georeferenced plan exists.

    Plans georeferenced before that picture was produced only have the
    ink-only overlay; this rebuilds the missing one from the stored solution.
    Returns the file name.
    """
    name = full_overlay_name(result["epsg"])
    target = Path(job_dir) / name

    if not target.is_file():
        image = load_page(source_path, dpi=dpi)
        small, small_mask, small_transform = rectify(image, result["solution"]["pixel_to_world"], max_side=OVERLAY_SIDE)
        write_web_overlay(target, small, small_mask, small_transform, result["epsg"], keep_paper=True)

    return name


# ---------------------------------------------------------------------------
# Step 2: georeferencing
# ---------------------------------------------------------------------------

def solve(analysis: dict, values: dict | None = None, points: list | None = None) -> dict:
    """
    Solve without writing anything: used for live checks in the review screen.

    values : {tick id: number or None} overriding what was read
    points : clicked points [{"x", "y", "X", "Y"}]; when given they are used
             instead of the graduations
    """
    if points:
        return solve_from_points(points)

    if not analysis["frame"]["found"]:
        return {"ok": False, "reason": "no_frame", "mode": "ticks", "warnings": []}

    return solve_from_ticks(analysis["frame"]["points"], _ticks_with_values(analysis, values))


def _ticks_with_values(analysis: dict, values: dict | None) -> list:
    ticks = []
    for tick in analysis["ticks"]:
        item = dict(tick)
        if values is not None and tick["id"] in values:
            item["value"] = values[tick["id"]]
        ticks.append(item)
    return ticks


def georeference_plan(source_path, job_dir, analysis: dict, values: dict | None = None,
                      points: list | None = None, epsg: int = DEFAULT_EPSG,
                      progress=_noop, dpi: int = 300) -> dict:
    """
    Georeference the plan and write the outputs into ``job_dir``.

    Returns {"ok", "solution", ...}. When ``ok`` is False only the solution
    (with its reason and warnings) is returned and nothing is written.
    """
    if epsg not in ZONES:
        raise ValueError(f"Unsupported EPSG code: {epsg}")

    job_dir = Path(job_dir)
    ticks = _ticks_with_values(analysis, values)
    solution = solve(analysis, values=values, points=points)

    if not solution.get("ok"):
        return {"ok": False, "solution": solution}

    started = time.time()
    progress("render")
    image = load_page(source_path, dpi=dpi)
    height, width = image.shape[:2]
    stem = safe_stem(Path(source_path).name)

    # The printed grid crosses refine the graduation-based calibration and
    # give an independent accuracy check (see georef_crosses).
    crosses = {"found": 0, "used": False, "reason": "points_mode"}
    model = GeorefModel(solution["pixel_to_world"])
    if solution["mode"] == "ticks" and analysis["frame"]["found"]:
        progress("crosses")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        crosses = refine_with_crosses(gray, solution, ticks, analysis["frame"]["points"])
        del gray
        if crosses["used"]:
            model = model_from_report(crosses)
            solution = _with_model(solution, model, crosses, analysis["frame"]["points"])

    progress("geotiff")
    raster, _mask, transform = rectify(image, model)
    geotiff_name = f"{stem}_georef_epsg{epsg}.tif"
    write_geotiff(job_dir / geotiff_name, raster, transform, epsg)
    raster_size = [int(raster.shape[1]), int(raster.shape[0])]
    del raster

    progress("overlay")
    small, small_mask, small_transform = rectify(image, model, max_side=OVERLAY_SIDE)
    overlay_name = f"overlay_epsg{epsg}.png"
    bounds = write_web_overlay(job_dir / overlay_name, small, small_mask, small_transform, epsg)

    # Same picture with its paper kept, for viewing the sheet as scanned.
    overlay_full_name = full_overlay_name(epsg)
    write_web_overlay(job_dir / overlay_full_name, small, small_mask, small_transform, epsg, keep_paper=True)

    progress("points")
    if crosses["used"]:
        # The crosses are real measured control points: export them.
        control = {"ok": True, "points": [
            {"id": f"cp{i}", "pixel": {"x": p["x"], "y": p["y"]}, "coord": {"x": p["X"], "y": p["Y"]}}
            for i, p in enumerate(crosses["points"], start=1)
        ]}
    else:
        control = control_points_from_solution(solution, ticks=ticks, points=points)
    gcp_name = f"{stem}_points_calage_epsg{epsg}.geojson"
    geojson = build_gcp_geojson(control, epsg=epsg, source_file=Path(source_path).name)
    save_geojson(geojson, job_dir / gcp_name)

    # Where the plan lands under each zone: the browser uses it to tell a
    # wrong zone (plan in the sea, or in another region) from the right one.
    if analysis["frame"]["found"]:
        centre_pixel = np.mean(np.asarray(analysis["frame"]["points"], dtype=np.float64), axis=0)
    else:
        centre_pixel = np.array([width / 2.0, height / 2.0])
    centre_x, centre_y = model.to_world([centre_pixel])[0]

    zones = {}
    for code, label in ZONES.items():
        lat, lon = to_latlon(centre_x, centre_y, code)
        zones[str(code)] = {"label": label, "lat": round(lat, 6), "lon": round(lon, 6)}

    return {
        "ok": True,
        "solution": solution,
        "epsg": epsg,
        "zone": ZONES[epsg],
        "centre": {"x": round(float(centre_x), 2), "y": round(float(centre_y), 2), **zones[str(epsg)]},
        "zones": zones,
        "bounds": bounds,
        "files": {"geotiff": geotiff_name, "overlay": overlay_name, "overlay_full": overlay_full_name,
                  "points": gcp_name},
        "raster": {"width": raster_size[0], "height": raster_size[1],
                   "pixel_size_m": round(float(transform.a), 6)},
        "control_points": control["points"],
        "crosses": {key: value for key, value in crosses.items() if key not in ("pixel_to_world", "poly")},
        "seconds": round(time.time() - started, 1),
    }


def _with_model(solution: dict, model, crosses: dict, frame_points) -> dict:
    """
    Copy of a solution refined on the crosses, with the figures shown to the
    user (pixel size, scale mismatch, rotation) recomputed for the new model.

    ``pixel_to_world`` stays a plain 3x3 matrix (for a polynomial model, the
    affine fit on the same crosses); the exact model is in ``crosses``.
    """
    centre = np.mean(np.asarray(frame_points, dtype=np.float64), axis=0)
    metres_x, metres_y = model.metres_per_pixel(centre)
    mean = 0.5 * (metres_x + metres_y)

    # Direction of ground east on the page, as for the graduation solution
    # (positive = tilting down to the right).
    base, east = model.to_pixel([model.to_world([centre])[0], model.to_world([centre])[0] + [1.0, 0.0]])
    rotation = float(np.degrees(np.arctan2(east[1] - base[1], east[0] - base[0])))

    refined = dict(solution)
    refined.update(
        pixel_to_world=[list(map(float, row)) for row in np.asarray(crosses["pixel_to_world"], dtype=np.float64)],
        metres_per_pixel={"x": round(metres_x, 6), "y": round(metres_y, 6), "mean": round(mean, 6)},
        scale_mismatch_percent=round(100 * abs(metres_x - metres_y) / mean, 2),
        rotation_deg=round(rotation, 3),
        refined_with="crosses",
    )
    return refined
