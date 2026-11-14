"""Local reader for graduation labels, built on PaddleOCR (free, CPU only).

For every graduation a strip is cut on the inner side of the frame, turned so
that the label reads left to right, and passed to PaddleOCR. Labels are always
written across the frame edge (horizontal on the left/right edges, vertical on
the top/bottom ones); vertical labels read upwards on most plans and downwards
on a few, so each axis is read in its usual direction first and flipped only
when that gives nothing.
"""

from __future__ import annotations

import os
import re
import threading
from pathlib import Path

import cv2
import numpy as np

IN_DEPTH = 480   # strip length towards the inside of the frame (px)
OUT_DEPTH = 12   # small overhang outside the frame line (px)
HALF_WIDTH = 105  # half strip width along the frame edge (px)

MIN_VALUE = 10_000
MAX_VALUE = 999_999
CONFIDENT_SCORE = 0.80

DET_MODEL = "PP-OCRv5_mobile_det"
REC_MODEL = "PP-OCRv5_mobile_rec"

_DIGIT_PIECE = re.compile(r"^[\d\s.\-]+$")

# Texts printed near the frame that hold 5-6 digits but are never a
# coordinate label: map sheet references with several dash-separated groups
# ("32-6-39-A", "25-12-18-0"), title numbers ("47/79840") and times
# ("10:31:54"). A label is one number; the dash of the tick line only sits
# at its start or end ("-211 800", "297 850-").
_NOT_A_LABEL = re.compile(r"\d\s*[-–—]\s*\d+\s*[-–—]\s*\d|\d\s*[/:]\s*\d")


def number_from_text(text: str):
    """Return the 5-6 digit coordinate contained in ``text``, or None."""
    if _NOT_A_LABEL.search(str(text)):
        return None

    digits = re.sub(r"\D", "", str(text))
    if not 5 <= len(digits) <= 6:
        return None

    value = int(digits)
    if not MIN_VALUE <= value <= MAX_VALUE:
        return None

    # Grid labels are round numbers, multiples of 10 at least. A last digit
    # other than 0 is a misread of that 0, often next to the tick line
    # ("182908" for "182900").
    return value - value % 10


def _order_points(points) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    sums = pts.sum(axis=1)
    diffs = np.diff(pts, axis=1).reshape(-1)
    return np.array(
        [pts[np.argmin(sums)], pts[np.argmin(diffs)], pts[np.argmax(sums)], pts[np.argmax(diffs)]],
        dtype=np.float32,
    )


def axis_geometry(frame_points) -> dict:
    """Edge direction and inward normal of each frame side."""
    tl, tr, br, bl = _order_points(frame_points)
    centroid = (tl + tr + br + bl) / 4.0
    edges = {"right": (tr, br), "bottom": (bl, br), "left": (tl, bl), "top": (tl, tr)}

    geometry = {}
    for axis, (p1, p2) in edges.items():
        direction = (p2 - p1) / max(float(np.linalg.norm(p2 - p1)), 1e-6)
        normal = np.array([-direction[1], direction[0]], dtype=np.float32)
        if float(np.dot(centroid - (p1 + p2) / 2.0, normal)) < 0:
            normal = -normal
        geometry[axis] = {"direction": direction, "normal_in": normal}

    return geometry


def label_strip(gray: np.ndarray, point, axis: str, normal_in, flipped: bool = False) -> np.ndarray:
    """
    Cut the strip holding the label of one graduation, rotated (never
    mirrored) so that the label reads left to right.

    The strip's x axis is the reading direction: towards the right of the page
    on the left/right edges, towards the top of the page on the top/bottom
    ones. ``flipped`` turns it by 180 degrees.
    """
    point = np.asarray(point, dtype=np.float32)
    normal_in = np.asarray(normal_in, dtype=np.float32)

    reading = normal_in if axis in ("left", "bottom") else -normal_in
    if flipped:
        reading = -reading

    # y axis of the strip: reading direction turned by +90 degrees in image
    # coordinates, which keeps the transform a pure rotation.
    down = np.array([-reading[1], reading[0]], dtype=np.float32)

    width = IN_DEPTH + OUT_DEPTH
    height = 2 * HALF_WIDTH

    # Where the frame line sits along the reading direction.
    inside_first = float(np.dot(reading, normal_in)) < 0
    start = point + normal_in * IN_DEPTH if inside_first else point - normal_in * OUT_DEPTH
    origin = start - down * HALF_WIDTH

    src = np.array([origin, origin + reading * width, origin + down * height], dtype=np.float32)
    dst = np.array([[0, 0], [width, 0], [0, height]], dtype=np.float32)

    return cv2.warpAffine(
        gray,
        cv2.getAffineTransform(src, dst),
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderValue=255,
    )


def _pick_number(lines, row: float):
    """Choose the coordinate written on the graduation's own row."""
    # A label reads left to right in the strip. PaddleOCR also reads text that
    # runs along the frame edge (taller than wide here): street names, title
    # numbers... never a graduation label, so it is left out.
    lines = [line for line in lines if line[5] >= line[4]]

    candidates = []
    for text, score, _cx, cy, _h, _w in lines:
        value = number_from_text(text)
        if value is not None:
            candidates.append((abs(cy - row), -score, value, text, score))

    if candidates:
        candidates.sort()
        _dist, _neg, value, text, score = candidates[0]
        return value, text, score

    # A label split in two boxes ("385" and "100"): glue digit-only pieces
    # that sit on the graduation's row.
    pieces = sorted(
        (line for line in lines if _DIGIT_PIECE.match(line[0]) and abs(line[3] - row) < max(25.0, 0.8 * line[4])),
        key=lambda line: line[2],
    )
    if len(pieces) >= 2:
        value = number_from_text("".join(piece[0] for piece in pieces))
        if value is not None:
            return value, " ".join(piece[0] for piece in pieces), min(piece[1] for piece in pieces)

    return None, " | ".join(line[0] for line in lines if line[0].strip()), 0.0


class PaddleLabelReader:
    """Reads graduation labels with PaddleOCR. Loaded once, used under a lock."""

    name = "paddleocr"

    def __init__(self, det_model: str = DET_MODEL, rec_model: str = REC_MODEL):
        self.det_model = det_model
        self.rec_model = rec_model
        self._ocr = None
        self._block = None
        self._lock = threading.Lock()

    def load(self):
        """Create the PaddleOCR pipeline (slow the first time: imports + models)."""
        with self._lock:
            if self._ocr is not None:
                return self

            cache = Path.home() / ".paddlex" / "official_models"
            if (cache / self.det_model).exists() and (cache / self.rec_model).exists():
                # Models already on disk: skip the online availability check so
                # the reader also starts without a network connection.
                os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

            from paddleocr import PaddleOCR

            self._ocr = PaddleOCR(
                text_detection_model_name=self.det_model,
                text_recognition_model_name=self.rec_model,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
                # oneDNN crashes on Windows CPU with paddlepaddle 3.3
                # ("ConvertPirAttribute2RuntimeAttribute not support ...").
                enable_mkldnn=False,
            )
            return self

    def _read_lines(self, strip: np.ndarray):
        image = cv2.cvtColor(strip, cv2.COLOR_GRAY2BGR) if strip.ndim == 2 else strip
        lines = []

        with self._lock:
            results = self._ocr.predict(image)

        for result in results:
            for text, score, poly in zip(result["rec_texts"], result["rec_scores"], result["rec_polys"]):
                poly = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
                lines.append(
                    (
                        str(text),
                        float(score),
                        float(poly[:, 0].mean()),
                        float(poly[:, 1].mean()),
                        float(poly[:, 1].max() - poly[:, 1].min()),
                        float(poly[:, 0].max() - poly[:, 0].min()),
                    )
                )
        return lines

    def _load_block_models(self):
        """
        Separate detection and recognition models for blocks of text.

        A title block holds many long lines and recognition dominates the
        time, so it runs with the CPU acceleration (oneDNN) that only the
        detection model crashes with; it falls back to plain CPU if needed.
        Called under the lock.
        """
        if self._block is not None:
            return self._block

        from paddleocr import TextDetection, TextRecognition

        detection = TextDetection(model_name=self.det_model, enable_mkldnn=False)
        try:
            recognition = TextRecognition(model_name=self.rec_model, enable_mkldnn=True)
            recognition.predict([np.full((48, 160, 3), 255, dtype=np.uint8)])
        except Exception:
            recognition = TextRecognition(model_name=self.rec_model, enable_mkldnn=False)

        self._block = (detection, recognition)
        return self._block

    def iter_block_lines(self, gray: np.ndarray, detection_side: int = 1280):
        """
        Yield the lines of a block of printed text (title block above or below
        the frame), top to bottom, recognising one row at a time so the caller
        can stop as soon as it has what it needs.

        Boxes on the same row are joined left to right, so that "Située à :"
        and the place names after it end up on one line.
        """
        if self._ocr is None:
            self.load()
        if gray.size == 0:
            return

        image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) if gray.ndim == 2 else gray
        with self._lock:
            detection, recognition = self._load_block_models()
            found = detection.predict(image, limit_side_len=detection_side, limit_type="max")

        boxes = []
        for poly in found[0]["dt_polys"] if found else []:
            pts = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
            x0, y0 = np.floor(pts.min(axis=0)).astype(int)
            x1, y1 = np.ceil(pts.max(axis=0)).astype(int)
            if x1 - x0 >= 8 and y1 - y0 >= 6:
                boxes.append((max(0, x0), max(0, y0), x1, y1))
        boxes.sort(key=lambda b: (b[1] + b[3]) / 2.0)

        rows: list[dict] = []
        for box in boxes:
            centre, height = (box[1] + box[3]) / 2.0, box[3] - box[1]
            if rows and abs(centre - rows[-1]["centre"]) <= 0.5 * max(height, rows[-1]["height"]):
                rows[-1]["boxes"].append(box)
            else:
                rows.append({"centre": centre, "height": height, "boxes": [box]})

        for row in rows:
            crops = [image[y0:y1, x0:x1] for x0, y0, x1, y1 in sorted(row["boxes"], key=lambda b: b[0])]
            with self._lock:
                results = recognition.predict(crops)
            text = " ".join(str(r["rec_text"]) for r in results if str(r["rec_text"]).strip())
            if text:
                yield text

    def read_block(self, gray: np.ndarray) -> list[str]:
        """All the lines of a block of printed text, top to bottom."""
        return list(self.iter_block_lines(gray))

    def _read_axis(self, gray, points, axis, normal_in, flipped):
        readings = []
        for point in points:
            strip = label_strip(gray, point, axis, normal_in, flipped=flipped)
            value, text, score = _pick_number(self._read_lines(strip), strip.shape[0] / 2.0)
            readings.append(
                {"value": value, "text": text, "score": round(float(score), 3), "flipped": flipped, "strip": strip}
            )
        return readings

    def read(self, image: np.ndarray, frame_points, ticks: dict) -> dict:
        """
        Read the label of every graduation.

        image        : page as BGR or grayscale array (the one detection ran on)
        frame_points : 4 frame corners
        ticks        : {axis: [objects with a ``point`` attribute (x, y)]}

        Returns {axis: [{"value", "text", "score", "flipped", "strip"}]} in the
        same order as the input ticks.
        """
        if self._ocr is None:
            self.load()

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        geometry = axis_geometry(frame_points)
        output = {}

        for axis, tick_list in ticks.items():
            if not tick_list:
                output[axis] = []
                continue

            points = [tick.point for tick in tick_list]
            normal_in = geometry[axis]["normal_in"]

            usual = self._read_axis(gray, points, axis, normal_in, flipped=False)
            confident = sum(1 for r in usual if r["value"] is not None and r["score"] >= CONFIDENT_SCORE)

            if confident >= 2:
                output[axis] = usual
                continue

            other = self._read_axis(gray, points, axis, normal_in, flipped=True)

            def weight(readings):
                return sum(r["score"] for r in readings if r["value"] is not None)

            output[axis] = other if weight(other) > weight(usual) else usual

        return output
