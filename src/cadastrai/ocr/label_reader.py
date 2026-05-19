import base64
import json
import re
import shutil
import urllib.request
import urllib.error
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import pytesseract


ROI = Tuple[int, int, int, int]


# =========================
# Tesseract setup
# =========================

def configure_tesseract() -> bool:
    candidates = [
        shutil.which("tesseract"),
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        r"C:\Users\hamza\AppData\Local\Programs\Tesseract-OCR\tesseract.exe",
    ]

    for candidate in candidates:
        if candidate and Path(candidate).exists():
            pytesseract.pytesseract.tesseract_cmd = str(candidate)
            return True

    return False


TESSERACT_AVAILABLE = configure_tesseract()


# =========================
# Validation / extraction
# =========================

def _is_valid_coordinate(value: Optional[int]) -> bool:
    if value is None:
        return False

    if not isinstance(value, int):
        return False

    if not (10000 <= value <= 999999):
        return False

    # cadastral grid values are usually clean rounded values
    if value % 50 != 0:
        return False

    return True


def _extract_number(text: str) -> Optional[int]:
    digits = re.sub(r"\D", "", str(text))

    if not digits:
        return None

    candidates = []

    if 5 <= len(digits) <= 6:
        candidates.append(digits)

    if len(digits) > 6:
        for i in range(len(digits) - 5):
            candidates.append(digits[i:i + 6])

    for item in candidates:
        value = int(item)
        if _is_valid_coordinate(value):
            return value

    return None


# =========================
# ROI utilities
# =========================

def _clip_roi(roi: ROI, width: int, height: int) -> ROI:
    x1, y1, x2, y2 = roi

    x1 = max(0, min(width, int(x1)))
    x2 = max(0, min(width, int(x2)))
    y1 = max(0, min(height, int(y1)))
    y2 = max(0, min(height, int(y2)))

    return x1, y1, x2, y2


def _crop_roi(image: np.ndarray, roi: ROI, pad: int = 80) -> np.ndarray:
    h, w = image.shape[:2]

    x1, y1, x2, y2 = roi
    x1 -= pad
    y1 -= pad
    x2 += pad
    y2 += pad

    x1, y1, x2, y2 = _clip_roi((x1, y1, x2, y2), w, h)

    crop = image[y1:y2, x1:x2]

    if crop.size == 0:
        return np.ones((120, 300), dtype=np.uint8) * 255

    if crop.ndim == 3:
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    return crop


def _prepare_crop_for_vlm(
    crop: np.ndarray,
    axis: Optional[str],
    rotation: Optional[str] = None,
) -> np.ndarray:
    crop = cv2.normalize(crop, None, 0, 255, cv2.NORM_MINMAX)

    crop = cv2.resize(
        crop,
        None,
        fx=5,
        fy=5,
        interpolation=cv2.INTER_CUBIC,
    )

    crop = cv2.copyMakeBorder(
        crop,
        80, 80, 120, 120,
        cv2.BORDER_CONSTANT,
        value=255,
    )

    _, crop = cv2.threshold(
        crop,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )

    if np.mean(crop) < 127:
        crop = cv2.bitwise_not(crop)

    if rotation == "cw":
        crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)

    elif rotation == "ccw":
        crop = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)

    elif rotation == "180":
        crop = cv2.rotate(crop, cv2.ROTATE_180)

    return crop


def _prepare_for_tesseract(crop: np.ndarray, axis: Optional[str]) -> List[np.ndarray]:
    images = []

    crop = cv2.normalize(crop, None, 0, 255, cv2.NORM_MINMAX)

    crop = cv2.resize(
        crop,
        None,
        fx=4,
        fy=4,
        interpolation=cv2.INTER_CUBIC,
    )

    crop = cv2.copyMakeBorder(
        crop,
        30, 30, 40, 40,
        cv2.BORDER_CONSTANT,
        value=255,
    )

    _, th = cv2.threshold(
        crop,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )

    if np.mean(th) < 127:
        th = cv2.bitwise_not(th)

    if axis == "bottom":
        images.append(th)

    elif axis == "right":
        images.append(cv2.rotate(th, cv2.ROTATE_90_CLOCKWISE))
        images.append(cv2.rotate(th, cv2.ROTATE_90_COUNTERCLOCKWISE))
        images.append(th)

    else:
        images.append(th)

    return images


def _image_to_base64_png(image: np.ndarray) -> str:
    success, buffer = cv2.imencode(".png", image)

    if not success:
        raise RuntimeError("Could not encode image as PNG.")

    return base64.b64encode(buffer).decode("utf-8")


# =========================
# Ollama VLM OCR
# =========================

def _ollama_is_available(
    model: str,
    ollama_url: str = "http://localhost:11434",
) -> bool:
    try:
        with urllib.request.urlopen(f"{ollama_url}/api/tags", timeout=3) as response:
            data = json.loads(response.read().decode("utf-8"))

        names = [item.get("name", "") for item in data.get("models", [])]

        return (
            model in names
            or f"{model}:latest" in names
            or any(name.startswith(model + ":") for name in names)
        )

    except Exception:
        return False


def _read_number_ollama(
    crop: np.ndarray,
    axis: Optional[str],
    model: str = "llama3.2-vision:11b",
    ollama_url: str = "http://localhost:11434",
) -> Optional[int]:
    prompt = (
        "Read ONLY the cadastral coordinate number visible in this image. "
        "Return only digits. No words. No explanation. "
        "The expected answer is a 5 or 6 digit coordinate value."
    )

    # Try multiple orientations because cadastral axis labels may be rotated.
    rotations = [None, "cw", "ccw", "180"]

    for rotation in rotations:
        prepared = _prepare_crop_for_vlm(
            crop=crop,
            axis=axis,
            rotation=rotation,
        )

        image_b64 = _image_to_base64_png(prepared)

        payload = {
            "model": model,
            "prompt": prompt,
            "images": [image_b64],
            "stream": False,
            "options": {
                "temperature": 0,
                "num_predict": 20,
            },
        }

        request = urllib.request.Request(
            url=f"{ollama_url}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                data = json.loads(response.read().decode("utf-8"))

            text = data.get("response", "")
            value = _extract_number(text)

            if value is not None:
                return value

        except Exception:
            continue

    return None


# =========================
# Tesseract OCR
# =========================

def _read_number_tesseract(crop: np.ndarray, axis: Optional[str]) -> Optional[int]:
    if not TESSERACT_AVAILABLE:
        return None

    config = (
        "--oem 1 "
        "--psm 7 "
        "-c tessedit_char_whitelist=0123456789"
    )

    for img in _prepare_for_tesseract(crop, axis):
        try:
            text = pytesseract.image_to_string(img, config=config)
        except Exception:
            continue

        value = _extract_number(text)

        if value is not None:
            return value

    return None


# =========================
# Spacing correction
# =========================

def _fill_regular_axis(
    positions: List[float],
    values: List[Optional[int]],
    axis: Optional[str],
    step: int = 100,
) -> List[Optional[int]]:
    if not positions or not values:
        return values

    known = [
        (i, float(positions[i]), values[i])
        for i in range(len(values))
        if values[i] is not None
    ]

    if len(known) == 0:
        return values

    filled = list(values)

    ref_i, ref_pos, ref_value = known[0]

    sorted_positions = sorted(float(p) for p in positions)

    if len(sorted_positions) < 2:
        return filled

    median_pixel_step = float(np.median(np.diff(sorted_positions)))

    if median_pixel_step == 0:
        return filled

    for i, pos in enumerate(positions):
        if filled[i] is not None:
            continue

        tick_delta = round((float(pos) - ref_pos) / median_pixel_step)

        if axis == "right":
            predicted = ref_value - tick_delta * step
        else:
            predicted = ref_value + tick_delta * step

        if _is_valid_coordinate(predicted):
            filled[i] = int(predicted)

    return filled


# =========================
# Public function
# =========================

def read_tick_labels(
    image: np.ndarray,
    rois: List[ROI],
    positions: List[float],
    axis: Optional[str] = None,
    debug_dir=None,
    use_vlm: bool = False,
    vlm_first: bool = True,
    ollama_model: str = "llama3.2-vision:11b",
    ollama_url: str = "http://localhost:11434",
    use_tesseract: bool = True,
    use_spacing: bool = True,
    **kwargs,
) -> List[Optional[int]]:
    values: List[Optional[int]] = []

    ollama_ready = False

    if use_vlm:
        ollama_ready = _ollama_is_available(
            model=ollama_model,
            ollama_url=ollama_url,
        )

        if not ollama_ready:
            print(f"WARNING: Ollama model not available: {ollama_model}")
            print(f"Run: ollama pull {ollama_model}")

    if debug_dir is not None:
        debug_dir = Path(debug_dir)
        debug_dir.mkdir(parents=True, exist_ok=True)

    for idx, roi in enumerate(rois):
        crop = _crop_roi(image, roi, pad=80)

        if debug_dir is not None:
            debug_crop = _prepare_crop_for_vlm(crop, axis)
            cv2.imwrite(str(debug_dir / f"{axis}_{idx:02d}_vlm_crop.png"), debug_crop)

        value = None

        if use_vlm and vlm_first and ollama_ready:
            value = _read_number_ollama(
                crop=crop,
                axis=axis,
                model=ollama_model,
                ollama_url=ollama_url,
            )

        if value is None and use_tesseract:
            value = _read_number_tesseract(crop, axis)

        if value is None and use_vlm and not vlm_first and ollama_ready:
            value = _read_number_ollama(
                crop=crop,
                axis=axis,
                model=ollama_model,
                ollama_url=ollama_url,
            )

        values.append(value)

    if use_spacing:
        values = _fill_regular_axis(
            positions=positions,
            values=values,
            axis=axis,
            step=100,
        )

    return values