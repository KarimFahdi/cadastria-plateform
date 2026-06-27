import base64
import json
import re
import tempfile
import os
import shutil
import urllib.request
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

try:
    from gradio_client import Client, handle_file
except ImportError:
    Client = None
    handle_file = None

ROI = Tuple[int, int, int, int]

# =========================
# Validation / extraction
# =========================

def _is_valid_coordinate(value: Optional[int]) -> bool:
    if value is None:
        return False

    if not isinstance(value, int):
        return False

    if value < 10000 or value > 999999:
        return False

    # Coordinate labels should be multiples of 10.
    if value % 10 != 0:
        return False

    return True

def _snap_coordinate_to_10(value: int) -> int:
    """
    Fix OCR cases where the final 0 is confused with the tick line.

    Example:
        183006 -> 183000
        381453 -> 381450
    """
    text = str(value)

    if len(text) < 2:
        return value

    return int(text[:-1] + "0")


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

        snapped = _snap_coordinate_to_10(value)

        if _is_valid_coordinate(snapped):
            print(f"Snapped OCR coordinate {value} -> {snapped}")
            return snapped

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

_GRADIO_CLIENT_CACHE = {}


def _get_gradio_client(gradio_url: str):
    if Client is None:
        raise RuntimeError(
            "gradio_client is not installed. Run: pip install gradio_client"
        )

    if gradio_url not in _GRADIO_CLIENT_CACHE:
        _GRADIO_CLIENT_CACHE[gradio_url] = Client(gradio_url)

    return _GRADIO_CLIENT_CACHE[gradio_url]


def _rotations_for_axis(axis: Optional[str]) -> List[Optional[str]]:
    """
    Rotation strategy before sending crops to Colab Qwen.

    - right/left: send original crop only
    - bottom/top: send only 90° rotations, because the crop text is vertical
    """
    if axis in ("right", "left"):
        return [None]

    if axis in ("bottom", "top"):
        return ["cw", "ccw"]

    return [None]


def _read_number_colab_qwen(
    crop: np.ndarray,
    axis: Optional[str],
    gradio_url: str,
    api_name: str = "/predict",
    debug_dir: Optional[Path] = None,
    debug_prefix: str = "crop",
) -> Optional[int]:
    """
    Send prepared crop to the Colab Gradio Qwen API.
    Return first valid coordinate detected.
    """
    client = _get_gradio_client(gradio_url)

    for rotation in _rotations_for_axis(axis):
        prepared = _prepare_crop_for_vlm(
            crop=crop,
            axis=axis,
            rotation=rotation,
        )

        rotation_name = "none" if rotation is None else rotation

        if debug_dir is not None:
            debug_path = debug_dir / f"{debug_prefix}_{rotation_name}_qwen_crop.png"
            cv2.imwrite(str(debug_path), prepared)

        tmp_path = None

        try:
            with tempfile.NamedTemporaryFile(
                suffix=".png",
                delete=False,
            ) as tmp:
                tmp_path = tmp.name

            cv2.imwrite(tmp_path, prepared)

            raw_text = client.predict(
                handle_file(tmp_path),
                api_name=api_name,
            )

            value = _extract_number(raw_text)

            print(
                f"Colab Qwen axis={axis}, rotation={rotation_name}: "
                f"raw={raw_text!r}, value={value}"
            )

            if value is not None:
                return value

        except Exception as e:
            print(
                f"Colab Qwen failed axis={axis}, "
                f"rotation={rotation_name}: {e}"
            )

        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    return None

def _read_number_ollama(
    crop: np.ndarray,
    axis: Optional[str],
    model: str = "qwen2.5vl:3b",
    ollama_url: str = "http://localhost:11434",
) -> Optional[int]:

    prompt = (
        "This image contains cadastral coordinate labels. "
        "Read the HORIZONTAL coordinate label next to the horizontal tick line. "
        "The number may be split into groups, such as '385 100'. "
        "When digit groups are on the same horizontal baseline, concatenate them into one number. "
        "Ignore the vertical label, including numbers written vertically. "
        "Ignore axis lines and map symbols. "
        "Return ONLY the full horizontal coordinate as digits, no spaces."
    )

    rotations = _rotations_for_axis(axis)
    candidates = []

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
            "keep_alive": "0s",
            "options": {
                "temperature": 0,
                "num_predict": 30,
                "num_ctx": 512,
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

            raw_text = data.get("response", "")
            value = _extract_number(raw_text)

            # Print only the cleaned number, not the raw sentence
            print(f"Ollama value axis={axis}, rotation={rotation}: {value}")

            if value is not None:
                candidates.append(value)

        except Exception as e:
            print(f"Ollama failed axis={axis}, rotation={rotation}: {e}")
            continue

    value = _extract_number(raw_text)
    print(f"Ollama value axis={axis}, rotation={rotation}: {value}")

    if value is not None:
        return value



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
    use_colab_qwen: bool = False,
    gradio_url: Optional[str] = None,
    gradio_api_name: str = "/predict",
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
        crop = _crop_roi(image, roi, pad=180)

        value = None
        if use_colab_qwen:
            if not gradio_url:
                raise ValueError("gradio_url must be provided when use_colab_qwen=True")

            value = _read_number_colab_qwen(
                crop=crop,
                axis=axis,
                gradio_url=gradio_url,
                api_name=gradio_api_name,
                debug_dir=debug_dir,
                debug_prefix=f"{axis}_{idx:02d}",
            )

        elif use_vlm and vlm_first and ollama_ready:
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