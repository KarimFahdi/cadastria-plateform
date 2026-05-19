from pathlib import Path
import sys
import json
import logging
import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT / "src"))

from cadastrai.io_utils import load_image
from cadastrai.preprocessing import preprocess_image, save_image
from cadastrai.detection.frame_detector import detect_frame
from cadastrai.detection.tick_detector import (
    detect_axis_ticks,
    visualize_ticks,
    ticks_to_json,
)
from cadastrai.ocr.label_reader import read_tick_labels


logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


INPUT_FILE = PROJECT_ROOT / "data" / "examples" / "plan.pdf"

OUT_IMAGES = PROJECT_ROOT / "outputs" / "images"
OUT_DEBUG = PROJECT_ROOT / "outputs" / "debug"
OUT_JSON = PROJECT_ROOT / "outputs" / "json"
OUT_OCR_DEBUG = PROJECT_ROOT / "outputs" / "ocr_debug"


def save_tick_debug(image, ticks, frame_points, path):
    """Save image showing detected ticks."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    debug = visualize_ticks(
        image=image,
        ticks=ticks,
        frame_points=frame_points,
    )

    cv2.imwrite(str(path), debug)
    return str(path)


def filter_ticks_before_ocr(ticks, max_ticks_per_axis=6):
    """
    Keep the strongest tick candidates before OCR.

    This keeps the number of tick positions reasonable.
    It does NOT crop images anymore.
    """
    filtered = {}

    for axis_name, tick_list in ticks.items():
        if not tick_list:
            filtered[axis_name] = []
            continue

        candidates = sorted(
            tick_list,
            key=lambda tick: tick.strength,
            reverse=True,
        )[:max_ticks_per_axis]

        filtered[axis_name] = sorted(
            candidates,
            key=lambda tick: tick.position,
        )

    return filtered


def read_labels_for_ticks(image, ticks):
    """
    Read labels using:
    1. Ollama VLM first
    2. Tesseract fallback
    3. Regular spacing correction
    """
    OLLAMA_MODEL = "llama3.2-vision:11b"
    OLLAMA_URL = "http://localhost:11434"

    for axis_name, tick_list in ticks.items():
        if not tick_list:
            continue

        rois = [tick.label_roi for tick in tick_list]
        positions = [tick.position for tick in tick_list]

        values = read_tick_labels(
            image=image,
            rois=rois,
            positions=positions,
            axis=axis_name,
            debug_dir=OUT_OCR_DEBUG,

            # New VLM option
            use_vlm=True,
            vlm_first=True,
            ollama_model=OLLAMA_MODEL,
            ollama_url=OLLAMA_URL,

            # Previous approach kept as fallback
            use_tesseract=True,
            use_spacing=True,
        )

        print(f"{axis_name} OCR/VLM values:", values)

        for tick, value in zip(tick_list, values):
            tick.label_value = value

    return ticks


def filter_ticks_after_ocr(ticks):
    """Keep only ticks with valid coordinate labels."""
    filtered = {}

    for axis_name, tick_list in ticks.items():
        filtered[axis_name] = [
            tick for tick in tick_list
            if isinstance(tick.label_value, int)
            and 10000 <= tick.label_value <= 999999
        ]

    return filtered


def count_ticks(ticks):
    return {axis: len(items) for axis, items in ticks.items()}


def count_useful_ticks(ticks):
    return len(ticks.get("right", [])) + len(ticks.get("bottom", []))


def main():
    OUT_IMAGES.mkdir(parents=True, exist_ok=True)
    OUT_DEBUG.mkdir(parents=True, exist_ok=True)
    OUT_JSON.mkdir(parents=True, exist_ok=True)
    OUT_OCR_DEBUG.mkdir(parents=True, exist_ok=True)

    rendered_path = OUT_IMAGES / "rendered_page.png"
    binary_path = OUT_IMAGES / "binary_clean.png"
    json_path = OUT_JSON / "tick_detection.json"

    print(f"Loading input: {INPUT_FILE}")

    image = load_image(
        input_path=str(INPUT_FILE),
        output_path=str(rendered_path),
        dpi=300,
    )

    print("Preprocessing image...")
    results = preprocess_image(image)
    binary = results["cleaned"]
    save_image(binary, str(binary_path))

    print("Detecting frame...")
    frame_result = detect_frame(binary)

    if not frame_result.found:
        raise RuntimeError("Frame was not detected.")

    print("Detecting axis ticks...")
    ticks = detect_axis_ticks(
        binary=binary,
        frame_points=frame_result.points,
        min_peak_height=6,
        min_spacing=70,
    )

    # Keep only the useful cadastral coordinate axes
    ticks = {
        "right": ticks.get("right", []),
        "bottom": ticks.get("bottom", []),
    }

    debug_files = {}

    debug_files["01_raw_ticks"] = save_tick_debug(
        image=image,
        ticks=ticks,
        frame_points=frame_result.points,
        path=OUT_DEBUG / "01_raw_ticks.png",
    )

    ticks = filter_ticks_before_ocr(
        ticks=ticks,
        max_ticks_per_axis=8,
    )

    debug_files["02_before_ocr"] = save_tick_debug(
        image=image,
        ticks=ticks,
        frame_points=frame_result.points,
        path=OUT_DEBUG / "02_before_ocr.png",
    )

    print("Reading labels from ROI crops with Ollama VLM + Tesseract fallback...")
    ticks = read_labels_for_ticks(
        image=image,
        ticks=ticks,
    )

    debug_files["03_after_ocr"] = save_tick_debug(
        image=image,
        ticks=ticks,
        frame_points=frame_result.points,
        path=OUT_DEBUG / "03_after_ocr.png",
    )

    filtered_ticks = filter_ticks_after_ocr(ticks)

    debug_files["04_after_ocr_filtered"] = save_tick_debug(
        image=image,
        ticks=filtered_ticks,
        frame_points=frame_result.points,
        path=OUT_DEBUG / "04_after_ocr_filtered.png",
    )

    if count_useful_ticks(filtered_ticks) > 0:
        ticks = filtered_ticks
    else:
        print("No OCR-valid ticks found.")
        print("Keeping raw detected ticks for debugging.")

    debug_files["05_final"] = save_tick_debug(
        image=image,
        ticks=ticks,
        frame_points=frame_result.points,
        path=OUT_DEBUG / "05_final.png",
    )

    output = {
        "input": str(INPUT_FILE),
        "frame": {
            "found": frame_result.found,
            "method": frame_result.method,
            "confidence": frame_result.confidence,
            "points": frame_result.points,
            "bounding_box": frame_result.bounding_box,
        },
        "ticks": ticks_to_json(ticks),
        "debug_files": debug_files,
        "ocr_debug_dir": str(OUT_OCR_DEBUG),
        "quality_check": {
            "tick_counts": count_ticks(ticks),
            "useful_ticks": count_useful_ticks(ticks),
        },
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            output,
            f,
            indent=4,
            default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o),
        )

    print("Done.")
    print(f"JSON: {json_path}")
    print(f"Final debug: {debug_files['05_final']}")
    print(f"OCR debug folder: {OUT_OCR_DEBUG}")
    print(json.dumps(output["quality_check"], indent=4))


if __name__ == "__main__":
    main()