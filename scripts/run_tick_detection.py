from pathlib import Path
import sys
import json
import logging
import cv2
import os
import numpy as np
from huggingface_hub import login

hf_token = os.getenv("HF_TOKEN")
if hf_token:
    login(token=hf_token)
else:
    print("HF_TOKEN not found. Skipping Hugging Face login.")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT / "src"))

from cadastria.io_utils import load_image
from cadastria.preprocessing import preprocess_image, save_image
from cadastria.detection.frame_detector import detect_frame
from cadastria.detection.tick_detector import (
    detect_axis_ticks,
    visualize_ticks,
    ticks_to_json,
)
from cadastria.ocr.label_reader import read_tick_labels

GRADIO_URL = "https://c690181bcbfb86aa9e.gradio.live"

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

files = [
    "plan.pdf",
    "plan.pdf",
    "plan.pdf",
    "plan.pdf",
    "plan.pdf",
    "plan.pdf",
    "plan.pdf",
    "plan.pdf"
         ]
INPUT_FILE = PROJECT_ROOT / "data" / "examples" / files[5]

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
            # Use Colab Qwen instead of local Ollama
            use_colab_qwen=True,
            gradio_url=GRADIO_URL,
            gradio_api_name="/predict",
            # Disable local VLM while using Colab
            use_vlm=False,
            # Keep these off while debugging
            use_spacing=False,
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

def repair_axis_ocr_values(
    ticks,
    allowed_steps=(50, 100),
    tolerance=2,
):
    """
    Correct OCR outliers using regular coordinate spacing.

    Example:
    OCR gives [97300, 97350, 385100]
    If positions are regularly spaced, and the first two imply step=50,
    the third value is replaced by the expected value.

    Vertical axes:
        left/right values usually decrease from top to bottom.

    Horizontal axes:
        bottom/top values usually increase from left to right.
    """
    repaired = {}

    for axis_name, tick_list in ticks.items():
        if len(tick_list) < 3:
            repaired[axis_name] = tick_list
            continue

        tick_list = sorted(tick_list, key=lambda tick: tick.position)

        values = [tick.label_value for tick in tick_list]
        positions = [float(tick.position) for tick in tick_list]

        known = [
            i for i, value in enumerate(values)
            if isinstance(value, int)
        ]

        if len(known) < 2:
            repaired[axis_name] = tick_list
            continue

        # horizontal axis: values increase with position
        # vertical axis: values decrease with position
        if axis_name in ("left", "right"):
            direction = -1
        else:
            direction = 1

        position_diffs = [
            positions[i + 1] - positions[i]
            for i in range(len(positions) - 1)
            if positions[i + 1] > positions[i]
        ]

        if not position_diffs:
            repaired[axis_name] = tick_list
            continue

        median_pixel_step = float(np.median(position_diffs))

        if median_pixel_step <= 0:
            repaired[axis_name] = tick_list
            continue

        best_model = None
        best_score = -1
        best_error = float("inf")

        # Try every pair of OCR values as possible correct anchors.
        for i in known:
            for j in known:
                if i == j:
                    continue

                tick_delta = round(
                    (positions[j] - positions[i]) / median_pixel_step
                )

                if tick_delta == 0:
                    continue

                observed_delta = values[j] - values[i]

                for step in allowed_steps:
                    expected_delta = direction * tick_delta * step
                    error = abs(observed_delta - expected_delta)

                    if error > tolerance:
                        continue

                    score = 0
                    total_error = 0

                    for k in known:
                        k_delta = round(
                            (positions[k] - positions[i]) / median_pixel_step
                        )

                        predicted = values[i] + direction * k_delta * step
                        err = abs(values[k] - predicted)

                        if err <= tolerance:
                            score += 1
                            total_error += err

                    if score > best_score or (
                        score == best_score and total_error < best_error
                    ):
                        best_score = score
                        best_error = total_error
                        best_model = {
                            "ref_index": i,
                            "ref_value": values[i],
                            "step": step,
                            "direction": direction,
                            "median_pixel_step": median_pixel_step,
                        }

        # Need at least 2 consistent OCR values to repair the axis.
        if best_model is None or best_score < 2:
            repaired[axis_name] = tick_list
            continue

        ref_i = best_model["ref_index"]
        ref_value = best_model["ref_value"]
        step = best_model["step"]
        direction = best_model["direction"]
        median_pixel_step = best_model["median_pixel_step"]

        print(
            f"{axis_name}: repairing OCR with step={step}, "
            f"direction={direction}, inliers={best_score}/{len(known)}"
        )

        for k, tick in enumerate(tick_list):
            tick_delta = round(
                (positions[k] - positions[ref_i]) / median_pixel_step
            )

            predicted = int(ref_value + direction * tick_delta * step)

            current = tick.label_value

            if current is None:
                tick.label_value = predicted
                print(f"{axis_name} tick {k}: filled None -> {predicted}")
                continue

            if isinstance(current, int) and abs(current - predicted) > step:
                print(
                    f"{axis_name} tick {k}: corrected "
                    f"{current} -> {predicted}"
                )
                tick.label_value = predicted

        repaired[axis_name] = tick_list

    return repaired


def count_ticks(ticks):
    return {axis: len(items) for axis, items in ticks.items()}


def count_useful_ticks(ticks):
    return sum(len(items) for items in ticks.values())


def main():
    OUT_IMAGES.mkdir(parents=True, exist_ok=True)
    OUT_DEBUG.mkdir(parents=True, exist_ok=True)
    OUT_JSON.mkdir(parents=True, exist_ok=True)
    if os.path.exists(OUT_OCR_DEBUG):
        import shutil
        shutil.rmtree(OUT_OCR_DEBUG)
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
        min_peak_height=4,
        min_spacing=60,
    )

    ticks = {
        "right": ticks.get("right", []),
        "bottom": ticks.get("bottom", []),
        "left": ticks.get("left", []),
        "top": ticks.get("top", []),
    }

    debug_files = {}

    debug_files["raw_ticks"] = save_tick_debug(
        image=image,
        ticks=ticks,
        frame_points=frame_result.points,
        path=OUT_DEBUG / "0raw_ticks.png",
    )

    ticks = filter_ticks_before_ocr(
        ticks=ticks,
        max_ticks_per_axis=8,
    )

    print("Reading labels from ROI crops with Ollama VLM")
    ticks = read_labels_for_ticks(
        image=cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR),
        ticks=ticks,
    )

    ticks = repair_axis_ocr_values(
    ticks=ticks,
    allowed_steps=(10, 20, 50, 100),
    tolerance=2,
)

    filtered_ticks = filter_ticks_after_ocr(ticks)

    if count_useful_ticks(filtered_ticks) > 0:
        ticks = filtered_ticks
    else:
        print("No OCR-valid ticks found.")
        print("Keeping raw detected ticks for debugging.")

    debug_files["final"] = save_tick_debug(
        image=image,
        ticks=ticks,
        frame_points=frame_result.points,
        path=OUT_DEBUG / "final.png",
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
    print(f"Final debug: {debug_files['final']}")
    print(f"OCR debug folder: {OUT_OCR_DEBUG}")
    print(json.dumps(output["quality_check"], indent=4))


if __name__ == "__main__":
    main()