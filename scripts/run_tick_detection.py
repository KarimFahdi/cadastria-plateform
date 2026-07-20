from pathlib import Path
import sys
import json
import logging
import cv2
import os
import numpy as np
from huggingface_hub import login
from dotenv import load_dotenv
load_dotenv()

GRADIO_URL = os.getenv("GRADIO_URL", "")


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
from cadastria.control_points import select_control_points, visualize_control_points
from cadastria.export import export_results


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
INPUT_FILE = PROJECT_ROOT / "data" / "examples" / files[0]

OUT_IMAGES = PROJECT_ROOT / "outputs" / "images"
OUT_DEBUG = PROJECT_ROOT / "outputs" / "debug"
OUT_JSON = PROJECT_ROOT / "outputs" / "json"
OUT_OCR_DEBUG = PROJECT_ROOT / "outputs" / "ocr_debug"
OUT_GEO = PROJECT_ROOT / "outputs" / "geo"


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
            gradio_api_name="/read_axis_number",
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

def keep_regular_ticks(ticks, tol=3):
    """
    Keep only ticks that lie on a single evenly-spaced grid.

    Logic:
    1. Find the dominant spacing = most common pairwise gap (within tol).
    2. For each tick, try it as an anchor and count how many other ticks
       fall on anchor + k*spacing (within tol).
    3. Keep the largest such consistent group; discard everything else.
    """
    result = {}
    for axis_name, tick_list in ticks.items():
        if len(tick_list) < 3:
            result[axis_name] = tick_list
            continue

        tl = sorted(tick_list, key=lambda t: t.position)
        pos = [float(t.position) for t in tl]

        # 1. dominant spacing = most frequent gap between any two ticks
        gaps = []
        for i in range(len(pos)):
            for j in range(i + 1, len(pos)):
                gaps.append(pos[j] - pos[i])

        best_spacing = None
        best_gap_votes = 0
        for g in gaps:
            if g < tol:
                continue
            votes = sum(1 for other in gaps if abs(other - g) <= tol)
            if votes > best_gap_votes:
                best_gap_votes = votes
                best_spacing = g

        if best_spacing is None:
            result[axis_name] = tl
            continue

        # 2. best grid: anchor each tick, keep those on anchor + k*spacing
        best_group = []
        for anchor in pos:
            group = [
                t for t, p in zip(tl, pos)
                if abs(round((p - anchor) / best_spacing) * best_spacing
                       - (p - anchor)) <= tol
            ]
            if len(group) > len(best_group):
                best_group = group

        result[axis_name] = best_group
    return result

def drop_incoherent_axes(
    ticks,
    tol=2,
    min_inliers=2,
    allowed_steps=(10, 20, 50, 100, 200, 500, 1000),
    max_grid_gap=10,
):
    """
    Minimal number-only filter.

    Keeps an axis only if the OCR numbers can form a plausible cadastral
    arithmetic progression such as:

        95800, 95820, 95840
        385180, 385200, 385220

    It removes hallucinated values that do not fit the sequence.
    """

    kept = {}

    for axis_name, tick_list in ticks.items():

        # Keep only ticks with integer OCR values
        valid_ticks = [
            t for t in tick_list
            if isinstance(t.label_value, int)
        ]

        if len(valid_ticks) < min_inliers:
            print(f"{axis_name}: dropped, not enough OCR numbers")
            kept[axis_name] = []
            continue

        # Important: remove duplicated values before computing progression
        nums = sorted(set(t.label_value for t in valid_ticks))

        if len(nums) < min_inliers:
            print(f"{axis_name}: dropped, only duplicated OCR values {nums}")
            kept[axis_name] = []
            continue

        best_step = None
        best_inlier_values = set()

        for anchor in nums:
            for step in allowed_steps:
                inliers = set()

                for n in nums:
                    delta = n - anchor
                    k = round(delta / step)
                    error = abs(delta - k * step)

                    # max_grid_gap avoids accepting impossible gaps like
                    # 95800 and 385200 on the same axis
                    if error <= tol and abs(k) <= max_grid_gap:
                        inliers.add(n)

                if len(inliers) > len(best_inlier_values):
                    best_inlier_values = inliers
                    best_step = step

        if len(best_inlier_values) < min_inliers:
            print(
                f"{axis_name}: dropped, no coherent number sequence. "
                f"values={nums}"
            )
            kept[axis_name] = []
            continue

        print(
            f"{axis_name}: kept with step={best_step}, "
            f"inliers={sorted(best_inlier_values)}"
        )

        # Keep only ticks whose OCR value belongs to the best sequence
        filtered = [
            t for t in valid_ticks
            if t.label_value in best_inlier_values
        ]

        # Minimal duplicate handling:
        # same coordinate value should appear only once on the same axis.
        # Since we are not using positions, keep the strongest tick.
        unique = {}

        for t in filtered:
            v = t.label_value

            if v not in unique:
                unique[v] = t
            else:
                if t.strength > unique[v].strength:
                    unique[v] = t

        kept[axis_name] = list(unique.values())

    return kept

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

    # ticks = repair_axis_ocr_values(
    #     ticks=ticks,
    #     allowed_steps=(10, 20, 50, 100),
    #     tolerance=2,
    # )
    
    ticks = drop_incoherent_axes(
        ticks=ticks,
        tol=2,
        min_inliers=2,
        allowed_steps=(10, 20, 50, 100, 200, 500, 1000),
        max_grid_gap=10,
    )

    ticks = keep_regular_ticks(ticks, tol=5)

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

    control_points = select_control_points(
        ticks=ticks,
        frame_points=frame_result.points,
        min_points=3,
        max_points=4,
    )
    debug_files["control_points"] = visualize_control_points(
        image=image,
        control_points_result=control_points,
        path=OUT_DEBUG / "control_points.png",
        ticks=ticks,
        frame_points=frame_result.points,
        show_labels=True,
    )

    export = export_results(
        image=image,
        control_points_result=control_points,
        geojson_path=OUT_GEO / "croisillons_gcp.geojson",
        tiff_path=OUT_GEO / "plan_georef.tif",
        epsg=26191,
        source_file=INPUT_FILE.name,
    )

    print("Export:", json.dumps(export, indent=4))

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
        "control_points": control_points,
        "debug_files": debug_files,
        "ocr_debug_dir": str(OUT_OCR_DEBUG),
        "export": export,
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