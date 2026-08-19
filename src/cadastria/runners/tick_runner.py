from pathlib import Path
import os
import shutil
import cv2
import numpy as np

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


# ---------------------------------------------------------------------------
# helpers (logic identical to original run_tick_detection.py)
# ---------------------------------------------------------------------------

def _save_tick_debug(image, ticks, frame_points, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    debug = visualize_ticks(image=image, ticks=ticks, frame_points=frame_points)
    cv2.imwrite(str(path), debug)
    return str(path)


def filter_ticks_before_ocr(ticks, max_ticks_per_axis=6):
    filtered = {}
    for axis_name, tick_list in ticks.items():
        if not tick_list:
            filtered[axis_name] = []
            continue
        candidates = sorted(tick_list, key=lambda t: t.strength, reverse=True)[:max_ticks_per_axis]
        filtered[axis_name] = sorted(candidates, key=lambda t: t.position)
    return filtered


def read_labels_for_ticks(image, ticks, gradio_url, ocr_debug_dir):
    for axis_name, tick_list in ticks.items():
        if not tick_list:
            continue
        rois = [t.label_roi for t in tick_list]
        positions = [t.position for t in tick_list]
        values = read_tick_labels(
            image=image, rois=rois, positions=positions, axis=axis_name,
            debug_dir=str(ocr_debug_dir),
            use_colab_qwen=True,
            gradio_url=gradio_url,
            gradio_api_name="/read_axis_number",
            use_vlm=False,
            use_spacing=False,
        )
        print(f"{axis_name} OCR/VLM values:", values)
        for tick, value in zip(tick_list, values):
            v = str(value).strip().upper()
            tick.label_value = int(v) if v.isdigit() else None
    return ticks


def filter_ticks_after_ocr(ticks):
    filtered = {}
    for axis_name, tick_list in ticks.items():
        filtered[axis_name] = [
            t for t in tick_list
            if isinstance(t.label_value, int) and 10000 <= t.label_value <= 999999
        ]
    return filtered


def keep_regular_ticks(ticks, tol=3):
    result = {}
    for axis_name, tick_list in ticks.items():
        if len(tick_list) < 3:
            result[axis_name] = tick_list
            continue
        tl = sorted(tick_list, key=lambda t: t.position)
        pos = [float(t.position) for t in tl]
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
        best_group = []
        for anchor in pos:
            group = [
                t for t, p in zip(tl, pos)
                if abs(round((p - anchor) / best_spacing) * best_spacing - (p - anchor)) <= tol
            ]
            if len(group) > len(best_group):
                best_group = group
        result[axis_name] = best_group
    return result


def drop_incoherent_axes(ticks, tol=2, min_inliers=2,
                         allowed_steps=(10, 20, 50, 100, 200, 500, 1000),
                         max_grid_gap=10):
    kept = {}
    for axis_name, tick_list in ticks.items():
        valid_ticks = [t for t in tick_list if isinstance(t.label_value, int)]
        if len(valid_ticks) < min_inliers:
            print(f"{axis_name}: dropped, not enough OCR numbers")
            kept[axis_name] = []
            continue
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
                    if error <= tol and abs(k) <= max_grid_gap:
                        inliers.add(n)
                if len(inliers) > len(best_inlier_values):
                    best_inlier_values = inliers
                    best_step = step
        if len(best_inlier_values) < min_inliers:
            print(f"{axis_name}: dropped, no coherent number sequence. values={nums}")
            kept[axis_name] = []
            continue
        print(f"{axis_name}: kept with step={best_step}, inliers={sorted(best_inlier_values)}")
        filtered = [t for t in valid_ticks if t.label_value in best_inlier_values]
        unique = {}
        for t in filtered:
            v = t.label_value
            if v not in unique or t.strength > unique[v].strength:
                unique[v] = t
        kept[axis_name] = list(unique.values())
    return kept


def count_ticks(ticks):
    return {axis: len(items) for axis, items in ticks.items()}


def count_useful_ticks(ticks):
    return sum(len(items) for items in ticks.values())


# ---------------------------------------------------------------------------
# runner
# ---------------------------------------------------------------------------

def run_tick_detection(pdf_path: str, out_dir: str, gradio_url: str, dpi: int = 300,
                       image=None, binary=None, frame=None) -> dict:
    """Detect ticks, read labels via Colab Qwen, select control points."""
    pdf_path = Path(pdf_path)
    out = Path(out_dir)
    name = "_".join(pdf_path.stem.split())

    out_images = out / "images"
    out_debug = out / "debug"
    out_json = out / "json"
    out_ocr_debug = out / "ocr_debug" / name
    for p in (out_images, out_debug, out_json):
        p.mkdir(parents=True, exist_ok=True)
    if out_ocr_debug.exists():
        shutil.rmtree(out_ocr_debug)
    out_ocr_debug.mkdir(parents=True, exist_ok=True)

    rendered_path = out_images / f"{name}_rendered_page.png"
    binary_path = out_images / f"{name}_binary_clean.png"
    json_path = out_json / f"{name}_tick_detection.json"

    if image is None:
        image = load_image(str(pdf_path), str(rendered_path), dpi=dpi)
    if binary is None:
        binary = preprocess_image(image)["cleaned"]
        save_image(binary, str(binary_path))
    if frame is None:
        frame = detect_frame(binary)
    if not frame.found:
        raise RuntimeError("Frame was not detected.")

    ticks = detect_axis_ticks(
        binary=binary, frame_points=frame.points,
        min_peak_height=4, min_spacing=60,
    )
    ticks = {
        "right": ticks.get("right", []),
        "bottom": ticks.get("bottom", []),
        "left": ticks.get("left", []),
        "top": ticks.get("top", []),
    }

    debug_files = {}
    debug_files["raw_ticks"] = _save_tick_debug(
        image=image, ticks=ticks, frame_points=frame.points,
        path=out_debug / f"{name}_0raw_ticks.png",
    )

    ticks = filter_ticks_before_ocr(ticks, max_ticks_per_axis=8)

    def _dbg(tag, ticks):
        print(f"[{tag}]", {a: [t.label_value for t in ts] for a, ts in ticks.items()})

    ticks = read_labels_for_ticks(
        image=cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR),
        ticks=ticks, gradio_url=gradio_url, ocr_debug_dir=out_ocr_debug,
    )
    _dbg("after_ocr", ticks)

    ticks = drop_incoherent_axes(
        ticks=ticks, tol=2, min_inliers=2,
        allowed_steps=(10, 20, 50, 100, 200, 500, 1000), max_grid_gap=10,
    )
    _dbg("after_drop_incoherent", ticks)

    ticks = keep_regular_ticks(ticks, tol=5)
    _dbg("after_keep_regular", ticks)

    filtered_ticks = filter_ticks_after_ocr(ticks)
    if count_useful_ticks(filtered_ticks) > 0:
        ticks = filtered_ticks
    else:
        print("No OCR-valid ticks found. Keeping raw detected ticks for debugging.")

    debug_files["final"] = _save_tick_debug(
        image=image, ticks=ticks, frame_points=frame.points,
        path=out_debug / f"{name}_final.png",
    )

    control_points = select_control_points(
        ticks=ticks, frame_points=frame.points, min_points=3, max_points=4,
    )
    if not control_points.get("ok"):
        avail = control_points.get("available", {})
        print(f"[georef-skip] {control_points.get('reason')} "
            f"(x_ticks={avail.get('x_ticks')}, y_ticks={avail.get('y_ticks')})")
        
    debug_files["control_points"] = visualize_control_points(
        image=image, control_points_result=control_points,
        path=out_debug / f"{name}_control_points.png",
        ticks=ticks, frame_points=frame.points, show_labels=True,
    )

    result = {
        "input": pdf_path.name,
        "frame": {
            "found": frame.found, "method": frame.method,
            "confidence": frame.confidence, "points": frame.points,
            "bounding_box": frame.bounding_box,
        },
        "ticks": ticks_to_json(ticks),
        "control_points": control_points,
        "debug_files": debug_files,
        "ocr_debug_dir": str(out_ocr_debug),
        "quality_check": {
            "tick_counts": count_ticks(ticks),
            "useful_ticks": count_useful_ticks(ticks),
        },
    }

    import json
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=4,
                  default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))

    return {
        "result": result,
        "ticks": ticks,
        "control_points": control_points,
        "rendered_path": str(rendered_path),
        "artifacts": {"json": str(json_path), **debug_files, "ocr_debug": str(out_ocr_debug)},
    }