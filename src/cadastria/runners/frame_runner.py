from pathlib import Path
import json

from cadastria.io_utils import load_image
from cadastria.preprocessing import preprocess_image, save_image
from cadastria.detection.frame_detector import detect_frame
from cadastria.visualization import draw_detected_frame


def run_frame_detection(pdf_path: str, out_dir: str, dpi: int = 300,
                        image=None, binary=None) -> dict:
    """Detect the cadastral frame. Reuses image/binary if passed in."""
    pdf_path = Path(pdf_path)
    out = Path(out_dir)
    name = "_".join(pdf_path.stem.split())

    rendered = out / "images" / f"{name}_rendered_page.png"
    binary_p = out / "images" / f"{name}_binary_clean.png"
    debug_p  = out / "debug"  / f"{name}_frame_detection_debug.png"
    json_p   = out / "json"   / f"{name}_frame_detection.json"
    for p in (rendered, binary_p, debug_p, json_p):
        p.parent.mkdir(parents=True, exist_ok=True)

    if image is None:
        image = load_image(str(pdf_path), str(rendered), dpi=dpi)
    if binary is None:
        binary = preprocess_image(image)["cleaned"]
        save_image(binary, str(binary_p))

    frame = detect_frame(binary)
    draw_detected_frame(image=image, frame_result=frame, output_path=str(debug_p))

    result = {
        "input_file": pdf_path.name,
        "found": frame.found,
        "method": frame.method,
        "confidence": frame.confidence,
        "points": frame.points,
        "bounding_box": frame.bounding_box,
    }
    json_p.write_text(json.dumps(result, indent=4), encoding="utf-8")

    return {
        "result": result,
        "frame": frame,
        "image": image,
        "binary": binary,
        "artifacts": {"rendered": str(rendered), "binary": str(binary_p),
                      "debug": str(debug_p), "json": str(json_p)},
    }