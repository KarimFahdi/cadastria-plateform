from pathlib import Path
import sys
import json

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT / "src"))

from cadastrai.io_utils import load_image
from cadastrai.preprocessing import preprocess_image, save_image
from cadastrai.detection.frame_detector import detect_frame
from cadastrai.visualization import draw_detected_frame


def main():
    input_path = PROJECT_ROOT / "data" / "examples" / "sample_plan.pdf"

    rendered_path = PROJECT_ROOT / "outputs" / "images" / "rendered_page.png"
    binary_path = PROJECT_ROOT / "outputs" / "images" / "binary_clean.png"

    debug_frame_path = PROJECT_ROOT / "outputs" / "debug" / "frame_detection_debug.png"
    json_path = PROJECT_ROOT / "outputs" / "json" / "frame_detection.json"

    print(f"Loading input: {input_path}")

    image = load_image(
        input_path=str(input_path),
        output_path=str(rendered_path),
        dpi=300
    )

    print("Preprocessing image...")

    results = preprocess_image(image)
    binary = results["cleaned"]

    save_image(binary, str(binary_path))

    print("Detecting cadastral frame...")

    frame_result = detect_frame(binary)

    draw_detected_frame(
        image=image,
        frame_result=frame_result,
        output_path=str(debug_frame_path)
    )

    json_path.parent.mkdir(parents=True, exist_ok=True)

    output = {
        "found": frame_result.found,
        "method": frame_result.method,
        "confidence": frame_result.confidence,
        "points": frame_result.points,
        "bounding_box": frame_result.bounding_box
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=4)

    print("Done.")
    print(f"Debug image saved to: {debug_frame_path}")
    print(f"JSON saved to:        {json_path}")
    print(json.dumps(output, indent=4))


if __name__ == "__main__":
    main()