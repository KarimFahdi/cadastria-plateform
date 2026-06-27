from pathlib import Path
import sys
import json

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT / "src"))

from cadastria.io_utils import load_image
from cadastria.preprocessing import preprocess_image, save_image
from cadastria.detection.frame_detector import detect_frame
from cadastria.visualization import draw_detected_frame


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
# INPUT_FILE = PROJECT_ROOT / "data" / "examples" / files[2]

def safe_name(path: Path) -> str:
    """
    Create a clean filename from the PDF name.
    Example: 'plan.pdf' -> 'plan'
    """
    return "_".join(path.stem.split())


def main():
    
    for file in files:
        INPUT_FILE = PROJECT_ROOT / "data" / "examples" / file
        input_path = Path(INPUT_FILE)
        print(input_path)

        if not input_path.exists():
            print(f"File not found: {input_path}")
            return

        if input_path.suffix.lower() != ".pdf":
            print(f"Input file must be a PDF: {input_path}")
            return

        name = safe_name(input_path)

        rendered_path = PROJECT_ROOT / "outputs" / "images" / f"{name}_rendered_page.png"
        binary_path = PROJECT_ROOT / "outputs" / "images" / f"{name}_binary_clean.png"

        debug_frame_path = PROJECT_ROOT / "outputs" / "debug" / f"{name}_frame_detection_debug.png"
        json_path = PROJECT_ROOT / "outputs" / "json" / f"{name}_frame_detection.json"

        rendered_path.parent.mkdir(parents=True, exist_ok=True)
        binary_path.parent.mkdir(parents=True, exist_ok=True)
        debug_frame_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.parent.mkdir(parents=True, exist_ok=True)

        print("=" * 80)
        print(f"Processing: {input_path.name}")

        try:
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

            output = {
                "input_file": input_path.name,
                "found": frame_result.found,
                "method": frame_result.method,
                "confidence": frame_result.confidence,
                "points": frame_result.points,
                "bounding_box": frame_result.bounding_box
            }

            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(output, f, indent=4)

            print("Done.")
            print(f"Rendered image saved to: {rendered_path}")
            print(f"Binary image saved to:   {binary_path}")
            print(f"Debug image saved to:    {debug_frame_path}")
            print(f"JSON saved to:           {json_path}")
            print(json.dumps(output, indent=4))

        except Exception as e:
            error_output = {
                "input_file": input_path.name,
                "found": False,
                "error": str(e)
            }

            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(error_output, f, indent=4)

            print(f"Error while processing {input_path.name}: {e}")
            print(f"Error JSON saved to: {json_path}")


if __name__ == "__main__":
    main()