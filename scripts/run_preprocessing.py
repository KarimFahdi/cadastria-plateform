from pathlib import Path
import sys

# Allow Python to find the src/ package
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT / "src"))

from cadastrai.io_utils import load_image
from cadastrai.preprocessing import (
    preprocess_image,
    save_image,
    save_debug_figure
)


def main():
    input_path = PROJECT_ROOT / "data" / "examples" / "plan.pdf"

    rendered_path = PROJECT_ROOT / "outputs" / "images" / "rendered_page.png"
    binary_path = PROJECT_ROOT / "outputs" / "images" / "binary_clean.png"
    debug_path = PROJECT_ROOT / "outputs" / "debug" / "preprocessing_debug.png"

    print(f"Loading input: {input_path}")

    image = load_image(
        input_path=str(input_path),
        output_path=str(rendered_path),
        dpi=300
    )

    print("Running preprocessing...")

    results = preprocess_image(image)

    save_image(results["cleaned"], str(binary_path))

    save_debug_figure(
        original=image,
        gray=results["gray"],
        binary=results["binary"],
        cleaned=results["cleaned"],
        output_path=str(debug_path)
    )

    print("Done.")
    print(f"Rendered image saved to: {rendered_path}")
    print(f"Binary image saved to:   {binary_path}")
    print(f"Debug image saved to:    {debug_path}")


if __name__ == "__main__":
    main()