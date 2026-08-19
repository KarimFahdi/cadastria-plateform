from pathlib import Path

from cadastria.io_utils import load_image
from cadastria.preprocessing import preprocess_image, save_image, save_debug_figure


def run_preprocessing(pdf_path: str, out_dir: str, dpi: int = 300) -> dict:
    """Render PDF -> binary. Returns in-memory image + binary and artifact paths."""
    pdf_path = Path(pdf_path)
    out = Path(out_dir)
    name = "_".join(pdf_path.stem.split())

    rendered = out / "images" / f"{name}_rendered_page.png"
    binary_p = out / "images" / f"{name}_binary_clean.png"
    debug_p  = out / "debug"  / f"{name}_preprocessing_debug.png"
    for p in (rendered, binary_p, debug_p):
        p.parent.mkdir(parents=True, exist_ok=True)

    image = load_image(input_path=str(pdf_path), output_path=str(rendered), dpi=dpi)
    results = preprocess_image(image)
    binary = results["cleaned"]
    save_image(binary, str(binary_p))
    save_debug_figure(
        original=image,
        gray=results["gray"],
        binary=results["binary"],
        cleaned=results["cleaned"],
        output_path=str(debug_p),
    )

    return {
        "image": image,
        "binary": binary,
        "results": results,
        "artifacts": {"rendered": str(rendered), "binary": str(binary_p), "debug": str(debug_p)},
    }