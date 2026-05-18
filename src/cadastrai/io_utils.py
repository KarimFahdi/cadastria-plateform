from pathlib import Path
import fitz  # PyMuPDF
import cv2
import numpy as np


def pdf_to_image(pdf_path: str, output_path: str, dpi: int = 300) -> np.ndarray:
    """
    Convert the first page of a PDF to an image and save it.
    Returns the image as an OpenCV BGR image.
    """
    pdf_path = Path(pdf_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(pdf_path)
    page = doc[0]

    zoom = dpi / 72
    matrix = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=matrix, alpha=False)

    pix.save(str(output_path))

    image = cv2.imread(str(output_path))

    if image is None:
        raise ValueError(f"Could not read generated image: {output_path}")

    return image


def load_image(input_path: str, output_path: str | None = None, dpi: int = 300) -> np.ndarray:
    """
    Load an image file or convert a PDF to image.
    """
    input_path = Path(input_path)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    suffix = input_path.suffix.lower()

    if suffix == ".pdf":
        if output_path is None:
            output_path = "outputs/images/rendered_page.png"

        return pdf_to_image(input_path, output_path, dpi=dpi)

    image = cv2.imread(str(input_path))

    if image is None:
        raise ValueError(f"Could not read image: {input_path}")

    return image