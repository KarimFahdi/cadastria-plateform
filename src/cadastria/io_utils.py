from pathlib import Path
# import fitz  # PyMuPDF
import pymupdf as fitz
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

def _compute_safe_dpi(page, requested_dpi=300, max_pixels=60_000_000, max_side=8000):
    """
    Compute a safe DPI so the rendered page does not become too huge.

    max_pixels limits total pixels.
    max_side limits width/height.
    """
    width_in = page.rect.width / 72.0
    height_in = page.rect.height / 72.0

    dpi_by_pixels = (max_pixels / (width_in * height_in)) ** 0.5
    dpi_by_side = min(max_side / width_in, max_side / height_in)

    safe_dpi = min(requested_dpi, dpi_by_pixels, dpi_by_side)

    # Avoid going too low
    safe_dpi = max(40, safe_dpi)

    return int(safe_dpi)


def load_image(
    input_path: str,
    output_path: str | None = None,
    dpi: int = 300,
    page_index: int = 0,
    max_pixels: int = 60_000_000,
    max_side: int = 8000,
):
    """
    Load an image or render the first page of a PDF safely.

    For PDFs:
    - renders only page_index, default = first page
    - automatically lowers DPI if the page is too large
    - returns an OpenCV BGR image
    """
    input_path = Path(input_path)

    if not input_path.exists():
        raise FileNotFoundError(f"File not found: {input_path}")

    if input_path.suffix.lower() == ".pdf":
        doc = fitz.open(str(input_path))

        if page_index < 0 or page_index >= len(doc):
            raise ValueError(
                f"Invalid page_index={page_index}. PDF has {len(doc)} pages."
            )

        page = doc.load_page(page_index)

        safe_dpi = _compute_safe_dpi(
            page=page,
            requested_dpi=dpi,
            max_pixels=max_pixels,
            max_side=max_side,
        )

        zoom = safe_dpi / 72.0
        matrix = fitz.Matrix(zoom, zoom)

        pix = page.get_pixmap(
            matrix=matrix,
            alpha=False,
            colorspace=fitz.csRGB,
        )

        image_rgb = np.frombuffer(
            pix.samples,
            dtype=np.uint8,
        ).reshape(pix.height, pix.width, pix.n)

        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

        print(
            f"Rendered PDF page {page_index + 1}/{len(doc)} "
            f"at {safe_dpi} DPI: {pix.width}x{pix.height}px"
        )

        if output_path is not None:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(output_path), image_bgr)

        return image_bgr

    image = cv2.imread(str(input_path), cv2.IMREAD_COLOR)

    if image is None:
        raise RuntimeError(f"Could not load image: {input_path}")

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), image)

    return image