from pathlib import Path

from cadastria.runners.frame_runner import run_frame_detection
from cadastria.runners.tick_runner import run_tick_detection
from cadastria.runners.georef_runner import run_georeferencing


def process_pdf(pdf_path: str, out_dir: str, gradio_url: str, dpi: int = 300,
                epsg: int = 26191, coord_x_offset: int = 0,
                coord_y_offset: int = 0) -> dict:
    """
    Full pipeline: PDF path -> georeferenced GeoTIFF + GCP GeoJSON.
    Platform entrypoint. Returns a JSON-serializable status dict
    (plus artifact paths). Raises only on unrecoverable I/O errors.
    """
    if not Path(pdf_path).exists():
        raise FileNotFoundError(pdf_path)

    # Stage 1 — frame (renders + binarizes once, reused downstream)
    frame = run_frame_detection(pdf_path, out_dir, dpi=dpi)
    if not frame["result"]["found"]:
        return {"status": "failed", "stage": "frame", "detail": frame["result"],
                "artifacts": frame["artifacts"]}

    # Stage 2 — ticks + OCR + control points (reuse image/binary/frame)
    ticks = run_tick_detection(
        pdf_path, out_dir, gradio_url=gradio_url, dpi=dpi,
        image=frame["image"], binary=frame["binary"], frame=frame["frame"],
    )

    # Stage 3 — georeference using the RENDERED page (frame["image"])
    georef = run_georeferencing(
        pdf_path, out_dir,
        image=frame["image"],
        control_points_result=ticks["control_points"],
        epsg=epsg, coord_x_offset=coord_x_offset, coord_y_offset=coord_y_offset,
    )

    return {
        "status": georef["status"],
        "stage": "georef",
        "frame": frame["result"],
        "ticks": ticks["result"]["quality_check"],
        "georef": georef["result"],
        "artifacts": {**frame["artifacts"], **ticks["artifacts"], **georef["artifacts"]},
    }