from pathlib import Path
import cv2
import numpy as np


def draw_detected_frame(image: np.ndarray, frame_result, output_path: str) -> None:
    """
    Draw detected frame on the original image and save debug output.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    debug = image.copy()

    if frame_result.found and frame_result.points is not None:
        points = np.array(frame_result.points, dtype=np.int32)

        cv2.polylines(
            debug,
            [points],
            isClosed=True,
            color=(0, 0, 255),
            thickness=4
        )

        labels = ["TL", "TR", "BR", "BL"]

        for label, point in zip(labels, points):
            x, y = point
            cv2.circle(debug, (x, y), 8, (255, 0, 0), -1)
            cv2.putText(
                debug,
                label,
                (x + 10, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 0, 0),
                2
            )

        text = f"Frame found | method={frame_result.method} | confidence={frame_result.confidence:.2f}"
    else:
        text = "Frame not found"

    cv2.putText(
        debug,
        text,
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        2
    )

    cv2.imwrite(str(output_path), debug)