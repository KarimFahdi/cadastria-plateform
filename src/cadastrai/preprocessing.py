from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """
    Convert BGR image to grayscale.
    """
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def denoise_image(gray: np.ndarray) -> np.ndarray:
    """
    Light denoising while preserving lines and text.
    """
    return cv2.medianBlur(gray, 3)


def adaptive_binarize(gray: np.ndarray) -> np.ndarray:
    """
    Convert image to black and white using adaptive thresholding.

    Output:
    - black lines/text = 0
    - white background = 255
    """
    binary = cv2.adaptiveThreshold(
        gray,
        maxValue=255,
        adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        thresholdType=cv2.THRESH_BINARY,
        blockSize=35,
        C=15
    )

    return binary


def otsu_binarize(gray: np.ndarray) -> np.ndarray:
    """
    Alternative binarization method using Otsu thresholding.
    Useful for clean scans.
    """
    _, binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    return binary


def clean_binary(binary: np.ndarray) -> np.ndarray:
    """
    Remove tiny noise while keeping cadastral lines.
    """
    kernel = np.ones((2, 2), np.uint8)

    cleaned = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        kernel,
        iterations=1
    )

    return cleaned


def save_image(image: np.ndarray, output_path: str) -> None:
    """
    Save an image to disk.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), image)


def save_debug_figure(
    original: np.ndarray,
    gray: np.ndarray,
    binary: np.ndarray,
    cleaned: np.ndarray,
    output_path: str
) -> None:
    """
    Save a debug figure showing each preprocessing step.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    original_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(1, 4, figsize=(18, 6))

    axes[0].imshow(original_rgb)
    axes[0].set_title("Original")

    axes[1].imshow(gray, cmap="gray")
    axes[1].set_title("Grayscale")

    axes[2].imshow(binary, cmap="gray")
    axes[2].set_title("Adaptive threshold")

    axes[3].imshow(cleaned, cmap="gray")
    axes[3].set_title("Clean binary")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def preprocess_image(image: np.ndarray) -> dict:
    """
    Full preprocessing pipeline.
    """
    gray = to_grayscale(image)
    denoised = denoise_image(gray)
    binary = adaptive_binarize(denoised)
    cleaned = clean_binary(binary)

    return {
        "gray": gray,
        "denoised": denoised,
        "binary": binary,
        "cleaned": cleaned
    }