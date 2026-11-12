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

def remove_black_speckles(
    binary: np.ndarray,
    min_area: int = 25,
    min_width: int = 3,
    min_height: int = 3
) -> np.ndarray:
    """
    Remove small isolated black dots from a binary image.

    Input:
    - black ink = 0
    - white background = 255

    Output:
    - same format
    """

    # Make black ink become white foreground
    ink = 255 - binary

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        ink,
        connectivity=8
    )

    # Keep components that are large enough to be text/lines/ticks.
    # One lookup table indexed by label replaces a per-component scan of the
    # whole image (same result, but seconds instead of minutes on large plans).
    keep = (
        (stats[:, cv2.CC_STAT_AREA] >= min_area)
        | (stats[:, cv2.CC_STAT_WIDTH] >= min_width)
        | (stats[:, cv2.CC_STAT_HEIGHT] >= min_height)
    )
    keep[0] = False  # label 0 is the background

    lookup = np.where(keep, 255, 0).astype(ink.dtype)
    cleaned_ink = lookup[labels]

    # Convert back: black ink = 0, white background = 255
    cleaned_binary = 255 - cleaned_ink

    return cleaned_binary

def smooth_black_ink(binary: np.ndarray) -> np.ndarray:
    """
    Slightly smooth black text/lines without destroying them.
    """

    ink = 255 - binary

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))

    # Fills tiny holes/gaps and makes digits less jagged
    ink = cv2.morphologyEx(
        ink,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=1
    )

    return 255 - ink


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
        # blockSize=35,
        # C=15
        blockSize=51,
        C=10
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
    Remove isolated black dots and lightly smooth text/lines.
    """

    cleaned = remove_black_speckles(
        binary,
        min_area=25,
        min_width=4,
        min_height=4
    )

    cleaned = smooth_black_ink(cleaned)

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