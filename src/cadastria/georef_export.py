"""Raster outputs of a georeferencing: north-up GeoTIFF and web-map overlay."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.crs import CRS
from rasterio.transform import Affine
from rasterio.warp import Resampling, calculate_default_transform, reproject

from cadastria.georef_axes import GeorefModel, apply_homography

# Lambert conformal conic zones used by the Moroccan cadastre (Merchich datum).
ZONES = {
    26191: "Zone 1 - Nord Maroc",
    26192: "Zone 2 - Sud Maroc",
    26194: "Zone 3 - Sahara Nord",
    26195: "Zone 4 - Sahara Sud",
}
DEFAULT_EPSG = 26191
WEB_MERCATOR = 3857


def write_image(path, image: np.ndarray, params=None) -> str:
    """
    Save an image, also when the path holds accented characters.

    ``cv2.imwrite`` silently fails on such paths on Windows, so the image is
    encoded in memory and written with Python.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    ok, buffer = cv2.imencode(path.suffix, image, params or [])
    if not ok:
        raise RuntimeError(f"Could not encode image: {path.name}")

    path.write_bytes(buffer.tobytes())
    return str(path)


def read_image(path) -> np.ndarray:
    """Load an image file as BGR, also from a path with accented characters."""
    data = np.frombuffer(Path(path).read_bytes(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Could not load image: {Path(path).name}")
    return image


def to_latlon(x: float, y: float, epsg: int) -> tuple[float, float]:
    """Projected coordinates -> (latitude, longitude) in WGS 84."""
    lon, lat = Transformer.from_crs(epsg, 4326, always_xy=True).transform(x, y)
    return float(lat), float(lon)


def rectify(image: np.ndarray, pixel_to_world, max_side: int | None = None):
    """
    Resample the page into a north-up raster in ground coordinates.

    The pixel -> world homography also straightens the rotation and slight
    keystone of the scan, so the result needs no rotation terms.

    max_side : cap on the output's longest side, for light previews. None
               keeps the ground size of a source pixel.

    Returns (raster, mask, transform): the raster (same channels as the
    input), a uint8 mask that is 255 where the page has data, and the affine
    transform of the raster (upper-left corner convention).
    """
    height, width = image.shape[:2]
    model = GeorefModel(pixel_to_world)

    corners = model.to_world([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    x_min, y_min = corners.min(axis=0)
    x_max, y_max = corners.max(axis=0)

    native = float(np.mean(model.metres_per_pixel([width / 2.0, height / 2.0])))
    pixel_size = native

    if max_side is not None:
        pixel_size = max(native, max(x_max - x_min, y_max - y_min) / float(max_side))

    source = image
    shrink = np.eye(3)
    factor = pixel_size / native

    if factor > 1.5:
        # Shrink first with area averaging: thin lines survive, no aliasing.
        source = cv2.resize(image, None, fx=1.0 / factor, fy=1.0 / factor, interpolation=cv2.INTER_AREA)
        offset = (factor - 1.0) / 2.0
        shrink = np.array([[factor, 0.0, offset], [0.0, factor, offset], [0.0, 0.0, 1.0]])

    out_width = int(np.ceil((x_max - x_min) / pixel_size)) + 1
    out_height = int(np.ceil((y_max - y_min) / pixel_size)) + 1

    world_to_out = np.array(
        [
            [1.0 / pixel_size, 0.0, -x_min / pixel_size],
            [0.0, -1.0 / pixel_size, y_max / pixel_size],
            [0.0, 0.0, 1.0],
        ]
    )
    matrix = world_to_out @ model.matrix @ shrink

    white = (255, 255, 255) if source.ndim == 3 else 255
    raster = cv2.warpPerspective(
        source,
        matrix,
        (out_width, out_height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=white,
    )
    mask = cv2.warpPerspective(
        np.full(source.shape[:2], 255, dtype=np.uint8),
        matrix,
        (out_width, out_height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    # Output index (0, 0) is a pixel centre; rasterio wants the pixel corner.
    transform = Affine(pixel_size, 0.0, x_min - pixel_size / 2.0, 0.0, -pixel_size, y_max + pixel_size / 2.0)
    return raster, mask, transform


def write_geotiff(path, raster: np.ndarray, transform: Affine, epsg: int) -> str:
    """Write a BGR (or single-band) raster as a compressed, tiled GeoTIFF."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if raster.ndim == 2:
        bands = raster[np.newaxis, :, :]
        extra = {}
    else:
        bands = np.ascontiguousarray(raster[:, :, ::-1].transpose(2, 0, 1))
        extra = {"photometric": "RGB"}

    with rasterio.open(
        str(path),
        "w",
        driver="GTiff",
        height=bands.shape[1],
        width=bands.shape[2],
        count=bands.shape[0],
        dtype=bands.dtype,
        crs=CRS.from_epsg(epsg),
        transform=transform,
        compress="deflate",
        tiled=True,
        **extra,
    ) as dst:
        dst.write(bands)

    return str(path)


def write_web_overlay(path, raster: np.ndarray, mask: np.ndarray, transform: Affine, epsg: int,
                      keep_paper: bool = False) -> dict:
    """
    Reproject a north-up raster to Web Mercator and save it as a PNG ready to
    be laid over a web map.

    keep_paper : False makes the paper transparent so only the ink shows;
                 True keeps the sheet as scanned (white paper, black ink) and
                 leaves transparency to the map's opacity setting.

    Returns the geographic bounds {"south", "west", "north", "east"}.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if raster.ndim == 2:
        raster = cv2.cvtColor(raster, cv2.COLOR_GRAY2BGR)

    height, width = raster.shape[:2]
    left, top = transform.c, transform.f
    right = left + width * transform.a
    bottom = top + height * transform.e

    src_crs = CRS.from_epsg(epsg)
    dst_crs = CRS.from_epsg(WEB_MERCATOR)
    dst_transform, dst_width, dst_height = calculate_default_transform(
        src_crs, dst_crs, width, height, left, bottom, right, top
    )

    if keep_paper:
        # The whole sheet stays visible; only what lies outside the page is clear.
        alpha = mask.copy()
    else:
        # Ink is opaque, paper fades out.
        gray = cv2.cvtColor(raster, cv2.COLOR_BGR2GRAY).astype(np.int16)
        alpha = np.clip((250 - gray) * 4, 0, 255).astype(np.uint8)
        alpha[mask == 0] = 0

    layers = [raster[:, :, 2], raster[:, :, 1], raster[:, :, 0], alpha]  # R, G, B, A
    warped = np.zeros((4, dst_height, dst_width), dtype=np.uint8)

    for index, layer in enumerate(layers):
        reproject(
            source=np.ascontiguousarray(layer),
            destination=warped[index],
            src_transform=transform,
            src_crs=src_crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            resampling=Resampling.bilinear,
        )

    bgra = np.dstack([warped[2], warped[1], warped[0], warped[3]])
    write_image(path, bgra)

    merc_left, merc_top = dst_transform.c, dst_transform.f
    merc_right = merc_left + dst_width * dst_transform.a
    merc_bottom = merc_top + dst_height * dst_transform.e

    to_geo = Transformer.from_crs(WEB_MERCATOR, 4326, always_xy=True)
    west, south = to_geo.transform(merc_left, merc_bottom)
    east, north = to_geo.transform(merc_right, merc_top)

    return {"south": float(south), "west": float(west), "north": float(north), "east": float(east)}


def world_points(pixel_to_world, points) -> np.ndarray:
    """Convenience wrapper: pixel points -> ground coordinates."""
    return apply_homography(pixel_to_world, points)
