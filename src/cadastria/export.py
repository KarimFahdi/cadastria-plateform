"""Export control points as GeoJSON and write a georeferenced TIFF."""

from pathlib import Path
import json

import numpy as np
import rasterio
from rasterio.control import GroundControlPoint
from rasterio.crs import CRS
from rasterio.transform import from_gcps


DEFAULT_EPSG = 26191  # Merchich Zone 1


def build_gcp_geojson(
    control_points_result,
    name="Croisillons_GCP",
    epsg=DEFAULT_EPSG,
    coord_x_offset=0,
    coord_y_offset=0,
    source_file=None,
):
    """
    Build a GeoJSON FeatureCollection from select_control_points() output.

    pixel_y is written negative (GDAL GCP convention: y-up from top-left),
    matching the reference croisillons_gcp.geojson.

    coord_*_offset lets you restore truncated axis labels, e.g. a tick
    reading 385100 with coord_x_offset=0 stays 385100.
    """
    points = control_points_result.get("points", [])

    features = []

    for index, point in enumerate(points, start=1):
        pixel_x = float(point["pixel"]["x"])
        pixel_y = float(point["pixel"]["y"])

        coord_x = float(point["coord"]["x"]) + coord_x_offset
        coord_y = float(point["coord"]["y"]) + coord_y_offset

        features.append(
            {
                "type": "Feature",
                "id": index,
                "properties": {
                    "id": index,
                    "pixel_x": round(pixel_x, 4),
                    "pixel_y": round(-pixel_y, 4),
                    "coord_x": coord_x,
                    "coord_y": coord_y,
                    "description": f"Croisillon {index}",
                },
                "geometry": {
                    "type": "Point",
                    "coordinates": [coord_x, coord_y],
                },
            }
        )

    metadata = {
        "description": "Points de calage (GCP) pour georeferencement du plan cadastral",
        "projection": f"EPSG:{epsg}",
        "unite": "metres",
        "usage": "Georeferencement raster via GDAL - transformation affine pixel vers coordonnees reelles",
    }

    if source_file is not None:
        metadata["source"] = str(source_file)

    return {
        "type": "FeatureCollection",
        "name": name,
        "crs": {
            "type": "name",
            "properties": {"name": f"urn:ogc:def:crs:EPSG::{epsg}"},
        },
        "metadata": metadata,
        "features": features,
    }


def save_geojson(geojson, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as handle:
        json.dump(geojson, handle, indent=2, ensure_ascii=False)

    return str(path)


def _gcps_from_geojson(geojson):
    """
    Rebuild rasterio GCPs from the GeoJSON.

    row is negated back to top-down image space because the GeoJSON
    stores pixel_y y-up.
    """
    gcps = []

    for feature in geojson["features"]:
        props = feature["properties"]

        gcps.append(
            GroundControlPoint(
                row=-float(props["pixel_y"]),
                col=float(props["pixel_x"]),
                x=float(props["coord_x"]),
                y=float(props["coord_y"]),
            )
        )

    return gcps


def gcp_residuals(geojson):
    """
    Reproject each GCP through the fitted affine transform and return
    the pixel error per point. Large values mean a bad tick label.
    """
    gcps = _gcps_from_geojson(geojson)

    if len(gcps) < 3:
        return []

    transform = from_gcps(gcps)
    inverse = ~transform

    residuals = []

    for index, gcp in enumerate(gcps, start=1):
        col, row = inverse * (gcp.x, gcp.y)
        error = float(np.hypot(col - gcp.col, row - gcp.row))

        residuals.append({"id": index, "pixel_error": round(error, 3)})

    return residuals


def save_geotiff(image, geojson, path, epsg=DEFAULT_EPSG, compress="lzw"):
    """
    Write `image` as a georeferenced TIFF at its native resolution.

    IMPORTANT: pass the SAME array used for detection (the rendered page,
    not the binarized one). No resize, no crop -- pixel coordinates stay
    valid for later processing.

    `image` is expected BGR uint8 (OpenCV) or single-channel grayscale.
    """
    gcps = _gcps_from_geojson(geojson)

    if len(gcps) < 3:
        raise ValueError(
            f"Need at least 3 GCPs to fit a transform, got {len(gcps)}."
        )

    transform = from_gcps(gcps)

    array = np.asarray(image)

    if array.ndim == 2:
        bands = array[np.newaxis, :, :]
    else:
        # BGR -> RGB, then channels-first
        bands = array[:, :, ::-1].transpose(2, 0, 1)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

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
        compress=compress,
    ) as dst:
        dst.write(bands)

    return str(path)


def export_results(
    image,
    control_points_result,
    geojson_path,
    tiff_path,
    epsg=DEFAULT_EPSG,
    coord_x_offset=0,
    coord_y_offset=0,
    source_file=None,
):
    """
    One-call export: GeoJSON + GeoTIFF + residual diagnostics.
    """
    geojson = build_gcp_geojson(
        control_points_result=control_points_result,
        epsg=epsg,
        coord_x_offset=coord_x_offset,
        coord_y_offset=coord_y_offset,
        source_file=source_file,
    )

    saved_geojson = save_geojson(geojson, geojson_path)

    residuals = gcp_residuals(geojson)

    saved_tiff = None
    error = None

    try:
        saved_tiff = save_geotiff(
            image=image,
            geojson=geojson,
            path=tiff_path,
            epsg=epsg,
        )
    except ValueError as exc:
        error = str(exc)

    return {
        "geojson": saved_geojson,
        "geotiff": saved_tiff,
        "n_gcps": len(geojson["features"]),
        "residuals": residuals,
        "error": error,
    }