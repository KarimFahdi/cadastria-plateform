from pathlib import Path

from cadastria.export import export_results


def run_georeferencing(pdf_path: str, out_dir: str, image, control_points_result,
                       epsg: int = 26191, coord_x_offset: int = 0,
                       coord_y_offset: int = 0) -> dict:
    """
    Write GCP GeoJSON + native-CRS GeoTIFF + residual diagnostics.

    `image` MUST be the rendered RGB page (same array frame/tick detection ran on),
    not the binary — pixel coords must match the control-point space.
    `control_points_result` is the dict returned by select_control_points().
    """
    pdf_path = Path(pdf_path)
    out = Path(out_dir)
    name = "_".join(pdf_path.stem.split())

    geojson_path = out / "geo" / f"{name}_croisillons_gcp.geojson"
    tiff_path    = out / "geo" / f"{name}_georef.tif"
    geojson_path.parent.mkdir(parents=True, exist_ok=True)

    if not control_points_result.get("ok"):
        return {
            "status": "skipped",
            "reason": control_points_result.get("reason", "no valid control points"),
            "result": {"n_gcps": len(control_points_result.get("points", []))},
            "artifacts": {},
        }

    export = export_results(
        image=image,
        control_points_result=control_points_result,
        geojson_path=str(geojson_path),
        tiff_path=str(tiff_path),
        epsg=epsg,
        coord_x_offset=coord_x_offset,
        coord_y_offset=coord_y_offset,
        source_file=pdf_path.name,
    )

    status = "ok" if export.get("geotiff") and export.get("error") is None else "failed"

    return {
        "status": status,
        "result": {
            "n_gcps": export["n_gcps"],
            "residuals": export["residuals"],
            "error": export["error"],
            "epsg": epsg,
        },
        "artifacts": {
            "geojson": export["geojson"],
            "geotiff": export["geotiff"],
        },
    }