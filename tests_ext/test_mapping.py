"""Spatial mapping, leakage prevention, GeoJSON/Shapefile, and Plotly map tests."""

from __future__ import annotations

import io
import json
import struct
import zipfile

import numpy as np
import pandas as pd

from src_ext.geospatial_pipeline import (
    load_geospatial_input,
    train_and_evaluate_spatial,
)
from src_ext.visualization import plot_spatial_soil_map


def _build_minimal_shapefile_zip(points: list[tuple[float, float, float]]) -> io.BytesIO:
    """Construct a valid Point ESRI .shp + .dbf zip archive in memory for testing."""
    # SHP body: 100-byte header + records
    shp_records = bytearray()
    for idx, (lon, lat, ph) in enumerate(points, 1):
        rec_hdr = struct.pack(">II", idx, 10)  # 10 words = 20 bytes
        rec_body = struct.pack("<idd", 1, lon, lat)
        shp_records.extend(rec_hdr + rec_body)
    file_len_words = (100 + len(shp_records)) // 2
    shp_hdr = struct.pack(
        ">IIIIIII", 9994, 0, 0, 0, 0, 0, file_len_words
    ) + struct.pack(
        "<IIdddddddd",
        1000,
        1,
        min(p[0] for p in points),
        min(p[1] for p in points),
        0.0,
        0.0,
        max(p[0] for p in points),
        max(p[1] for p in points),
        0.0,
        0.0,
    )
    # Fix SHP header byte order (<II + bounding box = 72 bytes, total 100 bytes)
    shp_hdr = bytearray(100)
    struct.pack_into(">II", shp_hdr, 0, 9994, 0)
    struct.pack_into(">I", shp_hdr, 24, file_len_words)
    struct.pack_into("<II", shp_hdr, 28, 1000, 1)

    # DBF: 1 float field 'pH' len 8
    n_rec = len(points)
    hdr_len = 32 + 32 + 1
    rec_len = 1 + 8
    dbf_hdr = bytearray(32)
    struct.pack_into("<B3BH", dbf_hdr, 0, 3, 26, 12, 3, 0)
    struct.pack_into("<IHH", dbf_hdr, 4, n_rec, hdr_len, rec_len)
    fdesc = bytearray(32)
    fdesc[:2] = b"pH"
    fdesc[11] = ord("N")
    fdesc[16] = 8
    fdesc[17] = 2
    dbf_body = bytearray()
    for _, _, ph in points:
        dbf_body.extend(b" " + f"{ph:8.2f}".encode("latin1"))

    mem = io.BytesIO()
    with zipfile.ZipFile(mem, "w") as zf:
        zf.writestr("soil.shp", bytes(shp_hdr) + bytes(shp_records))
        zf.writestr("soil.dbf", bytes(dbf_hdr) + bytes(fdesc) + b"\r" + bytes(dbf_body))
    mem.seek(0)
    mem.name = "soil_points.zip"
    return mem


def test_geojson_and_shapefile_zip_loading():
    gj = json.dumps(
        {
            "type": "FeatureCollection",
            "features": [
                {"type": "Feature", "geometry": {"type": "Point", "coordinates": [74.8, 31.7]}, "properties": {"pH": 7.8}},
                {"type": "Feature", "geometry": {"type": "Point", "coordinates": [75.1, 31.4]}, "properties": {"pH": 8.1}},
            ],
        }
    ).encode("utf-8")
    gj_buf = io.BytesIO(gj)
    gj_buf.name = "pts.geojson"
    df_gj = load_geospatial_input(gj_buf)
    assert len(df_gj) == 2
    assert set(["latitude", "longitude", "pH"]).issubset(df_gj.columns)

    shp_zip = _build_minimal_shapefile_zip([(74.82, 31.73, 7.6), (74.89, 31.81, 8.1)])
    df_shp = load_geospatial_input(shp_zip)
    assert len(df_shp) == 2
    assert abs(df_shp.iloc[0]["latitude"] - 31.73) < 1e-4
    assert abs(df_shp.iloc[1]["pH"] - 8.1) < 1e-2


def test_coordinate_grouped_spatial_prevents_replicate_leakage_and_maps():
    rng = np.random.default_rng(9)
    # 20 unique GPS spots repeated 3 times each = 60 rows
    base_lat = np.linspace(31.65, 31.90, 20)
    base_lon = np.linspace(74.75, 75.00, 20)
    rows = []
    for i in range(20):
        for rep in range(3):
            rows.append(
                {
                    "latitude": float(base_lat[i]),
                    "longitude": float(base_lon[i]),
                    "pH": float(7.2 + 1.5 * (base_lat[i] - 31.65) + rng.normal(0, 0.08)),
                    "village": f"Village_{i}",
                }
            )
    df = pd.DataFrame(rows)

    res = train_and_evaluate_spatial(
        df,
        target_col="pH",
        model_name="ExtraTrees",
        validation_mode="coordinate_grouped",
        grid_resolution=12,
        max_reliable_km=3.0,
        test_size=0.25,
        cv_folds=4,
    )
    assert res.n_unique_coords == 20
    # Verify ZERO coordinate overlap between train (observed_df) and untouched test (predicted_test_df)
    tr_coords = set(zip(res.observed_df["latitude"].round(5), res.observed_df["longitude"].round(5)))
    te_coords = set(zip(res.predicted_test_df["latitude"].round(5), res.predicted_test_df["longitude"].round(5)))
    assert len(tr_coords.intersection(te_coords)) == 0

    pt_types = set(res.interpolation_grid_df["point_type"].unique())
    assert pt_types.issubset({"Interpolated region", "Missing data region"})

    fig = plot_spatial_soil_map(
        res.observed_df, res.predicted_test_df, res.interpolation_grid_df, target_label="pH"
    )
    assert len(fig.data) >= 2
