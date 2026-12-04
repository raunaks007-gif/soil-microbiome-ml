"""Train and validate Punjab (Amritsar / Ajnala) Spatial Soil Interpolation Models.

Uses 1,410 unique anonymized Soil Health Card records parsed from
data_ext/punjab_shc/Punjab(1).tar.gz (origin: soilhealth.dac.gov.in).

Evaluates strictly with:
  1. Within-Block 5-Fold Spatial CV (nearby fields inside Ajnala footprint)
  2. Strict Unseen-Village Holdout CV (extrapolation across village boundaries)
Saves KNN spatial interpolators, BallTree distance OOD threshold (5.0 km),
and village summary statistics into models_ext/.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.neighbors import BallTree, KNeighborsRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SHC_CSV = PROJECT_ROOT / "data_ext" / "punjab_shc" / "punjab_amritsar_shc.csv"
MODELS_EXT = PROJECT_ROOT / "models_ext"
MODELS_EXT.mkdir(parents=True, exist_ok=True)

EARTH_RADIUS_KM = 6371.0088


def main() -> None:
    df = pd.read_csv(SHC_CSV).drop_duplicates(subset=["sample_no"]).reset_index(drop=True)
    coords_deg = df[["latitude", "longitude"]].to_numpy(dtype=float)
    coords_rad = np.radians(coords_deg)
    villages = df["village"].to_numpy()

    tree = BallTree(coords_rad, metric="haversine")

    targets = ["pH", "EC", "OC", "P", "K"]
    models = {}
    metrics = {}

    for tcol in targets:
        y = df[tcol].to_numpy(dtype=float)
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        gkf = GroupKFold(n_splits=len(np.unique(villages)))

        est = KNeighborsRegressor(n_neighbors=15, weights="distance", metric="haversine")

        oof_kf = np.zeros_like(y)
        for tr, va in kf.split(coords_rad):
            m = KNeighborsRegressor(n_neighbors=15, weights="distance", metric="haversine")
            m.fit(coords_rad[tr], y[tr])
            oof_kf[va] = m.predict(coords_rad[va])

        oof_vg = np.zeros_like(y)
        for tr, va in gkf.split(coords_rad, y, villages):
            m = KNeighborsRegressor(n_neighbors=15, weights="distance", metric="haversine")
            m.fit(coords_rad[tr], y[tr])
            oof_vg[va] = m.predict(coords_rad[va])

        est.fit(coords_rad, y)
        models[tcol] = est
        metrics[tcol] = {
            "within_block_5fold_r2": round(float(r2_score(y, oof_kf)), 4),
            "within_block_5fold_rmse": round(float(np.sqrt(mean_squared_error(y, oof_kf))), 4),
            "within_block_5fold_mae": round(float(mean_absolute_error(y, oof_kf)), 4),
            "unseen_village_r2": round(float(r2_score(y, oof_vg)), 4),
            "unseen_village_rmse": round(float(np.sqrt(mean_squared_error(y, oof_vg))), 4),
            "mean": round(float(y.mean()), 4),
            "std": round(float(y.std()), 4),
            "min": round(float(y.min()), 4),
            "max": round(float(y.max()), 4),
        }
        print(
            f"Punjab {tcol:3s} | Within-Block R2={metrics[tcol]['within_block_5fold_r2']:.3f} "
            f"RMSE={metrics[tcol]['within_block_5fold_rmse']:.3f} | "
            f"Unseen-Village R2={metrics[tcol]['unseen_village_r2']:.3f}"
        )

    village_summary = (
        df.groupby("village")
        .agg(
            n_cards=("sample_no", "count"),
            latitude=("latitude", "mean"),
            longitude=("longitude", "mean"),
            pH=("pH", "mean"),
            EC=("EC", "mean"),
            OC=("OC", "mean"),
            P=("P", "mean"),
            K=("K", "mean"),
            S=("S", "mean"),
            Zn=("Zn", "mean"),
            Fe=("Fe", "mean"),
            Mn=("Mn", "mean"),
            Cu=("Cu", "mean"),
        )
        .reset_index()
        .sort_values("n_cards", ascending=False)
    )
    village_summary.to_csv(MODELS_EXT / "punjab_village_summary.csv", index=False)

    joblib.dump({"models": models, "ball_tree": tree, "coords_deg": coords_deg}, MODELS_EXT / "punjab_spatial.joblib", compress=3)
    meta = {
        "dataset": "Punjab Soil Health Card GPS Archive (Amritsar / Ajnala Block)",
        "source": "https://github.com/deepanshu-yadav/soil_data_analysis (origin: soilhealth.dac.gov.in)",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_unique_cards": int(len(df)),
        "n_villages": int(df["village"].nunique()),
        "district": "Amritsar",
        "block": "Ajnala",
        "lat_bounds": [round(float(df["latitude"].min()), 5), round(float(df["latitude"].max()), 5)],
        "lon_bounds": [round(float(df["longitude"].min()), 5), round(float(df["longitude"].max()), 5)],
        "max_reliable_radius_km": 5.0,
        "earth_radius_km": EARTH_RADIUS_KM,
        "targets": metrics,
        "note": "High accuracy holds ONLY within the mapped Ajnala block footprint (<= 5 km from nearest card). Extrapolation outside Ajnala or across unseen villages is explicitly flagged.",
    }
    (MODELS_EXT / "punjab_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Saved models_ext/punjab_spatial.joblib, punjab_village_summary.csv, punjab_meta.json")


if __name__ == "__main__":
    main()
