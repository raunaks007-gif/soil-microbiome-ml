"""Verification tests for Punjab Soil ML Mapping v3 (10 SHC properties + anisotropic spatial ensemble)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src_ext.geospatial_pipeline import (
    AnisoSpatialKernelRegressor,
    load_punjab_shc_dataset,
    train_and_evaluate_spatial,
)
from src_ext.punjab_spatial import get_punjab_meta, get_village_summary, predict_punjab_location


def test_punjab_v3_meta_and_all_ten_properties():
    meta = get_punjab_meta()
    assert meta["model_version"] == "3.0"
    assert meta["n_unique_cards"] == 1410
    assert len(meta["targets"]) == 10
    for prop in ("pH", "EC", "OC", "P", "K", "S", "Zn", "Fe", "Mn", "Cu"):
        t = meta["targets"][prop]
        assert t["within_block_10fold_r2"] > 0.05
        assert t["test_rmse"] < t["dummy_test_rmse"]


def test_punjab_v3_runtime_prediction_ten_targets():
    villages = get_village_summary()
    v0 = villages.iloc[0]
    res = predict_punjab_location(float(v0["latitude"]), float(v0["longitude"]))
    assert res.within_footprint is True
    assert 6.5 <= res.predicted_ph <= 9.5
    assert 0.0 <= res.predicted_ec <= 2.0
    assert 0.1 <= res.predicted_oc <= 1.5
    assert res.predicted_s is not None and res.predicted_s > 0
    assert res.predicted_zn is not None and res.predicted_zn > 0
    assert res.predicted_fe is not None and res.predicted_fe > 0
    assert res.predicted_mn is not None and res.predicted_mn > 0
    assert res.predicted_cu is not None and res.predicted_cu > 0


def test_geospatial_pipeline_aniso_ensemble_and_cokriging():
    df = load_punjab_shc_dataset()
    res_p = train_and_evaluate_spatial(
        df=df,
        target_col="P",
        model_name="Adaptive Spatial Ensemble (AnisoKernel+ET+SVR)",
        validation_mode="coordinate_grouped",
        log1p_target=True,
        grid_resolution=14,
        cv_folds=3,
    )
    assert res_p.cv_metrics["r2"] > 0.50
    assert res_p.test_metrics["rmse"] < res_p.baseline_test_metrics["rmse"]
    assert res_p.interpolation_grid_df["longitude"].max() <= 75.15

    # Verify AnisoSpatialKernelRegressor standalone
    rng = np.random.default_rng(11)
    X_xy = rng.uniform(-5.0, 5.0, size=(80, 2))
    y_val = 7.0 + 0.2 * X_xy[:, 0] + rng.normal(0, 0.05, size=80)
    ak = AnisoSpatialKernelRegressor().fit(X_xy, y_val)
    assert ak.predict(X_xy[:5]).shape == (5,)
