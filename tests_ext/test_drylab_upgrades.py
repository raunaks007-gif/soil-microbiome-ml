"""Tests for dry-lab upgrades: Microbiome guilds, Local MBL spectroscopy, Smart Sampling, Fertilizer dose."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src_ext.fertilizer import calculate_fertilizer_dose
from src_ext.geospatial_pipeline import train_and_evaluate_spatial
from src_ext.microbiome_ph_predict import predict_soil_ph_from_microbiome
from src_ext.microbiome_pipeline import (
    ECOLOGICAL_FEATURE_NAMES,
    EcologicalDiversityExtractor,
    PrevalenceFilter,
    compute_microbiome_ecological_summary,
    infer_microbiome_features,
    train_and_evaluate_microbiome,
)
from src_ext.model_evaluation import assess_model_reliability
from src_ext.model_interpretation import _resolve_pipeline_feature_names
from src_ext.model_registry import export_model_comparison_csv
from src_ext.spectroscopy_pipeline import LocalSpectralMBLRegressor


def test_ecological_diversity_and_guilds():
    df = pd.DataFrame(
        {
            "sample_id": ["S1", "S2"],
            "Bradyrhizobium": [100.0, 0.0],
            "Pseudomonas": [100.0, 200.0],
            "Nitrospira": [50.0, 10.0],
            "Acidibacter": [0.0, 90.0],
            "Halomonas": [50.0, 0.0],
        }
    )
    feats = ["Bradyrhizobium", "Pseudomonas", "Nitrospira", "Acidibacter", "Halomonas"]
    ext = EcologicalDiversityExtractor(feature_names=feats).fit(df[feats].to_numpy())
    out = ext.transform(df[feats].to_numpy())
    assert out.shape == (2, len(ECOLOGICAL_FEATURE_NAMES))
    # Richness row 0 = 4, row 1 = 3
    assert out[0, 0] == 4.0 and out[1, 0] == 3.0

    eco_df = compute_microbiome_ecological_summary(df, feats)
    assert "guild_n_fixers_pct" in eco_df.columns
    assert eco_df.loc[0, "guild_n_fixers_pct"] > eco_df.loc[1, "guild_n_fixers_pct"]


def test_local_spectral_mbl_regressor():
    rng = np.random.default_rng(10)
    wls = np.linspace(400, 2400, 30)
    z1 = rng.normal(size=(95, 1))
    z2 = rng.normal(size=(95, 1))
    X = z1 * np.sin(wls / 400.0) + z2 * np.cos(wls / 500.0) + 0.02 * rng.normal(size=(95, 30))
    y = 6.5 + 0.8 * z1.ravel() - 0.5 * z2.ravel()
    X_tr, X_te = X[:80], X[80:]
    y_tr, y_te = y[:80], y[80:]

    mbl = LocalSpectralMBLRegressor(k_neighbors=30, n_pca=10, ridge_alpha=2.0).fit(X_tr, y_tr)
    preds = mbl.predict(X_te)
    assert preds.shape == (15,)
    corr = float(np.corrcoef(y_te, preds)[0, 1])
    assert corr > 0.85


def test_fertilizer_dose_calculator_math():
    # Low OC & P & K soil -> +25% boost on Wheat (120, 60, 30 -> 150, 75, 37.5 kg nutrient/ha)
    rec = calculate_fertilizer_dose(crop="Wheat", ph=8.7, ec=1.0, oc_pct=0.25, n_kg_ha=180.0, p_kg_ha=8.0, k_kg_ha=90.0)
    assert rec.target_n_kg_ha == 150.0
    assert rec.target_p2o5_kg_ha == 75.0
    assert rec.target_k2o_kg_ha == 37.5
    assert rec.dap_kg_ha > 150.0 and rec.urea_kg_ha > 200.0 and rec.mop_kg_ha > 50.0
    assert any("High pH" in n for n in rec.soil_amendment_notes)


def test_spatial_recommended_sampling_sites_and_varying_uncertainty():
    rng = np.random.default_rng(21)
    n_u = 25
    lats = np.linspace(31.6, 31.9, n_u)
    lons = np.linspace(74.7, 75.0, n_u)
    df = pd.DataFrame(
        {
            "latitude": lats,
            "longitude": lons,
            "pH": 7.5 + 1.2 * (lats - 31.6) + rng.normal(0, 0.1, size=n_u),
        }
    )
    res = train_and_evaluate_spatial(
        df, target_col="pH", model_name="ExtraTrees", grid_resolution=14, max_reliable_km=5.0
    )
    assert not res.recommended_samples_df.empty
    assert {"priority_rank", "latitude", "longitude", "uncertainty_std"}.issubset(
        res.recommended_samples_df.columns
    )
    # ExtraTrees ensemble uncertainty must vary spatially (not identically constant)
    assert float(res.interpolation_grid_df["uncertainty_std"].std()) > 0.0


def test_microbiome_fixes_reliability_and_export(tmp_path):
    # Non-microbial chemistry columns excluded from automatic abundance predictors
    df_meta = pd.DataFrame({"sample_id": ["a"], "study_id": ["S1"], "pH": [7.1], "SOC": [0.5], "N": [200], "Nitrospira": [10]})
    assert infer_microbiome_features(df_meta, "pH", "study_id") == ["Nitrospira"]

    # PrevalenceFilter fits strictly on train
    pf = PrevalenceFilter(min_prevalence=0.5, min_keep=1).fit(np.array([[10, 0], [5, 0], [0, 0], [2, 1]]))
    assert pf.transform(np.array([[10, 9]])).shape == (1, 1)

    # Reliability classification checks
    assert assess_model_reliability("regression", {"r2": 0.6}, {"r2": 0.65, "rmse": 0.4}, {"rmse": 0.9}, 200, 50, True) == "Validated within tested domain"
    assert assess_model_reliability("regression", {"r2": 0.4}, {"r2": -1.2, "rmse": 1.5}, {"rmse": 0.9}, 55, 5, True) == "Insufficient data"
    assert assess_model_reliability("regression", {"r2": 0.5}, {"r2": -0.8, "rmse": 1.2}, {"rmse": 0.9}, 100, 30, True, distribution_shift_flag=True) == "Distribution shift detected"

    # Resolved names keep PCA distinct from taxonomy
    rng = np.random.default_rng(42)
    df_tr = pd.DataFrame({f"Taxon_{i}": rng.poisson(30, 40) for i in range(8)})
    df_tr["study_id"] = [f"St{i % 4}" for i in range(40)]
    df_tr["pH"] = 7.0 + rng.normal(0, 0.3, 40)
    res_pca = train_and_evaluate_microbiome(df_tr, "pH", group_col="study_id", use_pca=True, n_pca_components=3, cv_folds=3)
    resolved = _resolve_pipeline_feature_names(res_pca.pipeline, [f"Taxon_{i}" for i in range(8)])
    assert all(n.startswith("PCA_Component_") for n in resolved)

    # Export CSV works cleanly
    out_csv = export_model_comparison_csv(out_csv=tmp_path / "model_comparison.csv")
    assert out_csv.exists()

    # Saved microbiome-only pH predictor ignores extra non-microbial columns cleanly
    sm = pd.read_csv("data_ext/sample/sample_microbiome.csv").head(5)
    pred_res = predict_soil_ph_from_microbiome(sm)
    assert len(pred_res.predictions) == 5
    assert "Validated within tested domain" in pred_res.reliability_status
    pred_v2 = predict_soil_ph_from_microbiome(sm, version="v2")
    assert "Limited validation" in pred_v2.reliability_status
