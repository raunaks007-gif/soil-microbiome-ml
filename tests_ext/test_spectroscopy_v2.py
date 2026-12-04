"""Verification tests for Spectroscopy v2 (Vis-NIR & MIR OSSL models + pipeline)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src_ext.spectroscopy_pipeline import (
    LocalSpectralMBLRegressor,
    SpectralPreprocessor,
    detect_spectral_columns,
    train_and_evaluate_spectroscopy,
)
from src_ext.visnir_predict import (
    get_mir_meta,
    get_visnir_meta,
    predict_soil_from_spectra,
)


def test_spectroscopy_v2_metadata_and_generalization_bounds():
    vis_meta = get_visnir_meta()
    mir_meta = get_mir_meta()

    assert vis_meta["model_version"] == "2.0"
    assert mir_meta["model_version"] == "2.0"
    assert vis_meta["n_total_aligned_spectra"] >= 3500
    assert mir_meta["n_total_aligned_spectra"] >= 3500

    for target in ("pH", "OC_pct", "clay_pct", "sand_pct"):
        vt = vis_meta["targets"][target]
        mt = mir_meta["targets"][target]
        assert vt["country_cv_r2"] > 0.40
        assert vt["country_test_r2"] > 0.50
        assert vt["within_lib_5cv_r2"] > 0.70
        assert mt["country_cv_r2"] > 0.75
        assert mt["country_test_r2"] > 0.75
        assert mt["within_lib_5cv_r2"] > 0.88


def test_mir_saved_model_inference_and_bounds():
    demo = pd.read_csv("models_ext/mir_india_demo_spectra.csv").set_index("sample_id")
    truth = pd.read_csv("models_ext/mir_india_demo_truth.csv").set_index("sample_id")
    res = predict_soil_from_spectra(demo)
    assert len(res.predictions) == len(demo)
    ph_err = []
    for p in res.predictions:
        assert 2.5 <= p.predicted_ph <= 11.0
        assert 0.0 <= p.predicted_oc_pct <= 25.0
        assert 0.0 <= p.predicted_clay_pct <= 100.0
        assert 0.0 <= p.predicted_sand_pct <= 100.0
        ph_err.append(abs(p.predicted_ph - float(truth.loc[p.sample_id, "actual_pH"])))
    assert float(np.mean(ph_err)) < 0.75


def test_spectroscopy_pipeline_multi_deriv_and_ensemble():
    rng = np.random.default_rng(7)
    n, p = 75, 45
    wls = np.linspace(400.0, 2400.0, p)
    signal = np.outer(rng.uniform(4.5, 8.5, n), np.exp(-((wls - 1400.0) / 350.0) ** 2))
    noise = rng.normal(0.0, 0.01, size=(n, p))
    X = np.clip(0.6 - 0.15 * signal + noise, 0.05, 0.95)
    cols = [f"scan_visnir.{int(w)}_ref" for w in wls]
    df = pd.DataFrame(X, columns=cols)
    df["pH"] = 5.0 + 3.0 * np.mean(signal, axis=1) + rng.normal(0, 0.08, n)
    df["country"] = [f"C{i % 6}" for i in range(n)]

    spec_cols, parsed_wls = detect_spectral_columns(df)
    res = train_and_evaluate_spectroscopy(
        df=df,
        spectral_cols=spec_cols,
        wavelengths=parsed_wls,
        target_col="pH",
        group_col="country",
        model_name="Spectral Ensemble (SVR+Ridge+XGB+MBL)",
        convert_to_absorbance=True,
        derivative="multi",
        test_size=0.25,
        cv_folds=4,
    )
    assert res.test_metrics["r2"] > 0.70
    assert len(res.wavelength_importance_df) == len(spec_cols)

    prep = SpectralPreprocessor(convert_to_absorbance=True, derivative="multi")
    out = prep.fit_transform(X)
    assert out.shape == (n, 3 * p)
    mbl = LocalSpectralMBLRegressor(k_neighbors=25, n_pca=10).fit(out, df["pH"].to_numpy())
    assert mbl.predict(out[:5]).shape == (5,)
