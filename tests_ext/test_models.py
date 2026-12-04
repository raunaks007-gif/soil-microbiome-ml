"""End-to-end training, evaluation, and registry tests for ML pipelines."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src_ext.microbiome_pipeline import train_and_evaluate_microbiome
from src_ext.model_evaluation import compute_classification_metrics, compute_regression_metrics
from src_ext.model_registry import get_registry_dataframe, load_registry, upsert_registry_entry
from src_ext.spectroscopy_pipeline import detect_spectral_columns, train_and_evaluate_spectroscopy


def test_microbiome_regression_and_classification():
    rng = np.random.default_rng(123)
    n = 60
    g1 = rng.poisson(200, size=n).astype(float)
    g2 = rng.poisson(120, size=n).astype(float)
    g3 = rng.poisson(50, size=n).astype(float)
    g4 = rng.poisson(300, size=n).astype(float)
    ph = 6.0 + 0.004 * g1 - 0.003 * g2 + rng.normal(0, 0.15, size=n)
    ph_cls = np.where(ph < 6.3, "Low", np.where(ph < 6.8, "Medium", "High"))
    studies = [f"Study_{i % 4}" for i in range(n)]

    df = pd.DataFrame(
        {
            "study_id": studies,
            "TaxonA": g1,
            "TaxonB": g2,
            "TaxonC": g3,
            "TaxonD": g4,
            "pH": ph,
            "ph_class": ph_cls,
        }
    )

    res_reg = train_and_evaluate_microbiome(
        df,
        target_col="pH",
        group_col="study_id",
        normalization="clr",
        model_name="Ridge",
        use_pca=False,
        cv_folds=3,
    )
    assert res_reg.task_type == "regression"
    assert res_reg.n_train + res_reg.n_test == n
    assert "r2" in res_reg.test_metrics

    res_cls = train_and_evaluate_microbiome(
        df,
        target_col="ph_class",
        group_col="study_id",
        normalization="relative_abundance",
        model_name="RandomForest",
        cv_folds=3,
    )
    assert res_cls.task_type == "classification"
    assert "accuracy" in res_cls.test_metrics
    assert len(res_cls.predictions_df) == res_cls.n_test


def test_spectroscopy_auto_detect_and_training():
    rng = np.random.default_rng(7)
    n = 48
    wls = np.linspace(400, 2400, 40)
    soc = rng.uniform(0.2, 2.5, size=n)
    spectra = np.array([0.4 - 0.05 * s * np.exp(-((wls - 1900) / 300) ** 2) + 0.01 * rng.normal(size=40) for s in soc])
    df = pd.DataFrame(spectra, columns=[f"scan_visnir.{int(w)}_ref" for w in wls])
    df["OC_pct"] = soc
    df["country"] = [f"Country_{i % 5}" for i in range(n)]

    spec_cols, parsed_wls = detect_spectral_columns(df)
    assert len(spec_cols) == 40
    assert parsed_wls[0] == 400.0

    res = train_and_evaluate_spectroscopy(
        df,
        spectral_cols=spec_cols,
        wavelengths=parsed_wls,
        target_col="OC_pct",
        group_col="country",
        model_name="PLSR",
        n_pls_components=5,
        cv_folds=3,
    )
    assert res.test_metrics["r2"] is not None
    assert "ci95_low" in res.predictions_df.columns
    assert res.wavelength_importance_df.shape[0] == 40


def test_metrics_and_registry_persistence(tmp_path):
    reg = compute_regression_metrics([1.0, 2.0, 3.0, 4.0], [1.1, 1.9, 3.2, 3.8], n_features=1)
    assert reg["r2"] > 0.95 and reg["adjusted_r2"] > 0.9

    cls = compute_classification_metrics(["A", "B", "A", "B"], ["A", "B", "B", "B"])
    assert cls["accuracy"] == 0.75
    assert len(cls["confusion_matrix"]) == 2

    reg_path = tmp_path / "reg.json"
    upsert_registry_entry(
        {
            "run_id": "test_run_1",
            "module": "spectroscopy",
            "stage": "Improved (v2)",
            "model_name": "SVR",
            "target": "pH",
            "task_type": "regression",
            "validation_method": "GroupKFold",
            "cv_metrics": {"r2": 0.61},
            "test_metrics": reg,
            "is_leakage_free": True,
        },
        path=reg_path,
    )
    loaded = load_registry(reg_path)
    assert len(loaded) == 1
    df_r = get_registry_dataframe(reg_path)
    assert df_r.iloc[0]["model_name"] == "SVR"
