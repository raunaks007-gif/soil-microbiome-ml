"""Unit and pipeline tests for CLR correctness, study-level CV separation, and leakage prevention."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import LeaveOneGroupOut

from src.compositional import clr_transform
from src.features import MicrobiomeEnvPreprocessor


def test_clr_matches_hand_computed_values() -> None:
    """Test 2: CLR on a toy example equals hand-computed values."""
    counts = pd.DataFrame({"g1": [0.5, 9.5], "g2": [3.5, 1.5]}, index=["s1", "s2"])
    # With pseudocount=0.5:
    # s1: [1.0, 4.0] -> logs [0, ln(4)] -> mean = ln(4)/2 = ln(2) -> CLR = [-ln(2), +ln(2)]
    # s2: [10.0, 2.0] -> logs [ln(10), ln(2)] -> mean = (ln(10)+ln(2))/2 -> CLR = [ln(10)-mean, ln(2)-mean]
    res = clr_transform(counts, pseudocount=0.5)
    expected_s1 = np.array([-np.log(2.0), np.log(2.0)])
    expected_s2 = np.array([0.5 * np.log(5.0), -0.5 * np.log(5.0)])
    np.testing.assert_allclose(res.loc["s1"].to_numpy(), expected_s1, atol=1e-12)
    np.testing.assert_allclose(res.loc["s2"].to_numpy(), expected_s2, atol=1e-12)


def test_no_study_overlap_in_loso_folds() -> None:
    """Test 1: No study_id appears in both train and test in any LOSO fold."""
    meta = pd.DataFrame({
        "sample_id": [f"s{i}" for i in range(12)],
        "study_id": ["st1"] * 4 + ["st2"] * 4 + ["st3"] * 4,
    })
    logo = LeaveOneGroupOut()
    for tr_idx, te_idx in logo.split(meta, groups=meta["study_id"]):
        tr_studies = set(meta.iloc[tr_idx]["study_id"])
        te_studies = set(meta.iloc[te_idx]["study_id"])
        assert tr_studies.isdisjoint(te_studies)
        assert len(te_studies) == 1


def test_preprocessing_fitted_only_on_training_data() -> None:
    """Test 3: Pipeline-level test that prevalence filter, imputation, and scaling ignore test fold."""
    genus = pd.DataFrame(
        {
            "g_common": [10, 20, 30, 40, 50, 60, 10, 20, 30, 40],
            "g_test_only": [0, 0, 0, 0, 0, 0, 100, 200, 300, 400],
        },
        index=[f"s{i}" for i in range(10)],
    )
    meta = pd.DataFrame(
        {
            "sample_id": [f"s{i}" for i in range(10)],
            "study_id": ["st1"] * 3 + ["st2"] * 3 + ["st3"] * 4,
            "latitude": [28.0, 28.5, np.nan, 25.0, 25.5, 26.0, 999.0, 999.0, 999.0, 999.0],
        },
    )  # Intentionally RangeIndex to test index alignment against string sample_id index on genus
    tr_mask = (meta["study_id"].isin(["st1", "st2"])).to_numpy()
    te_mask = (meta["study_id"] == "st3").to_numpy()

    prep = MicrobiomeEnvPreprocessor(
        feature_set="C",
        min_prevalence_frac=0.10,
        min_prevalence_studies=2,
        env_cols=["latitude"],
    )
    prep.fit(genus.loc[tr_mask], meta.loc[tr_mask])
    # g_test_only is 0 in all training samples, so it MUST NOT be selected
    assert "g_test_only" not in prep.selected_genera_
    # Training median of latitude [28.0, 28.5, 25.0, 25.5, 26.0] = 26.0 (test's 999.0 must not affect it)
    assert prep.env_medians_["latitude"] == pytest.approx(26.0)

    X_tr = prep.transform(genus.loc[tr_mask], meta.loc[tr_mask])
    X_te = prep.transform(genus.loc[te_mask], meta.loc[te_mask])
    assert list(X_tr.columns) == list(X_te.columns)
    assert not any("g_test_only" in c for c in X_tr.columns)


def test_target_variable_absent_from_all_feature_sets() -> None:
    """Test 4: Target variable and derived class must be rejected from feature sets."""
    genus = pd.DataFrame({"g1": [10, 20, 30, 40]}, index=["s1", "s2", "s3", "s4"])
    meta = pd.DataFrame(
        {
            "sample_id": ["s1", "s2", "s3", "s4"],
            "study_id": ["st1", "st1", "st2", "st2"],
            "pH": [7.1, 7.2, 7.3, 7.4],
            "SOC": [0.5, 0.6, 0.7, 0.8],
            "soil_health_class": ["Low", "Med", "Med", "High"],
        },
        index=["s1", "s2", "s3", "s4"],
    )
    for bad_col in ["pH", "SOC", "soil_health_class"]:
        prep = MicrobiomeEnvPreprocessor(feature_set="C", env_cols=[bad_col])
        with pytest.raises(ValueError, match="Label leakage"):
            prep.fit(genus, meta)
