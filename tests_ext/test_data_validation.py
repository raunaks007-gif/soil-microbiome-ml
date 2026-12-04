"""Unit tests for unified dataset validation rules."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src_ext.data_validation import (
    detect_highly_correlated_pairs,
    detect_target_type,
    validate_dataframe,
)


def test_validate_empty_and_missing_required():
    res_empty = validate_dataframe(pd.DataFrame())
    assert not res_empty.valid
    assert len(res_empty.errors) >= 1

    df = pd.DataFrame({"pH": [7.1, 7.2], "EC": [0.3, 0.4]})
    res_req = validate_dataframe(df, required_cols=["pH", "OC"])
    assert not res_req.valid
    assert any("OC" in e for e in res_req.errors)


def test_validate_duplicates_texture_coords_and_units():
    df = pd.DataFrame(
        {
            "latitude": [31.7, 31.7, 95.0],
            "longitude": [74.8, 74.8, 74.9],
            "sand": [50.0, 50.0, 40.0],
            "silt": [30.0, 30.0, 20.0],
            "clay": [20.0, 20.0, 10.0],  # row 2 sums to 70%
            "pH": [7.5, 7.5, 16.0],      # row 2 out of [0, 14]
            "EC": [0.4, 0.4, 0.5],
        }
    )
    res = validate_dataframe(
        df,
        check_texture_sum=True,
        check_coordinates=True,
        check_punjab_bounds=True,
        unit_checks=True,
    )
    assert res.valid  # warnings shouldn't mark partially bad rows as unparseable schema errors
    assert res.duplicate_rows == 1
    assert any("texture sum" in w.lower() for w in res.warnings)
    assert any("invalid or missing coordinates" in w.lower() for w in res.warnings)
    assert any("unique gps" in w.lower() for w in res.warnings)
    assert any("outside expected physical range" in w.lower() for w in res.warnings)


def test_detect_target_type_and_correlations():
    assert detect_target_type(pd.Series(["Low", "Med", "High", "Low"])) == "classification"
    assert detect_target_type(pd.Series([0, 1, 0, 1, 2, 1, 0, 2, 1, 0, 2, 1])) == "classification"
    assert detect_target_type(pd.Series(np.linspace(5.1, 8.9, 40))) == "regression"

    df = pd.DataFrame({"a": np.arange(20.0), "b": np.arange(20.0) * 2.0, "c": np.sin(np.arange(20.0))})
    pairs = detect_highly_correlated_pairs(df, threshold=0.95)
    assert len(pairs) == 1
    assert {pairs[0][0], pairs[0][1]} == {"a", "b"}
