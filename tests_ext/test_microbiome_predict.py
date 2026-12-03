"""Unit tests for src_ext/microbiome_predict.py (including P6 feature equality)."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src_ext.microbiome_predict import MIN_READS, predict_ph_class

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"


def _make_valid_counts(n_samples: int = 2, seed: int = 123) -> pd.DataFrame:
    meta = json.loads((MODELS_DIR / "model_meta.json").read_text(encoding="utf-8"))
    genera = list(meta["training_genera"])
    rng = np.random.default_rng(seed)
    vals = rng.integers(20, 80, size=(n_samples, len(genera)))
    return pd.DataFrame(vals, index=[f"test_s{i}" for i in range(n_samples)], columns=genera)


def test_p6_preprocessor_feature_equality():
    """Verify prediction pipeline reproduces exact MicrobiomeEnvPreprocessor features."""
    prep = joblib.load(MODELS_DIR / "final_preprocessor.joblib")
    df_counts = _make_valid_counts(n_samples=2)
    meta_df = pd.DataFrame(
        {"sample_id": df_counts.index.tolist(), "latitude": np.nan, "longitude": np.nan, "is_rhizosphere": 0.0},
        index=df_counts.index,
    )
    X_direct = prep.transform(df_counts, meta_df)
    model = joblib.load(MODELS_DIR / "final_rf_model.joblib")
    probs_direct = model.predict_proba(X_direct)

    res = predict_ph_class(df_counts)
    assert len(res.predictions) == 2
    for i, pred in enumerate(res.predictions):
        assert np.isclose(sum(pred.class_probabilities.values()), 1.0, atol=1e-4)
        assert pred.predicted_class in {"Low", "Medium", "High"}
        for cls_idx, cls_name in enumerate(["Low", "Medium", "High"]):
            if cls_idx in model.classes_:
                col_pos = list(model.classes_).index(cls_idx)
                assert np.isclose(pred.class_probabilities[cls_name], float(probs_direct[i, col_pos]), atol=1e-6)


def test_prediction_is_deterministic():
    df_counts = _make_valid_counts(n_samples=2, seed=99)
    r1 = predict_ph_class(df_counts)
    r2 = predict_ph_class(df_counts)
    for a, b in zip(r1.predictions, r2.predictions):
        assert a.predicted_class == b.predicted_class
        assert a.class_probabilities == b.class_probabilities
        assert a.ood_distance == b.ood_distance


def test_rejects_empty_and_duplicate_and_negative():
    df = _make_valid_counts(n_samples=2)
    with pytest.raises(ValueError, match="empty"):
        predict_ph_class(df.iloc[:0])

    dup = pd.concat([df.iloc[:1], df.iloc[:1]])
    with pytest.raises(ValueError, match="Duplicate"):
        predict_ph_class(dup)

    neg = df.copy()
    neg.iloc[0, 0] = -1
    with pytest.raises(ValueError, match="Negative"):
        predict_ph_class(neg)


def test_rejects_low_read_depth():
    df = _make_valid_counts(n_samples=1)
    df.iloc[0, :] = 1  # ~288 reads < 5000
    assert df.sum(axis=1).iloc[0] < MIN_READS
    with pytest.raises(ValueError, match="5,000"):
        predict_ph_class(df)


def test_rejects_low_genera_overlap():
    df = pd.DataFrame(
        {"only_one_genus": [6000], "unknown_g": [2000]},
        index=["bad_tax"],
    )
    with pytest.raises(ValueError, match="30%"):
        predict_ph_class(df)


def test_ood_flag_on_extreme_composition():
    df = _make_valid_counts(n_samples=1)
    df.iloc[0, :] = 0
    df.iloc[0, ::3] = 25000
    res = predict_ph_class(df)
    assert res.predictions[0].ood_flag is True
    assert any("OOD warning" in w for w in res.warnings)
