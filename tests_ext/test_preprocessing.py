"""Unit tests for microbiome, spectroscopy, correlation pruning, and USDA texture preprocessing."""

from __future__ import annotations

import numpy as np

from src_ext.microbiome_pipeline import CompositionalNormalizer
from src_ext.model_interpretation import CorrelationPruner
from src_ext.soil_profile_engine import classify_usda_texture
from src_ext.spectroscopy_pipeline import SpectralPreprocessor


def test_compositional_normalizer_modes():
    X = np.array([[100.0, 200.0, 700.0], [50.0, 0.0, 50.0]])
    rel = CompositionalNormalizer("relative_abundance").fit_transform(X)
    assert np.allclose(rel.sum(axis=1), [1.0, 1.0])

    clr = CompositionalNormalizer("clr").fit_transform(X)
    assert np.allclose(clr.mean(axis=1), [0.0, 0.0], atol=1e-6)

    lg = CompositionalNormalizer("log1p").fit_transform(X)
    assert np.all(np.isfinite(lg)) and np.all(lg >= 0.0)

    raw = CompositionalNormalizer("none").fit_transform(X)
    assert np.allclose(raw, X)


def test_spectral_preprocessor_no_leakage_msc():
    rng = np.random.default_rng(42)
    X_train = np.clip(0.4 + 0.1 * rng.normal(size=(25, 30)), 0.05, 0.95)
    X_test = np.clip(0.5 + 0.1 * rng.normal(size=(10, 30)), 0.05, 0.95)

    prep = SpectralPreprocessor(
        convert_to_absorbance=True,
        savgol_smooth=True,
        savgol_window=9,
        snv=True,
        msc=True,
        derivative=1,
        detrend=True,
    )
    prep.fit(X_train)
    ref_after_fit = prep.msc_reference_.copy()
    Xt_out = prep.transform(X_test)
    assert Xt_out.shape == (10, 30)
    assert np.all(np.isfinite(Xt_out))
    # Transform on X_test must NEVER alter msc_reference_ learned on X_train
    assert np.allclose(prep.msc_reference_, ref_after_fit)


def test_correlation_pruner_drops_collinear():
    rng = np.random.default_rng(0)
    x1 = rng.normal(size=40)
    x2 = x1 * 3.0 + 0.001 * rng.normal(size=40)
    x3 = rng.normal(size=40)
    X = np.column_stack([x1, x2, x3])
    pruner = CorrelationPruner(threshold=0.95).fit(X)
    out = pruner.transform(X)
    assert out.shape == (40, 2)
    assert pruner.dropped_count_ == 1


def test_usda_texture_classification():
    tex1, w1 = classify_usda_texture(42, 34, 24)
    assert tex1 == "Loam" and not w1

    tex2, _ = classify_usda_texture(90, 5, 5)
    assert tex2 == "Sand"

    tex3, _ = classify_usda_texture(20, 25, 55)
    assert tex3 == "Clay"

    tex4, w4 = classify_usda_texture(40, 40, 40)  # sum = 120 -> warns and normalizes
    assert tex4 is not None and len(w4) == 1
