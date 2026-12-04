"""Unit tests for src_ext/visnir_predict.py and src_ext/punjab_spatial.py."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src_ext.punjab_spatial import get_punjab_meta, get_village_summary, predict_punjab_location
from src_ext.visnir_predict import get_visnir_meta, predict_soil_from_spectra

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_EXT = PROJECT_ROOT / "models_ext"


def test_visnir_predicts_india_demo_and_checks_errors():
    demo = pd.read_csv(MODELS_EXT / "visnir_india_demo_spectra.csv", index_col=0)
    truth = pd.read_csv(MODELS_EXT / "visnir_india_demo_truth.csv")
    res = predict_soil_from_spectra(demo)

    assert len(res.predictions) == len(demo)
    for pred in res.predictions:
        assert 3.0 <= pred.predicted_ph <= 11.0
        assert 0.0 <= pred.predicted_oc_pct <= 12.0
        assert 0.0 <= pred.predicted_sand_pct <= 100.0
    # Check reasonable pH prediction closeness on real Indian samples
    ph_errs = [abs(p.predicted_ph - float(truth.iloc[i]["actual_pH"])) for i, p in enumerate(res.predictions)]
    assert np.mean(ph_errs) < 1.5

    # Reject bad column overlap
    with pytest.raises(ValueError, match="90%"):
        predict_soil_from_spectra(demo.iloc[:, :10])

    # OOD trigger on wildly oscillating synthetic reflectance
    bad = demo.iloc[:1].copy()
    bad.iloc[0, :] = np.tile([0.05, 0.95], len(bad.columns) // 2 + 1)[: len(bad.columns)]
    ood_res = predict_soil_from_spectra(bad)
    assert ood_res.predictions[0].ood_flag is True


def test_punjab_spatial_inside_and_outside_footprint():
    meta = get_punjab_meta()
    villages = get_village_summary()
    assert meta["n_unique_cards"] == 1410
    assert int(villages["n_cards"].sum()) == 1410
    assert len(villages) == 10

    # Inside Ajnala block (first village centroid)
    v0 = villages.iloc[0]
    res_in = predict_punjab_location(float(v0["latitude"]), float(v0["longitude"]))
    assert res_in.within_footprint is True
    assert res_in.warning is None
    assert 6.5 <= res_in.predicted_ph <= 9.5

    # Outside Ajnala block (Ludhiana ~130 km away)
    res_out = predict_punjab_location(30.9, 75.8)
    assert res_out.within_footprint is False
    assert res_out.nearest_card_km > 5.0
    assert res_out.warning is not None and "OUTSIDE MAPPED AJNALA FOOTPRINT" in res_out.warning
