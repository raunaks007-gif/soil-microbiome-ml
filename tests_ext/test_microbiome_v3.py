"""Unit & integration tests for the v3.0 High-Accuracy Soil Microbiome pH Pipeline."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src_ext.microbiome_harmonizer import (
    VERIFIED_MERGED_CSV_PATH,
    HierarchicalTaxonomicExtractor,
    infer_feature_taxonomic_rank,
)
from src_ext.microbiome_ph_predict import (
    MODEL_V3_PATH,
    clear_model_cache,
    predict_soil_ph_from_microbiome,
)
from src_ext.microbiome_pipeline import (
    infer_microbiome_features,
    load_harmonized_510_dataframe,
    train_and_evaluate_microbiome,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_harmonized_510_dataset_integrity_and_no_leakage():
    assert VERIFIED_MERGED_CSV_PATH.exists()
    df = load_harmonized_510_dataframe()
    assert len(df) == 510
    assert df["study_id"].nunique() == 8
    assert df["pH"].isna().sum() == 0
    assert float(df["pH"].min()) < 4.0 and float(df["pH"].max()) >= 9.5

    feats = infer_microbiome_features(df, "pH", "study_id")
    forbidden = {"pH", "study_id", "sample_id", "read_depth", "country", "latitude", "longitude", "SOC"}
    assert forbidden.isdisjoint(set(feats))
    assert any(f.startswith("phylum__") for f in feats)
    assert any(f.startswith("ratio__") for f in feats)


def test_hierarchical_extractor_from_plain_genera():
    df_g = pd.DataFrame(
        {
            "Bradyrhizobium": [200.0, 20.0],
            "Bryobacter": [150.0, 5.0],
            "Arthrobacter": [10.0, 300.0],
            "Bacillus": [15.0, 250.0],
        }
    )
    ext = HierarchicalTaxonomicExtractor(feature_names=list(df_g.columns)).fit(df_g.to_numpy())
    out = ext.transform(df_g.to_numpy())
    names = list(ext.get_feature_names_out())
    assert out.shape == (2, len(names))
    assert "phylum__Actinobacteriota" in names
    assert "ratio__Actinobacteriota_vs_Acidobacteriota" in names
    idx_r = names.index("ratio__Actinobacteriota_vs_Acidobacteriota")
    # Row 1 has high Arthrobacter & low Bryobacter -> higher Actino/Acido log-ratio than Row 0
    assert out[1, idx_r] > out[0, idx_r]
    assert infer_feature_taxonomic_rank("ratio__Actinobacteriota_vs_Acidobacteriota").startswith("Compositional")


def test_v3_saved_model_inference_and_input_rejection():
    if not MODEL_V3_PATH.exists():
        pytest.skip("v3 model not yet generated")
    clear_model_cache()

    # 1. Score plain genus sample_microbiome table (auto-harmonized!)
    sm = pd.read_csv(PROJECT_ROOT / "data_ext" / "sample" / "sample_microbiome.csv").head(12)
    res_ref = predict_soil_ph_from_microbiome(sm, mode="reference", version="v3")
    assert len(res_ref.predictions) == 12
    assert all(3.0 <= p.predicted_ph <= 10.5 for p in res_ref.predictions)

    res_loso = predict_soil_ph_from_microbiome(sm, mode="loso", version="v3")
    assert len(res_loso.predictions) == 12

    # 2. Score harmonized multi-rank rows directly and verify accuracy on subset
    df_510 = load_harmonized_510_dataframe().iloc[::25].copy()
    res_h = predict_soil_ph_from_microbiome(df_510, mode="reference", version="v3")
    preds = np.array([p.predicted_ph for p in res_h.predictions])
    obs = df_510["pH"].to_numpy(dtype=float)
    assert float(np.corrcoef(obs, preds)[0, 1]) > 0.92

    # 3. Reject negative abundances cleanly
    bad_neg = sm.copy()
    bad_neg["Nitrospira"] = -5.0
    with pytest.raises(ValueError, match="negative"):
        predict_soil_ph_from_microbiome(bad_neg, version="v3")

    # 4. Reject unrecognized non-microbial columns cleanly
    bad_cols = pd.DataFrame({"sample_id": ["X1", "X2"], "random_col_a": [1.0, 2.0], "random_col_b": [3.0, 4.0]})
    with pytest.raises(ValueError, match="Incompatible"):
        predict_soil_ph_from_microbiome(bad_cols, version="v3")


def test_tab1_microbiome_v3_ui_prediction_smoke():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PROJECT_ROOT / "app" / "app.py"), default_timeout=45)
    at.run(timeout=45)
    assert len(at.exception) == 0
    next(b for b in at.button if b.key == "micro_v2_pred_btn").click()
    at.run(timeout=45)
    assert len(at.exception) == 0
    assert len(at.dataframe) >= 1
