"""Unit tests for src_ext/crops.py, src_ext/climate.py, and src_ext/shc_parser.py."""
from __future__ import annotations

from unittest.mock import patch

import requests

from src_ext.climate import fetch_climate
from src_ext.crops import assess_crops
from src_ext.shc_parser import parse_shc_text


def test_crop_suitability_uses_verified_fao_ranges():
    res = assess_crops(
        ph=6.5,
        ec=1.0,
        annual_rainfall=800.0,
        temperature=20.0,
    )
    by_crop = {c.crop: c for c in res.crop_verdicts}
    assert by_crop["wheat"].verdict == "suitable"
    assert by_crop["rice"].verdict == "not suitable"
    assert "annual_rainfall" in by_crop["rice"].limiting_parameters
    # Unverified NPK/OC remain honestly unknown
    assert "nitrogen" in by_crop["wheat"].unknown_parameters
    assert "Rule-based" in res.banner


def test_measured_ph_takes_priority_over_microbiome_class():
    cutoffs = {"low_max": 7.69, "high_min": 8.48}
    res_measured = assess_crops(
        ph=6.5,
        ec=1.0,
        annual_rainfall=800.0,
        temperature=20.0,
        predicted_ph_class="High",
        ph_cutoffs=cutoffs,
    )
    assert res_measured.ph_note is None

    res_est = assess_crops(
        ph=None,
        ec=1.0,
        annual_rainfall=800.0,
        temperature=20.0,
        predicted_ph_class="High",
        ph_cutoffs=cutoffs,
    )
    assert res_est.ph_note is not None
    assert "low confidence" in res_est.ph_note


def test_climate_graceful_error_on_network_failure(tmp_path, monkeypatch):
    monkeypatch.setattr("src_ext.climate.CACHE_DIR", tmp_path)
    with patch("src_ext.climate.requests.get", side_effect=requests.RequestException("offline")):
        out = fetch_climate(30.9, 75.8)
    assert "error" in out
    assert out["latitude"] == 30.9


def test_shc_parser_text_and_csv():
    parsed = parse_shc_text("Soil pH: 7.5\nEC (dS/m) = 0.42\nOrganic Carbon: 0.68%\nN: 340\nP: 22\nK: 195")
    assert parsed == {
        "ph": 7.5,
        "ec": 0.42,
        "organic_carbon": 0.68,
        "nitrogen": 340.0,
        "phosphorus": 22.0,
        "potassium": 195.0,
    }
    csv_parsed = parse_shc_text("pH,EC,OC,N,P,K\n7.1,0.35,0.55,290,15,180")
    assert csv_parsed["ph"] == 7.1
    assert csv_parsed["potassium"] == 180.0


def test_crop_microbiome_summary_and_gap_notes():
    from src_ext.crop_microbiome import compute_crop_microbiome_summary

    summary_df, long_df = compute_crop_microbiome_summary(top_n=10)
    assert summary_df["n_samples"].sum() == 266
    assert "peanut" in set(long_df["crop"])
    assert (long_df["mean_rel_abundance_pct"] >= 0).all()

    # Low rainfall & moderate salinity should trigger gap notes cleanly
    res = assess_crops(
        ph=8.3,
        ec=2.5,
        annual_rainfall=750.0,
        temperature=23.5,
    )
    by_crop = {c.crop: c for c in res.crop_verdicts}
    assert by_crop["wheat"].season == "Rabi (Winter)"
    assert by_crop["rice"].season == "Kharif (Monsoon)"
    assert any("irrigation" in n.lower() for n in by_crop["rice"].management_notes)
    assert any("salinity" in n.lower() or "ec" in n.lower() for n in by_crop["maize"].management_notes)
    assert by_crop["wheat"].suitability_score is not None


def test_climate_parses_geojson_feature_without_ann_double_count(tmp_path, monkeypatch):
    monkeypatch.setattr("src_ext.climate.CACHE_DIR", tmp_path)
    sample_payload = {
        "type": "Feature",
        "properties": {
            "parameter": {
                "PRECTOTCORR": {
                    "JAN": 1.0, "FEB": 1.0, "MAR": 1.0, "APR": 1.0,
                    "MAY": 1.0, "JUN": 1.0, "JUL": 1.0, "AUG": 1.0,
                    "SEP": 1.0, "OCT": 1.0, "NOV": 1.0, "DEC": 1.0,
                    "ANN": 1.0,
                },
                "T2M": {
                    "JAN": 15.0, "FEB": 17.0, "MAR": 22.0, "APR": 28.0,
                    "MAY": 33.0, "JUN": 35.0, "JUL": 32.0, "AUG": 30.0,
                    "SEP": 28.0, "OCT": 24.0, "NOV": 19.0, "DEC": 15.0,
                    "ANN": 24.8,
                },
            }
        },
        "header": {"range": "20-year climatology"},
    }

    class _MockResp:
        def raise_for_status(self):
            return None

        def json(self):
            return sample_payload

    with patch("src_ext.climate.requests.get", return_value=_MockResp()):
        out = fetch_climate(30.9, 75.8)

    assert "error" not in out
    assert out["annual_rainfall_mm"] == 365.0
    assert out["mean_temperature_c"] == 24.8
