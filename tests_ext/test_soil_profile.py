"""Unit tests for src_ext/soil_profile.py (Soil Health Card verified lookup + SQI)."""
from __future__ import annotations

from src_ext.soil_profile import assess_soil_profile


def test_soil_ratings_and_sqi_good():
    res = assess_soil_profile(
        ph=6.8,          # Neutral = 100
        ec=0.5,          # Normal = 100
        organic_carbon=0.9,  # High = 100
        nitrogen=600.0,  # High = 100
        phosphorus=30.0, # High = 100
        potassium=300.0, # High = 100
    )
    assert res.sqi_score == 100.0
    assert res.sqi_category == "Good"
    assert res.ratings["ph"].rating_class == "Neutral"
    assert res.ratings["ec"].rating_class == "Normal"
    assert "Rule-based" in res.banner


def test_unverified_micronutrients_marked_no_rating():
    res = assess_soil_profile(ph=7.0, ec=0.5, organic_carbon=0.6)
    for micronutrient in ["sulphur", "zinc", "iron", "copper"]:
        assert micronutrient in res.ratings
        assert res.ratings[micronutrient].rating_class is None
        assert res.ratings[micronutrient].source_verified is False
        assert "TO VERIFY" in res.ratings[micronutrient].status


def test_fewer_than_three_rated_params_omits_sqi():
    res = assess_soil_profile(ph=6.8, ec=0.4)
    assert res.sqi_score is None
    assert res.sqi_category is None
    assert len(res.parameters_used) == 2


def test_implausible_value_excluded_from_sqi():
    res = assess_soil_profile(ph=99.0, ec=0.5, organic_carbon=0.6, nitrogen=300.0)
    assert res.ratings["ph"].score is None
    assert "ph" in res.parameters_excluded
    assert res.sqi_score is not None  # 3 remaining valid parameters
