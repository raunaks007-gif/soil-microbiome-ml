"""Phase 4: Soil profile module — rule-based Soil Quality Index (SQI).

Reads rating tables from config_ext/soil_ratings.yaml (verified sources only).
Parameters without a verified source are shown as "no rating available" and
excluded from the SQI. If fewer than 3 parameters can be rated, no SQI is shown.

This is a LOOKUP, not a machine-learning prediction.
Banner: "Rule-based index, not a machine-learning prediction."
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config_ext" / "soil_ratings.yaml"


def load_ratings() -> dict[str, Any]:
    with open(CONFIG_PATH, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


_RATINGS = load_ratings()
_WEIGHTS = _RATINGS["weights"]
_PARAMETERS = _RATINGS["parameters"]
_SOURCE = _RATINGS["source"]
_UNVERIFIED = _RATINGS["unverified_parameters"]


@dataclass
class ParameterRating:
    parameter: str
    value: float | None
    unit: str
    rating_class: str | None
    score: float | None
    guidance: str | None
    source_verified: bool
    status: str  # "VERIFIED" or "TO VERIFY"


@dataclass
class SoilProfileResult:
    ratings: dict[str, ParameterRating]
    sqi_score: float | None
    sqi_category: str | None
    parameters_used: list[str]
    parameters_excluded: list[str]
    unverified_parameters: dict[str, str]
    source: dict[str, Any]
    banner: str


def _rate_ph(value: float) -> tuple[str, float, str]:
    """Rate pH: Acidic <6.5, Neutral 6.5-7.0, Alkaline >7.0."""
    if value < 6.5:
        return ("Acidic", 50.0, "Below 6.5 is acidic; may limit nutrient availability")
    if value <= 7.0:
        return ("Neutral", 100.0, "6.5 to 7.0 is neutral — ideal for most crops")
    return ("Alkaline", 50.0, "Above 7.0 is alkaline; may limit micronutrient availability")


def _rate_ec(value: float) -> tuple[str, float, str]:
    """Rate EC: Normal <4.0 dS/m, Saline >=4.0 dS/m."""
    if value < 4.0:
        return ("Normal", 100.0, "Below 4.0 dS/m is normal salt level")
    return ("Saline", 0.0, "Above 4.0 dS/m is saline; salt stress risk")


def _rate_lmh(value: float, low_max: float, high_min: float) -> tuple[str, float, str]:
    """Rate Low/Medium/High. Higher value = better score."""
    if value < low_max:
        return ("Low", 30.0, f"Below {low_max} is low")
    if value <= high_min:
        return ("Medium", 60.0, f"{low_max} to {high_min} is medium")
    return ("High", 100.0, f"Above {high_min} is high")


def rate_parameter(param_name: str, value: float) -> ParameterRating:
    """Return a ParameterRating for a single parameter."""
    cfg = _PARAMETERS[param_name]
    unit = cfg["unit"]
    scheme = cfg["rating_scheme"]
    plausible_lo, plausible_hi = cfg["plausible_range"]

    if not (plausible_lo <= value <= plausible_hi):
        return ParameterRating(
            parameter=param_name,
            value=value,
            unit=unit,
            rating_class=None,
            score=None,
            guidance=f"Value {value} {unit} is outside plausible range [{plausible_lo}, {plausible_hi}]",
            source_verified=True,
            status="VERIFIED",
        )

    if scheme == "acidic/neutral/alkaline":
        rating_class, score, guidance = _rate_ph(value)
    elif scheme == "normal/saline":
        rating_class, score, guidance = _rate_ec(value)
    elif scheme == "low/medium/high":
        cls_cfg = cfg["classes"]
        # Extract boundaries from condition strings like "oc < 0.50" or "n < 280"
        low_max = float(cls_cfg[0]["condition"].split("< ")[1])
        high_min = float(cls_cfg[2]["condition"].split("> ")[1])
        rating_class, score, guidance = _rate_lmh(value, low_max, high_min)
    else:
        rating_class, score, guidance = None, None, "Unknown rating scheme"

    return ParameterRating(
        parameter=param_name,
        value=value,
        unit=unit,
        rating_class=rating_class,
        score=score,
        guidance=guidance,
        source_verified=True,
        status="VERIFIED",
    )


def rate_unverified(param_name: str) -> ParameterRating:
    """Return a ParameterRating for an unverified parameter (no rating available)."""
    cfg = _UNVERIFIED.get(param_name, {})
    return ParameterRating(
        parameter=param_name,
        value=None,
        unit=cfg.get("unit", ""),
        rating_class=None,
        score=None,
        guidance="No rating available — threshold not from a verified source",
        source_verified=False,
        status=cfg.get("status", "TO VERIFY"),
    )


def compute_sqi(
    ratings: dict[str, ParameterRating], weights: dict[str, float]
) -> tuple[float | None, str | None, list[str]]:
    """Compute Soil Quality Index from rated parameters.

    Returns (sqi_score, sqi_category, parameters_used).
    If fewer than 3 parameters have ratings, returns (None, None, []).
    """
    used = []
    weighted_sum = 0.0
    weight_sum = 0.0

    for pname, rating in ratings.items():
        if rating.score is not None and pname in weights:
            used.append(pname)
            weighted_sum += rating.score * weights[pname]
            weight_sum += weights[pname]

    if len(used) < 3:
        return None, None, used

    sqi = weighted_sum / weight_sum
    if sqi >= 80:
        category = "Good"
    elif sqi >= 60:
        category = "Moderate"
    elif sqi >= 40:
        category = "Poor"
    else:
        category = "Very Poor"

    return round(sqi, 1), category, used


def assess_soil_profile(
    ph: float | None = None,
    ec: float | None = None,
    organic_carbon: float | None = None,
    nitrogen: float | None = None,
    phosphorus: float | None = None,
    potassium: float | None = None,
) -> SoilProfileResult:
    """Assess a soil profile and compute SQI.

    Parameters not provided (None) are skipped. Parameters without verified
    thresholds are excluded from SQI.
    """
    ratings: dict[str, ParameterRating] = {}

    if ph is not None:
        ratings["ph"] = rate_parameter("ph", ph)
    if ec is not None:
        ratings["ec"] = rate_parameter("ec", ec)
    if organic_carbon is not None:
        ratings["organic_carbon"] = rate_parameter("organic_carbon", organic_carbon)
    if nitrogen is not None:
        ratings["nitrogen"] = rate_parameter("nitrogen", nitrogen)
    if phosphorus is not None:
        ratings["phosphorus"] = rate_parameter("phosphorus", phosphorus)
    if potassium is not None:
        ratings["potassium"] = rate_parameter("potassium", potassium)

    # Add unverified parameters as "no rating available"
    for pname in _UNVERIFIED:
        ratings[pname] = rate_unverified(pname)

    # Compute SQI
    sqi_score, sqi_category, parameters_used = compute_sqi(ratings, _WEIGHTS)

    provided = [k for k, v in [("ph", ph), ("ec", ec), ("organic_carbon", organic_carbon),
                               ("nitrogen", nitrogen), ("phosphorus", phosphorus), ("potassium", potassium)]
                if v is not None]
    parameters_excluded = [p for p in provided if p not in parameters_used]

    unverified_info = {p: cfg["status"] for p, cfg in _UNVERIFIED.items()}

    banner = "Rule-based index, not a machine-learning prediction."

    return SoilProfileResult(
        ratings=ratings,
        sqi_score=sqi_score,
        sqi_category=sqi_category,
        parameters_used=parameters_used,
        parameters_excluded=parameters_excluded,
        unverified_parameters=unverified_info,
        source=_SOURCE,
        banner=banner,
    )