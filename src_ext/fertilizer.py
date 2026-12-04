"""Rule-based Fertilizer Dose Calculator using ICAR / PAU Soil-Test Guidelines.

Calculates practical Urea, DAP, and MOP doses (kg/ha, kg/acre, 50-kg bags/acre)
using standard Soil Health Card Low/Medium/High multipliers. This is a transparent
agronomic calculator — NOT an ML yield regression model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


HA_TO_ACRE = 2.47105

# Baseline nutrient recommendations (kg N, P2O5, K2O per hectare) for medium-fertility soils
CROP_BASE_NPK_KG_HA: dict[str, tuple[float, float, float]] = {
    "Wheat": (120.0, 60.0, 30.0),
    "Rice (Paddy)": (105.0, 30.0, 30.0),
    "Maize": (120.0, 60.0, 30.0),
    "Cotton": (75.0, 30.0, 15.0),
    "Mustard / Raya": (100.0, 30.0, 15.0),
    "Sugarcane": (150.0, 30.0, 30.0),
    "Potato": (185.0, 62.0, 62.0),
}


@dataclass
class FertilizerRecommendation:
    crop: str
    soil_ratings_used: dict[str, str]
    target_n_kg_ha: float
    target_p2o5_kg_ha: float
    target_k2o_kg_ha: float
    urea_kg_ha: float
    dap_kg_ha: float
    mop_kg_ha: float
    urea_kg_acre: float
    dap_kg_acre: float
    mop_kg_acre: float
    urea_bags_acre: float
    dap_bags_acre: float
    mop_bags_acre: float
    soil_amendment_notes: list[str] = field(default_factory=list)
    disclaimer: str = ""


def _status_factor(level: str | None) -> float:
    if level == "Low":
        return 1.25
    if level == "High":
        return 0.75
    return 1.00


def _classify_nutrient_levels(
    oc_pct: float | None,
    n_kg_ha: float | None,
    p_kg_ha: float | None,
    k_kg_ha: float | None,
) -> dict[str, str]:
    # Follow ICAR-IISS thresholds: N (280 / 560) or fallback OC (0.40 / 0.75), P (12.5 / 25), K (135 / 335)
    if n_kg_ha is not None:
        n_lvl = "Low" if n_kg_ha < 280.0 else ("High" if n_kg_ha > 560.0 else "Medium")
    elif oc_pct is not None:
        n_lvl = "Low" if oc_pct < 0.40 else ("High" if oc_pct > 0.75 else "Medium")
    else:
        n_lvl = "Medium (assumed)"

    if p_kg_ha is not None:
        p_lvl = "Low" if p_kg_ha < 12.5 else ("High" if p_kg_ha > 25.0 else "Medium")
    else:
        p_lvl = "Medium (assumed)"

    if k_kg_ha is not None:
        k_lvl = "Low" if k_kg_ha < 135.0 else ("High" if k_kg_ha > 335.0 else "Medium")
    else:
        k_lvl = "Medium (assumed)"

    return {"Nitrogen / OC": n_lvl, "Phosphorus": p_lvl, "Potassium": k_lvl}


def calculate_fertilizer_dose(
    crop: str = "Wheat",
    ph: float | None = None,
    ec: float | None = None,
    oc_pct: float | None = None,
    n_kg_ha: float | None = None,
    p_kg_ha: float | None = None,
    k_kg_ha: float | None = None,
) -> FertilizerRecommendation:
    """Compute Urea (46% N), DAP (18% N, 46% P2O5), and MOP (60% K2O) requirements."""
    if crop not in CROP_BASE_NPK_KG_HA:
        raise ValueError(f"Unsupported crop '{crop}'. Choose from: {list(CROP_BASE_NPK_KG_HA)}")

    base_n, base_p, base_k = CROP_BASE_NPK_KG_HA[crop]
    ratings = _classify_nutrient_levels(oc_pct, n_kg_ha, p_kg_ha, k_kg_ha)

    tgt_n = round(base_n * _status_factor(ratings["Nitrogen / OC"]), 1)
    tgt_p = round(base_p * _status_factor(ratings["Phosphorus"]), 1)
    # In Indian soils high K often needs zero extra potash unless medium/low
    k_factor = 0.0 if ratings["Potassium"] == "High" else _status_factor(ratings["Potassium"])
    tgt_k = round(base_k * k_factor, 1)

    dap_ha = tgt_p / 0.46 if tgt_p > 0 else 0.0
    n_from_dap = 0.18 * dap_ha
    rem_n = max(0.0, tgt_n - n_from_dap)
    urea_ha = rem_n / 0.46
    mop_ha = tgt_k / 0.60 if tgt_k > 0 else 0.0

    urea_ac = urea_ha / HA_TO_ACRE
    dap_ac = dap_ha / HA_TO_ACRE
    mop_ac = mop_ha / HA_TO_ACRE

    notes: list[str] = []
    if ph is not None:
        if ph >= 8.5:
            notes.append(
                "High pH (>=8.5, sodic/alkaline): Test gypsum requirement (GR) and add farmyard/green manure; "
                "phosphorus can get locked up so consider split P or ZnSO4 check."
            )
        elif ph <= 5.5:
            notes.append(
                "Acidic pH (<=5.5): Consider agricultural lime based on buffer pH before planting."
            )
    if ec is not None and ec >= 4.0:
        notes.append(
            "High Salt Level (EC >=4.0 dS/m): Flush salts with good-quality irrigation/drainage before basal fertilizer."
        )
    if ratings["Nitrogen / OC"].startswith("Medium (assumed)") or ratings["Phosphorus"].startswith("Medium (assumed)"):
        notes.append("Missing nutrient values were treated as Medium fertility until lab numbers are entered.")

    disclaimer = (
        "Simple agronomic calculator based on standard ICAR / PAU fertilizer multipliers "
        "(Low +25%, Medium 100%, High -25%). Confirm split timing (basal vs top-dressing) and zinc/micronutrients with your local KVK."
    )

    return FertilizerRecommendation(
        crop=crop,
        soil_ratings_used=ratings,
        target_n_kg_ha=tgt_n,
        target_p2o5_kg_ha=tgt_p,
        target_k2o_kg_ha=tgt_k,
        urea_kg_ha=round(urea_ha, 1),
        dap_kg_ha=round(dap_ha, 1),
        mop_kg_ha=round(mop_ha, 1),
        urea_kg_acre=round(urea_ac, 1),
        dap_kg_acre=round(dap_ac, 1),
        mop_kg_acre=round(mop_ac, 1),
        urea_bags_acre=round(urea_ac / 50.0, 2),
        dap_bags_acre=round(dap_ac / 50.0, 2),
        mop_bags_acre=round(mop_ac / 50.0, 2),
        soil_amendment_notes=notes,
        disclaimer=disclaimer,
    )
