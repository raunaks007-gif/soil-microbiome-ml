"""Comprehensive Soil Profile Engine (Tab 4).

Integrates ICAR-IISS soil nutrient thresholds, USDA 12-class soil texture
triangle classification, physical water/bulk-density interpretation,
FAO EcoCrop / Annex 1 crop suitability, and honest composite-index disclaimers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any

import numpy as np
import pandas as pd

from src_ext.climate import fetch_climate
from src_ext.crops import CropSuitabilityResult, assess_crops
from src_ext.soil_profile import (
    SoilProfileResult,
    assess_soil_profile,
)

PARAM_LABELS: dict[str, str] = {
    "pH": "Soil pH",
    "EC": "Electrical Conductivity",
    "OC": "Organic Carbon",
    "N": "Available Nitrogen",
    "P": "Available Phosphorus",
    "K": "Available Potassium",
}


EXTENDED_PARAMS = [
    "pH",
    "EC",
    "OC",
    "N",
    "P",
    "K",
    "moisture",
    "sand",
    "silt",
    "clay",
    "bulk_density",
]


def classify_usda_texture(
    sand: float | None,
    silt: float | None,
    clay: float | None,
) -> tuple[str | None, list[str]]:
    """Classify soil texture into the 12 USDA-NRCS textural classes."""
    if sand is None or silt is None or clay is None:
        return None, []
    s = float(sand)
    si = float(silt)
    c = float(clay)
    warnings: list[str] = []
    if any(np.isnan(v) or v < 0 for v in (s, si, c)):
        return None, ["Sand, silt, and clay percentages must be non-negative."]

    total = s + si + c
    if total <= 0:
        return None, ["Texture fractions sum to zero."]
    if abs(total - 100.0) > 2.0:
        warnings.append(
            f"Texture sum is {total:.1f}% (expected ~100%); normalized proportionally for USDA classification."
        )
        s, si, c = (s * 100.0 / total), (si * 100.0 / total), (c * 100.0 / total)

    # Standard USDA-NRCS Soil Texture Triangle rules
    if (si + 1.5 * c) < 15:
        tex = "Sand"
    elif (si + 1.5 * c >= 15) and (si + 2.0 * c < 30):
        tex = "Loamy Sand"
    elif (
        ((7 <= c < 20) and (s > 52) and ((si + 2.0 * c) >= 30))
        or ((c < 7) and (si < 50) and ((si + 2.0 * c) >= 30))
    ):
        tex = "Sandy Loam"
    elif (7 <= c < 27) and (28 <= si < 50) and (s <= 52):
        tex = "Loam"
    elif ((si >= 50) and (12 <= c < 27)) or ((50 <= si < 80) and (c < 12)):
        tex = "Silt Loam"
    elif (si >= 80) and (c < 12):
        tex = "Silt"
    elif (20 <= c < 35) and (si < 28) and (s > 45):
        tex = "Sandy Clay Loam"
    elif (27 <= c < 40) and (20 < s <= 45):
        tex = "Clay Loam"
    elif (27 <= c < 40) and (s <= 20):
        tex = "Silty Clay Loam"
    elif (c >= 35) and (s > 45):
        tex = "Sandy Clay"
    elif (c >= 40) and (si >= 40):
        tex = "Silty Clay"
    else:
        tex = "Clay"

    return tex, warnings


def _interpret_physical_extras(params: dict[str, float]) -> list[dict[str, str]]:
    """Interpret moisture, bulk density, and texture balance using agronomic heuristics."""
    extras: list[dict[str, str]] = []
    bd = params.get("bulk_density")
    if bd is not None:
        if bd < 1.0:
            cls, note = "Low / Porous", "Loose organic/tilled surface (<1.0 g/cm3); good aeration, low compaction."
        elif bd <= 1.55:
            cls, note = "Optimal", "Favorable root penetration and pore continuity (1.0-1.55 g/cm3)."
        elif bd <= 1.75:
            cls, note = "Moderately Compacted", "Elevated bulk density (1.55-1.75 g/cm3); may slow fine root elongation."
        else:
            cls, note = "Severely Compacted", "Restrictive bulk density (>1.75 g/cm3); plough-pan risk likely limits water infiltration."
        extras.append({"parameter": "Bulk Density (g/cm3)", "value": f"{bd:.2f}", "rating": cls, "note": note})

    moist = params.get("moisture")
    if moist is not None:
        if moist < 10.0:
            cls, note = "Dry", "Below typical wilting-point margin for medium-textured soils (<10%)."
        elif moist <= 30.0:
            cls, note = "Moist / Field Range", "Typical field-moist water range (10-30%) depending on clay/OC."
        else:
            cls, note = "Wet / Near Saturation", "High moisture (>30%); monitor aeration and redox conditions in clay soils."
        extras.append({"parameter": "Soil Moisture (%)", "value": f"{moist:.1f}%", "rating": cls, "note": note})
    return extras


@dataclass
class FullSoilProfileResult:
    chemical_profile: SoilProfileResult
    texture_class: str | None
    physical_interpretations: list[dict[str, str]]
    crop_suitability: CropSuitabilityResult
    climate_info: dict[str, Any] | None
    radar_df: pd.DataFrame
    warnings: list[str] = field(default_factory=list)
    methodology_disclaimer: str = ""


def _build_radar_scores(params: dict[str, float]) -> pd.DataFrame:
    """Compute transparent 0-100 agronomic desirability sub-scores for visualization."""
    rows: list[dict[str, Any]] = []
    # pH optimality centered at 7.0
    if "pH" in params:
        ph = params["pH"]
        score = max(0.0, 100.0 - abs(ph - 7.0) * 28.0)
        rows.append({"axis": "pH Balance", "score": round(score, 1), "raw": f"{ph:.2f}"})
    if "EC" in params:
        ec = params["EC"]
        score = max(0.0, min(100.0, 100.0 - max(0.0, ec - 0.8) * 35.0))
        rows.append({"axis": "Low Salinity (EC)", "score": round(score, 1), "raw": f"{ec:.2f} dS/m"})
    if "OC" in params:
        oc = params["OC"]
        score = max(0.0, min(100.0, (oc / 0.75) * 100.0))
        rows.append({"axis": "Organic Carbon", "score": round(score, 1), "raw": f"{oc:.2f}%"})
    if "N" in params:
        n_v = params["N"]
        score = max(0.0, min(100.0, (n_v / 350.0) * 100.0))
        rows.append({"axis": "Available N", "score": round(score, 1), "raw": f"{n_v:.0f} kg/ha"})
    if "P" in params:
        p_v = params["P"]
        score = max(0.0, min(100.0, (p_v / 25.0) * 100.0))
        rows.append({"axis": "Available P", "score": round(score, 1), "raw": f"{p_v:.1f} kg/ha"})
    if "K" in params:
        k_v = params["K"]
        score = max(0.0, min(100.0, (k_v / 280.0) * 100.0))
        rows.append({"axis": "Available K", "score": round(score, 1), "raw": f"{k_v:.0f} kg/ha"})
    if "bulk_density" in params:
        bd = params["bulk_density"]
        score = max(0.0, min(100.0, 100.0 - max(0.0, bd - 1.35) * 160.0))
        rows.append({"axis": "Porosity (BD)", "score": round(score, 1), "raw": f"{bd:.2f} g/cm3"})
    return pd.DataFrame(rows)


def evaluate_full_soil_profile(
    params: dict[str, float | None],
    latitude: float | None = None,
    longitude: float | None = None,
    use_live_climate: bool = False,
) -> FullSoilProfileResult:
    """Evaluate soil health, USDA texture, physical structure, and FAO crop suitability."""
    clean_params = {
        k: float(v)
        for k, v in params.items()
        if v is not None and np.isfinite(float(v))
    }
    if not clean_params:
        raise ValueError("Provide at least one numeric soil measurement.")

    warnings: list[str] = []
    # Map lowercase/aliases for chemical profile
    chem_in: dict[str, float] = {}
    for k in ("pH", "EC", "OC", "N", "P", "K"):
        if k in clean_params:
            chem_in[k] = clean_params[k]

    if not chem_in:
        # Provide minimal placeholder only if only physical props supplied — avoid fabricating nutrients
        chem_res = SoilProfileResult(
            ratings={},
            sqi_score=None,
            sqi_category="Physical Only (No Chemical Parameters Provided)",
            parameters_used=[],
            parameters_excluded=list(PARAM_LABELS.keys()),
            unverified_parameters={},
            source={},
            banner="No nutrient/pH/EC values entered; ICAR chemical index skipped.",
        )
        warnings.append("Chemical SQI skipped because pH/EC/OC/N/P/K values were not provided.")
    else:
        chem_res = assess_soil_profile(
            ph=chem_in.get("pH"),
            ec=chem_in.get("EC"),
            organic_carbon=chem_in.get("OC"),
            nitrogen=chem_in.get("N"),
            phosphorus=chem_in.get("P"),
            potassium=chem_in.get("K"),
        )

    tex_class, tex_warns = classify_usda_texture(
        clean_params.get("sand"),
        clean_params.get("silt"),
        clean_params.get("clay"),
    )
    warnings.extend(tex_warns)
    phys_extras = _interpret_physical_extras(clean_params)

    climate_info: dict[str, Any] | None = None
    rainfall_mm = None
    temp_c = None
    if use_live_climate and latitude is not None and longitude is not None:
        try:
            climate_info = fetch_climate(float(latitude), float(longitude))
            if not climate_info.get("error"):
                rainfall_mm = climate_info.get("annual_rainfall_mm")
                temp_c = climate_info.get("mean_temp_c")
            else:
                warnings.append(f"Climate lookup unavailable: {climate_info['error']}")
        except Exception as exc:
            warnings.append(f"Climate lookup failed: {exc}")

    crop_res = assess_crops(
        ph=clean_params.get("pH"),
        ec=clean_params.get("EC"),
        organic_carbon=clean_params.get("OC"),
        nitrogen=clean_params.get("N"),
        phosphorus=clean_params.get("P"),
        potassium=clean_params.get("K"),
        annual_rainfall=rainfall_mm,
        temperature=temp_c,
    )
    crop_res.crop_verdicts.sort(
        key=lambda c: float(c.suitability_score if c.suitability_score is not None else -1.0),
        reverse=True,
    )

    radar_df = _build_radar_scores(clean_params)
    disclaimer = (
        "How these scores work: Nutrient & salt ratings use published ICAR-IISS limits; "
        "soil texture (Sand / Loam / Clay) uses the USDA triangle; crop fit uses FAO EcoCrop rules. "
        "The 0-100 Soil Quality Index (SQI) is a simple rule-based heuristic guide — not a trained ML crop-yield prediction."
    )

    return FullSoilProfileResult(
        chemical_profile=chem_res,
        texture_class=tex_class,
        physical_interpretations=phys_extras,
        crop_suitability=crop_res,
        climate_info=climate_info,
        radar_df=radar_df,
        warnings=warnings,
        methodology_disclaimer=disclaimer,
    )


def build_soil_profile_report_markdown(
    params: dict[str, float | None],
    result: FullSoilProfileResult,
) -> str:
    """Create downloadable Markdown diagnostic report for a soil profile."""
    lines = ["# Soil Profile & Agronomic Diagnostic Report", ""]
    lines.append(f"- **Overall Chemical Status**: {result.chemical_profile.sqi_category or 'Unclassified'}")
    if result.chemical_profile.sqi_score is not None:
        lines.append(
            f"- **Heuristic SQI (ICAR Weighted)**: {result.chemical_profile.sqi_score:.1f}/100 "
            f"({len(result.chemical_profile.parameters_used)} rated chemical parameters)"
        )
    if result.texture_class:
        lines.append(f"- **USDA Soil Texture Class**: {result.texture_class}")
    lines.append("")

    if result.chemical_profile.ratings:
        lines.append("## Chemical & Fertility Ratings (ICAR-IISS)")
        lines.append("| Parameter | Value | Rating | Guidance |")
        lines.append("|---|---|---|---|")
        for pname, r in result.chemical_profile.ratings.items():
            if r.value is not None:
                lines.append(
                    f"| {PARAM_LABELS.get(pname, pname)} | {r.value} {r.unit} | {r.rating_class or 'N/A'} | {r.guidance or ''} |"
                )
        lines.append("")

    if result.physical_interpretations:
        lines.append("## Physical Soil Conditions")
        lines.append("| Parameter | Value | Rating | Note |")
        lines.append("|---|---|---|---|")
        for item in result.physical_interpretations:
            lines.append(f"| {item['parameter']} | {item['value']} | {item['rating']} | {item['note']} |")
        lines.append("")

    if result.crop_suitability.crop_verdicts:
        lines.append("## Top Suitable Crops (FAO EcoCrop / Salinity Rules)")
        lines.append("| Rank | Crop | Suitability | Score (%) | Limiting Factors |")
        lines.append("|---|---|---|---|---|")
        for idx, c in enumerate(result.crop_suitability.crop_verdicts[:8], 1):
            lims = "; ".join(c.limiting_parameters) if c.limiting_parameters else "None"
            sc = f"{c.suitability_score:.1f}%" if c.suitability_score is not None else "N/A"
            lines.append(f"| {idx} | {c.crop} | {c.verdict} | {sc} | {lims} |")
        lines.append("")

    lines.append("## Methodology Note")
    lines.append(result.methodology_disclaimer)
    return "\n".join(lines)


def profile_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Evaluate batch CSV rows into ICAR status, SQI, USDA texture, and top crop."""
    col_aliases = {
        "ph": "pH",
        "ec": "EC",
        "oc": "OC",
        "soc": "OC",
        "oc_pct": "OC",
        "n": "N",
        "p": "P",
        "k": "K",
        "moisture": "moisture",
        "sand": "sand",
        "sand_pct": "sand",
        "silt": "silt",
        "silt_pct": "silt",
        "clay": "clay",
        "clay_pct": "clay",
        "bulk_density": "bulk_density",
        "bd": "bulk_density",
    }
    lower_map = {str(c).lower().strip(): str(c) for c in df.columns}
    resolved: dict[str, str] = {}
    for alias, std_name in col_aliases.items():
        if alias in lower_map and std_name not in resolved:
            resolved[std_name] = lower_map[alias]

    warnings: list[str] = []
    if not resolved:
        raise ValueError("No recognizable soil profile columns found (e.g., pH, EC, OC, N, P, K, sand, silt, clay).")

    out_rows: list[dict[str, Any]] = []
    for idx, row in df.iterrows():
        params: dict[str, float | None] = {}
        for std_name, col_name in resolved.items():
            val = pd.to_numeric(row[col_name], errors="coerce")
            params[std_name] = None if pd.isna(val) else float(val)

        if not any(v is not None for v in params.values()):
            continue
        res = evaluate_full_soil_profile(params)
        top_crop = res.crop_suitability.crop_verdicts[0].crop if res.crop_suitability.crop_verdicts else "Insufficient data"
        out_rows.append(
            {
                "row_index": idx,
                "pH": params.get("pH"),
                "EC": params.get("EC"),
                "OC": params.get("OC"),
                "usda_texture": res.texture_class or "N/A",
                "sqi_heuristic": round(res.chemical_profile.sqi_score, 1) if res.chemical_profile.sqi_score is not None else np.nan,
                "soil_status": res.chemical_profile.sqi_category or "Unclassified",
                "top_crop_rule_based": top_crop,
            }
        )
    if not out_rows:
        warnings.append("No valid non-empty numeric rows could be profiled.")
    return pd.DataFrame(out_rows), warnings
