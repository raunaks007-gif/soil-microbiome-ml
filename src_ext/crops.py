"""Phase 5: Crop suitability module — rule-based crop assessment.

Compares measured soil parameters and climate data against verified crop
requirement ranges from config_ext/crop_requirements.yaml (FAO EcoCrop +
FAO Annex 1 ECe thresholds). Unverified parameters show "unknown (no range)".

Never outputs a single "best crop" without showing reasons and unknowns.
Irrigation/water availability is NOT modelled. Rainfall is an annual average.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config_ext" / "crop_requirements.yaml"


def load_crop_requirements() -> dict[str, Any]:
    with open(CONFIG_PATH, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


_REQUIREMENTS = load_crop_requirements()
_SOURCE_STATUS = _REQUIREMENTS["source"]["status"]
_CROPS = _REQUIREMENTS["crops"]

ASSESSABLE_PARAMS = [
    "pH", "EC", "organic_carbon", "nitrogen", "phosphorus",
    "potassium", "annual_rainfall", "temperature",
]


@dataclass
class ParameterAssessment:
    parameter: str
    value: float | None
    unit: str
    assessment: str
    optimal: Any
    tolerable_lo: float | None
    tolerable_hi: float | None
    source_status: str


@dataclass
class CropVerdict:
    crop: str
    verdict: str
    assessments: list[ParameterAssessment]
    limiting_parameters: list[str]
    unknown_parameters: list[str]
    n_assessed: int
    season: str = ""
    suitability_score: float | None = None
    management_notes: list[str] = field(default_factory=list)


@dataclass
class CropSuitabilityResult:
    crop_verdicts: list[CropVerdict]
    source_status: str
    banner: str
    ph_note: str | None = None


def _parse_bounds(val: Any) -> tuple[float | None, float | None]:
    """Parse either [lo, hi] list/tuple or None into (lo, hi)."""
    if isinstance(val, (list, tuple)) and len(val) == 2:
        return float(val[0]), float(val[1])
    return None, None


def _assess_parameter(
    value: float | None,
    req: dict[str, Any],
    param_key: str,
) -> ParameterAssessment:
    """Assess a single parameter against verified optimal and tolerable ranges."""
    unit = req.get("unit", "")
    source_status = req.get("status", "TO VERIFY")

    if value is None or source_status == "TO VERIFY" or req.get("optimal") is None:
        return ParameterAssessment(
            parameter=param_key,
            value=value,
            unit=unit,
            assessment="unknown (no range)",
            optimal=None,
            tolerable_lo=None,
            tolerable_hi=None,
            source_status=source_status,
        )

    optimal = req["optimal"]
    opt_lo, opt_hi = _parse_bounds(optimal)
    tol_lo, tol_hi = _parse_bounds(req.get("tolerable"))
    if tol_lo is None:
        tol_lo = req.get("tolerable_lo")
    if tol_hi is None:
        tol_hi = req.get("tolerable_hi")

    if opt_lo is not None and opt_hi is not None:
        in_optimal = opt_lo <= value <= opt_hi
    elif isinstance(optimal, (int, float)):
        in_optimal = value == float(optimal)
    else:
        in_optimal = False

    if in_optimal:
        return ParameterAssessment(
            parameter=param_key,
            value=value,
            unit=unit,
            assessment="within optimal",
            optimal=optimal,
            tolerable_lo=tol_lo,
            tolerable_hi=tol_hi,
            source_status=source_status,
        )

    if tol_lo is not None and tol_hi is not None:
        if tol_lo <= value <= tol_hi:
            return ParameterAssessment(
                parameter=param_key,
                value=value,
                unit=unit,
                assessment="within tolerable",
                optimal=optimal,
                tolerable_lo=tol_lo,
                tolerable_hi=tol_hi,
                source_status=source_status,
            )
        return ParameterAssessment(
            parameter=param_key,
            value=value,
            unit=unit,
            assessment="outside range",
            optimal=optimal,
            tolerable_lo=tol_lo,
            tolerable_hi=tol_hi,
            source_status=source_status,
        )

    return ParameterAssessment(
        parameter=param_key,
        value=value,
        unit=unit,
        assessment="unknown (no tolerable range)",
        optimal=optimal,
        tolerable_lo=None,
        tolerable_hi=None,
        source_status=source_status,
    )


def _verdict_from_assessments(
    assessments: list[ParameterAssessment],
) -> tuple[str, list[str], list[str], float | None, list[str]]:
    """Determine overall crop verdict, verified score (0-100), and gap notes."""
    n_total = len(assessments)
    n_unknown = sum(1 for a in assessments if a.assessment.startswith("unknown"))
    n_assessed = n_total - n_unknown

    if n_assessed < 3:
        return (
            "insufficient information",
            [],
            [a.parameter for a in assessments if a.assessment.startswith("unknown")],
            None,
            [],
        )

    outside = [a for a in assessments if a.assessment == "outside range"]
    tolerable = [a for a in assessments if a.assessment == "within tolerable"]
    optimal = [a for a in assessments if a.assessment == "within optimal"]

    limiting = [a.parameter for a in outside]
    unknown = [a.parameter for a in assessments if a.assessment.startswith("unknown")]

    if len(outside) > 0:
        verdict = "not suitable"
    elif len(tolerable) > len(optimal):
        verdict = "marginal"
    else:
        verdict = "suitable"

    score = round(100.0 * (len(optimal) + 0.5 * len(tolerable)) / n_assessed, 1)

    notes: list[str] = []
    for a in assessments:
        if a.parameter == "annual_rainfall" and a.assessment == "outside range" and a.value is not None and a.tolerable_lo is not None:
            if a.value < a.tolerable_lo:
                notes.append(
                    f"Rainfall ({a.value:.0f} mm/yr) below rainfed minimum ({a.tolerable_lo:.0f} mm); requires supplemental irrigation"
                )
        elif a.parameter == "EC" and a.assessment == "outside range" and a.value is not None and a.tolerable_hi is not None:
            notes.append(f"Salinity EC ({a.value:.2f} dS/m) exceeds FAO yield-loss threshold ({a.tolerable_hi:.1f} dS/m)")
        elif a.parameter == "pH" and a.assessment in {"outside range", "within tolerable"} and a.value is not None:
            opt_lo, opt_hi = _parse_bounds(a.optimal)
            if opt_hi is not None and a.value > opt_hi:
                notes.append(f"Alkaline pH ({a.value:.2f}) above optimal upper limit ({opt_hi:.1f})")
            elif opt_lo is not None and a.value < opt_lo:
                notes.append(f"Acidic pH ({a.value:.2f}) below optimal lower limit ({opt_lo:.1f})")

    return (verdict, limiting, unknown, score, notes)


def assess_crops(
    ph: float | None = None,
    ec: float | None = None,
    organic_carbon: float | None = None,
    nitrogen: float | None = None,
    phosphorus: float | None = None,
    potassium: float | None = None,
    annual_rainfall: float | None = None,
    temperature: float | None = None,
    predicted_ph_class: str | None = None,
    ph_cutoffs: dict | None = None,
) -> CropSuitabilityResult:
    """Assess suitability for all crops.

    Measured pH always takes priority over microbiome-estimated pH.
    """
    measured_ph = ph
    ph_source = "measured"
    if measured_ph is None and predicted_ph_class is not None and ph_cutoffs is not None:
        low_max = ph_cutoffs.get("low_max", 7.0)
        high_min = ph_cutoffs.get("high_min", 8.5)
        if predicted_ph_class == "Low":
            measured_ph = low_max / 2
        elif predicted_ph_class == "Medium":
            measured_ph = (low_max + high_min) / 2
        else:
            measured_ph = high_min + (high_min - low_max) / 2
        ph_source = "microbiome estimate"

    soil_values = {
        "pH": measured_ph,
        "EC": ec,
        "organic_carbon": organic_carbon,
        "nitrogen": nitrogen,
        "phosphorus": phosphorus,
        "potassium": potassium,
        "annual_rainfall": annual_rainfall,
        "temperature": temperature,
    }

    crop_verdicts = []
    for crop_name, crop_cfg in _CROPS.items():
        assessments = []
        for param_key in ASSESSABLE_PARAMS:
            req = crop_cfg["parameters"].get(param_key.lower(), {})
            value = soil_values.get(param_key)
            assessments.append(_assess_parameter(value, req, param_key))

        verdict, limiting, unknown, score, notes = _verdict_from_assessments(assessments)
        crop_verdicts.append(
            CropVerdict(
                crop=crop_name,
                verdict=verdict,
                assessments=assessments,
                limiting_parameters=limiting,
                unknown_parameters=unknown,
                n_assessed=sum(1 for a in assessments if not a.assessment.startswith("unknown")),
                season=crop_cfg.get("season", ""),
                suitability_score=score,
                management_notes=notes,
            )
        )

    ph_note = None
    if ph_source == "microbiome estimate":
        ph_note = (
            f"pH estimated from microbiome class '{predicted_ph_class}' "
            "(low confidence). Measured pH always takes priority."
        )

    banner = (
        "Rule-based assessment, not a machine-learning prediction. "
        "Irrigation/water availability is NOT modelled. Rainfall is an annual average."
    )

    return CropSuitabilityResult(
        crop_verdicts=crop_verdicts,
        source_status=_SOURCE_STATUS,
        banner=banner,
        ph_note=ph_note,
    )
