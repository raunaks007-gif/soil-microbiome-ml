"""Phase 5: Crop suitability module — rule-based crop assessment.

Compares measured soil parameters and climate data against crop requirement
ranges from config_ext/crop_requirements.yaml. All ranges are TO VERIFY
until an official source is opened — the app will show "unknown (no range)".

Never outputs a single "best crop" without showing reasons and unknowns.
Irrigation/water availability is NOT modelled. Rainfall is an annual average.
"""
from __future__ import annotations

from dataclasses import dataclass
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
    optimal: float | None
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


@dataclass
class CropSuitabilityResult:
    crop_verdicts: list[CropVerdict]
    source_status: str
    banner: str
    ph_note: str | None = None


def _assess_parameter(
    value: float | None,
    req: dict[str, Any],
    param_key: str,
) -> ParameterAssessment:
    """Assess a single parameter against crop requirements."""
    unit = req.get("unit", "")
    source_status = req.get("status", "TO VERIFY")

    if value is None:
        return ParameterAssessment(
            parameter=param_key,
            value=None,
            unit=unit,
            assessment="unknown (no range)",
            optimal=None,
            tolerable_lo=None,
            tolerable_hi=None,
            source_status=source_status,
        )

    if source_status == "TO VERIFY" or req.get("optimal") is None:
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
    tolerable_lo = req.get("tolerable_lo")
    tolerable_hi = req.get("tolerable_hi")

    if isinstance(optimal, (int, float)) and value == optimal:
        return ParameterAssessment(
            parameter=param_key,
            value=value,
            unit=unit,
            assessment="within optimal",
            optimal=optimal,
            tolerable_lo=tolerable_lo,
            tolerable_hi=tolerable_hi,
            source_status=source_status,
        )

    if tolerable_lo is not None and tolerable_hi is not None:
        if tolerable_lo <= value <= tolerable_hi:
            return ParameterAssessment(
                parameter=param_key,
                value=value,
                unit=unit,
                assessment="within tolerable",
                optimal=optimal,
                tolerable_lo=tolerable_lo,
                tolerable_hi=tolerable_hi,
                source_status=source_status,
            )
        return ParameterAssessment(
            parameter=param_key,
            value=value,
            unit=unit,
            assessment="outside range",
            optimal=optimal,
            tolerable_lo=tolerable_lo,
            tolerable_hi=tolerable_hi,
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
) -> tuple[str, list[str], list[str]]:
    """Determine overall crop verdict from parameter assessments."""
    n_total = len(assessments)
    n_unknown = sum(
        1 for a in assessments
        if a.assessment == "unknown (no range)" or a.assessment == "unknown (no tolerable range)"
    )
    n_assessed = n_total - n_unknown

    if n_assessed < 3:
        return (
            "insufficient information",
            [],
            [a.parameter for a in assessments if a.assessment.startswith("unknown")],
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

    return (verdict, limiting, unknown)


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
            if param_key == "pH":
                value = measured_ph
            assessments.append(_assess_parameter(value, req, param_key))

        verdict, limiting, unknown = _verdict_from_assessments(assessments)

        for a in assessments:
            if a.source_status == "TO VERIFY":
                a.assessment = "unknown (no range)"

        crop_verdicts.append(
            CropVerdict(
                crop=crop_name,
                verdict=verdict,
                assessments=assessments,
                limiting_parameters=limiting,
                unknown_parameters=unknown,
                n_assessed=sum(1 for a in assessments if not a.assessment.startswith("unknown")),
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