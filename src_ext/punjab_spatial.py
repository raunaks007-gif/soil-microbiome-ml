"""Runtime spatial interpolation & village profile lookup for Punjab SHC (Tab 5)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_EXT = PROJECT_ROOT / "models_ext"


@lru_cache(maxsize=1)
def get_punjab_meta() -> dict[str, Any]:
    return json.loads((MODELS_EXT / "punjab_meta.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def get_village_summary() -> pd.DataFrame:
    return pd.read_csv(MODELS_EXT / "punjab_village_summary.csv")


@lru_cache(maxsize=1)
def _load_punjab_artifacts() -> dict[str, Any]:
    return joblib.load(MODELS_EXT / "punjab_spatial.joblib")


@dataclass
class PunjabSpatialResult:
    latitude: float
    longitude: float
    nearest_card_km: float
    within_footprint: bool
    max_reliable_km: float
    predicted_ph: float
    predicted_ec: float
    predicted_oc: float
    predicted_p: float
    predicted_k: float
    predicted_s: float | None = None
    predicted_zn: float | None = None
    predicted_fe: float | None = None
    predicted_mn: float | None = None
    predicted_cu: float | None = None
    warning: str | None = None


def predict_punjab_location(latitude: float, longitude: float) -> PunjabSpatialResult:
    """Interpolate all 10 Punjab SHC soil properties at a coordinate using Ajnala v3."""
    if not (-90.0 <= latitude <= 90.0) or not (-180.0 <= longitude <= 180.0):
        raise ValueError("Latitude/longitude out of valid geographic bounds.")

    art = _load_punjab_artifacts()
    meta = get_punjab_meta()
    radius_km = float(meta["earth_radius_km"])
    max_km = float(meta["max_reliable_radius_km"])

    pt_rad = np.radians([[float(latitude), float(longitude)]])
    dists_rad, _ = art["ball_tree"].query(pt_rad, k=1)
    nearest_km = float(dists_rad[0, 0] * radius_km)
    within = nearest_km <= max_km

    preds = {}
    for col, model in art["models"].items():
        preds[col] = float(model.predict(pt_rad)[0])

    warn = None
    if not within:
        warn = (
            f"OUTSIDE MAPPED AJNALA FOOTPRINT: Nearest Soil Health Card is {nearest_km:.1f} km away "
            f"(limit {max_km:.1f} km). This model was fit on 1,410 cards in Ajnala block (Amritsar); "
            "extrapolation outside that area is unreliable."
        )

    return PunjabSpatialResult(
        latitude=float(latitude),
        longitude=float(longitude),
        nearest_card_km=round(nearest_km, 2),
        within_footprint=within,
        max_reliable_km=max_km,
        predicted_ph=round(preds["pH"], 2),
        predicted_ec=round(preds["EC"], 2),
        predicted_oc=round(preds["OC"], 3),
        predicted_p=round(preds["P"], 1),
        predicted_k=round(preds["K"], 1),
        predicted_s=round(preds["S"], 1) if "S" in preds else None,
        predicted_zn=round(preds["Zn"], 2) if "Zn" in preds else None,
        predicted_fe=round(preds["Fe"], 2) if "Fe" in preds else None,
        predicted_mn=round(preds["Mn"], 2) if "Mn" in preds else None,
        predicted_cu=round(preds["Cu"], 2) if "Cu" in preds else None,
        warning=warn,
    )
