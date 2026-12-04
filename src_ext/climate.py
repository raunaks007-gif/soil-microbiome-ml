"""Phase 5: Climate data module — NASA POWER long-term averages.

Fetches long-term average annual rainfall and mean temperature from NASA POWER
(Prediction Of Worldwide Energy Resources) — a documented public API.
Results are cached in results_ext/climate_cache/.

Always displays the data source, period, and that values are climatological
averages, not forecasts or current-season values. Never fabricates values.
If NASA POWER is unreachable, falls back to manual entry in the app.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "results_ext" / "climate_cache"

NASA_POWER_BASE = "https://power.larc.nasa.gov/api/temporal/climatology/point"
NASA_POWER_PARAMETERS = "PRECTOTCORR,T2M"

CACHE_EXPIRY_DAYS = 30
_MONTH_DAYS = {
    "JAN": 31, "FEB": 28, "MAR": 31, "APR": 30, "MAY": 31, "JUN": 30,
    "JUL": 31, "AUG": 31, "SEP": 30, "OCT": 31, "NOV": 30, "DEC": 31,
}


def _cache_key(lat: float, lon: float) -> str:
    h = hashlib.sha256(f"{lat:.4f},{lon:.4f}".encode()).hexdigest()[:16]
    return f"climate_{lat:.4f}_{lon:.4f}_{h}.json"


def _cache_path(lat: float, lon: float) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / _cache_key(lat, lon)


def _is_cache_valid(cache_path: Path) -> bool:
    if not cache_path.exists():
        return False
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        cached_at = datetime.fromisoformat(data["cached_at_utc"])
        age_days = (datetime.now(timezone.utc) - cached_at).days
        return age_days < CACHE_EXPIRY_DAYS
    except Exception:
        return False


def _parse_climatology_response(
    data: dict[str, Any], latitude: float, longitude: float
) -> dict[str, Any]:
    """Parse NASA POWER GeoJSON Feature (or FeatureCollection) climatology payload."""
    if "properties" in data:
        properties = data["properties"]
    else:
        features = data.get("features", [])
        if not features:
            return {
                "error": "No data returned from NASA POWER",
                "source": "NASA POWER",
                "latitude": latitude,
                "longitude": longitude,
            }
        properties = features[0].get("properties", {})

    parameter_data = properties.get("parameter", {})
    precip_monthly = parameter_data.get("PRECTOTCORR", {})
    temp_monthly = parameter_data.get("T2M", {})

    months_present = [m for m in _MONTH_DAYS if m in precip_monthly and m in temp_monthly]
    if len(months_present) != 12:
        return {
            "error": "Incomplete monthly data from NASA POWER",
            "source": "NASA POWER",
            "latitude": latitude,
            "longitude": longitude,
        }

    # PRECTOTCORR is in mm/day per month; sum(month_mean * days_in_month) -> mm/year
    annual_rainfall = sum(float(precip_monthly[m]) * _MONTH_DAYS[m] for m in _MONTH_DAYS)
    mean_temperature = float(
        temp_monthly["ANN"]
        if "ANN" in temp_monthly
        else sum(float(temp_monthly[m]) for m in _MONTH_DAYS) / 12.0
    )

    header = data.get("header", {})
    period = header.get("range", "20-year NASA POWER AG climatology (MERRA2)")
    return {
        "annual_rainfall_mm": round(annual_rainfall, 1),
        "mean_temperature_c": round(mean_temperature, 1),
        "source": "NASA POWER (Prediction Of Worldwide Energy Resources)",
        "source_url": "https://power.larc.nasa.gov/",
        "period": period,
        "latitude": latitude,
        "longitude": longitude,
        "disclaimer": (
            "Climatological long-term average, not a forecast or current-season value. "
            "Rainfall is annual total; temperature is annual mean."
        ),
        "cached_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def fetch_climate(latitude: float, longitude: float) -> dict[str, Any]:
    """Fetch long-term average climate data from NASA POWER."""
    cache_file = _cache_path(latitude, longitude)

    if _is_cache_valid(cache_file):
        try:
            return json.loads(cache_file.read_text(encoding="utf-8"))
        except Exception:
            pass

    params = {
        "parameters": NASA_POWER_PARAMETERS,
        "community": "AG",
        "longitude": longitude,
        "latitude": latitude,
        "format": "JSON",
    }

    try:
        resp = requests.get(NASA_POWER_BASE, params=params, timeout=30)
        resp.raise_for_status()
        result = _parse_climatology_response(resp.json(), latitude, longitude)
        if "error" not in result:
            try:
                cache_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
            except Exception:
                pass
        return result
    except requests.exceptions.RequestException as e:
        return {
            "error": f"NASA POWER request failed: {e!s}",
            "source": "NASA POWER",
            "latitude": latitude,
            "longitude": longitude,
        }
    except Exception as e:
        return {
            "error": f"Unexpected error fetching climate data: {e!s}",
            "source": "NASA POWER",
            "latitude": latitude,
            "longitude": longitude,
        }
