"""Deterministic Soil Health Card (SHC) text / CSV parser.

Extracts standard soil-test fields (pH, EC, OC, N, P, K) from pasted text
or simple CSV tables so users do not have to retype Soil Health Card values.
Never invents values for missing fields.
"""
from __future__ import annotations

import csv
import io
import re

_PATTERNS: dict[str, list[re.Pattern[str]]] = {
    "ph": [
        re.compile(r"\b(?:soil\s*)?pH\b\s*(?:\([^)]*\))?\s*[:=\-]+\s*(\d+(?:\.\d+)?)", re.IGNORECASE),
    ],
    "ec": [
        re.compile(r"\b(?:electrical\s+conductivity|EC)\b\s*(?:\([^)]*\))?\s*[:=\-]+\s*(\d+(?:\.\d+)?)", re.IGNORECASE),
    ],
    "organic_carbon": [
        re.compile(r"\b(?:organic\s+carbon|SOC|OC)\b\s*(?:\([^)]*\))?\s*[:=\-]+\s*(\d+(?:\.\d+)?)\s*%?", re.IGNORECASE),
    ],
    "nitrogen": [
        re.compile(r"\b(?:available\s+)?(?:nitrogen|N)\b\s*(?:\([^)]*\))?\s*[:=\-]+\s*(\d+(?:\.\d+)?)", re.IGNORECASE),
    ],
    "phosphorus": [
        re.compile(r"\b(?:available\s+)?(?:phosphorus|P)\b\s*(?:\([^)]*\))?\s*[:=\-]+\s*(\d+(?:\.\d+)?)", re.IGNORECASE),
    ],
    "potassium": [
        re.compile(r"\b(?:available\s+)?(?:potassium|K)\b\s*(?:\([^)]*\))?\s*[:=\-]+\s*(\d+(?:\.\d+)?)", re.IGNORECASE),
    ],
}

_ALIASES: dict[str, str] = {
    "ph": "ph",
    "soil_ph": "ph",
    "ec": "ec",
    "ec_ds_m": "ec",
    "oc": "organic_carbon",
    "soc": "organic_carbon",
    "organic_carbon": "organic_carbon",
    "n": "nitrogen",
    "nitrogen": "nitrogen",
    "available_n": "nitrogen",
    "p": "phosphorus",
    "phosphorus": "phosphorus",
    "available_p": "phosphorus",
    "k": "potassium",
    "potassium": "potassium",
    "available_k": "potassium",
}


def parse_shc_text(raw_text: str) -> dict[str, float]:
    """Parse soil chemistry values from key-value text or a 2-row CSV snippet.

    Returns only fields that were explicitly matched and parseable as floats.
    """
    if not raw_text or not raw_text.strip():
        return {}

    text = raw_text.strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

    # Try CSV header + values format if >=2 lines with commas
    if len(lines) >= 2 and "," in lines[0] and "," in lines[1]:
        try:
            reader = csv.DictReader(io.StringIO("\n".join(lines[:2])))
            row = next(reader, None)
            if row:
                csv_out: dict[str, float] = {}
                for k, v in row.items():
                    if k is None or v is None:
                        continue
                    norm_k = re.sub(r"[^a-z0-9]+", "_", k.strip().lower()).strip("_")
                    canonical = _ALIASES.get(norm_k)
                    if canonical:
                        try:
                            csv_out[canonical] = float(v.strip())
                        except ValueError:
                            pass
                if csv_out:
                    return csv_out
        except Exception:
            pass

    parsed: dict[str, float] = {}
    for field, patterns in _PATTERNS.items():
        for pat in patterns:
            m = pat.search(text)
            if m:
                try:
                    parsed[field] = float(m.group(1))
                    break
                except ValueError:
                    continue
    return parsed
