"""Unified dataset validation helpers for Soil Intelligence tabs.

Performs non-destructive inspection of uploaded or bundled tables:
missingness, duplicates, dtype inference, IQR outliers, coordinate validity,
soil texture sum integrity, and common laboratory unit-scale checks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


PUNJAB_BOUNDS = {
    "lat_min": 29.4,
    "lat_max": 32.7,
    "lon_min": 73.7,
    "lon_max": 77.1,
}

DEFAULT_BOUNDS: dict[str, tuple[float, float]] = {
    "ph": (0.0, 14.0),
    "ec": (0.0, 100.0),
    "oc": (0.0, 60.0),
    "n": (0.0, 10000.0),
    "p": (0.0, 5000.0),
    "k": (0.0, 10000.0),
    "moisture": (0.0, 100.0),
    "sand": (0.0, 100.0),
    "silt": (0.0, 100.0),
    "clay": (0.0, 100.0),
    "bulk_density": (0.2, 2.8),
}


@dataclass
class ValidationResult:
    valid: bool
    n_rows: int
    n_cols: int
    duplicate_rows: int
    missing_summary: dict[str, int]
    missing_pct: dict[str, float]
    numeric_cols: list[str]
    categorical_cols: list[str]
    outlier_counts: dict[str, int]
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    info: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "n_rows": self.n_rows,
            "n_cols": self.n_cols,
            "duplicate_rows": self.duplicate_rows,
            "missing_total": int(sum(self.missing_summary.values())),
            "numeric_cols": len(self.numeric_cols),
            "categorical_cols": len(self.categorical_cols),
            "errors": self.errors,
            "warnings": self.warnings,
            "info": self.info,
        }


def _find_col(columns: list[str], candidates: tuple[str, ...]) -> str | None:
    lower_map = {c.lower().strip(): c for c in columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


def detect_target_type(series: pd.Series) -> str:
    """Infer whether a target column should be modeled as classification or regression."""
    clean = series.dropna()
    if clean.empty:
        return "regression"
    if pd.api.types.is_bool_dtype(clean) or pd.api.types.is_object_dtype(clean) or isinstance(clean.dtype, pd.CategoricalDtype) or pd.api.types.is_string_dtype(clean):
        return "classification"
    n_unique = int(clean.nunique())
    is_int_like = pd.api.types.is_integer_dtype(clean) or bool(np.all(np.isclose(clean.to_numpy(dtype=float) % 1.0, 0.0)))
    if is_int_like and ((n_unique <= 4 and len(clean) >= 6) or (n_unique <= 10 and (n_unique / max(len(clean), 1)) <= 0.25)):
        return "classification"
    return "regression"


def detect_highly_correlated_pairs(
    df_num: pd.DataFrame,
    threshold: float = 0.95,
    max_cols: int = 120,
) -> list[tuple[str, str, float]]:
    """Return pairs of numeric columns with |Pearson r| >= threshold."""
    if df_num.empty or df_num.shape[1] < 2:
        return []
    sub = df_num.iloc[:, :max_cols].copy()
    variances = sub.var(numeric_only=True)
    keep = variances[variances > 0].index.tolist()
    if len(keep) < 2:
        return []
    corr = sub[keep].corr().abs()
    pairs: list[tuple[str, str, float]] = []
    cols = corr.columns.tolist()
    arr = corr.to_numpy()
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = float(arr[i, j])
            if np.isfinite(val) and val >= threshold:
                pairs.append((cols[i], cols[j], round(val, 4)))
    pairs.sort(key=lambda x: x[2], reverse=True)
    return pairs


def validate_dataframe(
    df: pd.DataFrame | None,
    required_cols: list[str] | None = None,
    numeric_bounds: dict[str, tuple[float, float]] | None = None,
    check_texture_sum: bool = False,
    check_coordinates: bool = False,
    check_punjab_bounds: bool = False,
    coord_cols: tuple[str, str] = ("latitude", "longitude"),
    unit_checks: bool = True,
    max_outlier_cols: int = 80,
) -> ValidationResult:
    """Validate structure, missingness, duplicates, outliers, and physical soil rules."""
    if df is None or not isinstance(df, pd.DataFrame):
        return ValidationResult(
            valid=False,
            n_rows=0,
            n_cols=0,
            duplicate_rows=0,
            missing_summary={},
            missing_pct={},
            numeric_cols=[],
            categorical_cols=[],
            outlier_counts={},
            errors=["No valid tabular dataset provided."],
        )

    n_rows, n_cols = int(df.shape[0]), int(df.shape[1])
    errors: list[str] = []
    warnings: list[str] = []
    info: list[str] = []

    if n_rows == 0 or n_cols == 0:
        errors.append("Dataset is empty (zero rows or zero columns).")
        return ValidationResult(
            valid=False,
            n_rows=n_rows,
            n_cols=n_cols,
            duplicate_rows=0,
            missing_summary={},
            missing_pct={},
            numeric_cols=[],
            categorical_cols=[],
            outlier_counts={},
            errors=errors,
        )

    if required_cols:
        missing_req = [c for c in required_cols if c not in df.columns]
        if missing_req:
            errors.append(f"Missing required column(s): {', '.join(missing_req)}")

    # Duplicate rows check (hashable columns safely)
    try:
        dup_rows = int(df.duplicated().sum())
    except TypeError:
        dup_rows = int(df.astype(str).duplicated().sum())
    if dup_rows > 0:
        warnings.append(f"Found {dup_rows} exact duplicate row(s).")

    missing_counts = df.isna().sum()
    missing_summary = {str(col): int(cnt) for col, cnt in missing_counts.items() if int(cnt) > 0}
    missing_pct = {
        str(col): round(100.0 * int(cnt) / n_rows, 2)
        for col, cnt in missing_counts.items()
        if int(cnt) > 0
    }
    if missing_summary:
        high_miss = [f"{c} ({p:.1f}%)" for c, p in missing_pct.items() if p >= 30.0]
        if high_miss:
            warnings.append(
                "Columns with >=30% missing values: " + ", ".join(high_miss[:8])
            )
        else:
            info.append(
                f"{len(missing_summary)} column(s) contain missing values (max {max(missing_pct.values()):.1f}%)."
            )

    numeric_cols = df.select_dtypes(include=[np.number]).columns.astype(str).tolist()
    categorical_cols = [str(c) for c in df.columns if str(c) not in numeric_cols]

    # Constant or all-NaN columns
    all_nan_cols = [str(c) for c in df.columns if df[c].isna().all()]
    if all_nan_cols:
        warnings.append(f"{len(all_nan_cols)} column(s) are entirely empty (all NaN).")

    # IQR outlier counts (sample first max_outlier_cols to avoid slowdowns on high-dim spectra)
    outlier_counts: dict[str, int] = {}
    for col in numeric_cols[:max_outlier_cols]:
        vals = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(vals) < 8:
            continue
        q1 = float(vals.quantile(0.25))
        q3 = float(vals.quantile(0.75))
        iqr = q3 - q1
        if iqr <= 0:
            continue
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((vals < lo) | (vals > hi)).sum())
        if n_out > 0:
            outlier_counts[col] = n_out
    if outlier_counts:
        top_out = sorted(outlier_counts.items(), key=lambda x: x[1], reverse=True)[:4]
        info.append(
            "IQR outliers flagged in: "
            + ", ".join(f"{k} ({v})" for k, v in top_out)
        )

    # Coordinate validation
    if check_coordinates:
        lat_col = _find_col(list(df.columns), (coord_cols[0].lower(), "lat", "latitude"))
        lon_col = _find_col(list(df.columns), (coord_cols[1].lower(), "lon", "lng", "longitude"))
        if not lat_col or not lon_col:
            errors.append(
                f"Coordinate columns not found (expected '{coord_cols[0]}' and '{coord_cols[1]}')."
            )
        else:
            lat = pd.to_numeric(df[lat_col], errors="coerce")
            lon = pd.to_numeric(df[lon_col], errors="coerce")
            invalid_coords = int((lat.isna() | lon.isna() | (lat < -90) | (lat > 90) | (lon < -180) | (lon > 180)).sum())
            if invalid_coords == n_rows:
                errors.append("All rows have missing or invalid latitude/longitude coordinates.")
            elif invalid_coords > 0:
                warnings.append(f"{invalid_coords} row(s) have invalid or missing coordinates.")

            valid_mask = lat.notna() & lon.notna() & lat.between(-90, 90) & lon.between(-180, 180)
            if check_punjab_bounds and valid_mask.any():
                out_pb = int(
                    (
                        valid_mask
                        & (
                            (lat < PUNJAB_BOUNDS["lat_min"])
                            | (lat > PUNJAB_BOUNDS["lat_max"])
                            | (lon < PUNJAB_BOUNDS["lon_min"])
                            | (lon > PUNJAB_BOUNDS["lon_max"])
                        )
                    ).sum()
                )
                if out_pb > 0:
                    warnings.append(
                        f"{out_pb} coordinate(s) fall outside Punjab bounding box ({PUNJAB_BOUNDS['lat_min']}-{PUNJAB_BOUNDS['lat_max']} N, {PUNJAB_BOUNDS['lon_min']}-{PUNJAB_BOUNDS['lon_max']} E)."
                    )
            if valid_mask.sum() > 1:
                coord_pairs = pd.DataFrame({"lat": lat[valid_mask].round(6), "lon": lon[valid_mask].round(6)})
                unique_coords = int(len(coord_pairs.drop_duplicates()))
                if unique_coords < int(valid_mask.sum()):
                    warnings.append(
                        f"{int(valid_mask.sum())} rows share only {unique_coords} unique GPS coordinates. "
                        "Coordinate-grouped spatial validation is required to prevent spatial leakage."
                    )

    # Soil texture sum check (sand + silt + clay ~= 100%)
    if check_texture_sum:
        sand_c = _find_col(list(df.columns), ("sand", "sand_pct", "sand_%"))
        silt_c = _find_col(list(df.columns), ("silt", "silt_pct", "silt_%"))
        clay_c = _find_col(list(df.columns), ("clay", "clay_pct", "clay_%"))
        if sand_c and silt_c and clay_c:
            s_v = pd.to_numeric(df[sand_c], errors="coerce")
            si_v = pd.to_numeric(df[silt_c], errors="coerce")
            c_v = pd.to_numeric(df[clay_c], errors="coerce")
            complete = s_v.notna() & si_v.notna() & c_v.notna()
            if complete.any():
                tot = s_v[complete] + si_v[complete] + c_v[complete]
                bad = int(((tot < 98.0) | (tot > 102.0)).sum())
                if bad > 0:
                    warnings.append(
                        f"Soil texture sum (sand+silt+clay) differs from 100% by >2% in {bad}/{int(complete.sum())} complete row(s)."
                    )

    # Physical unit-scale checks
    bounds_to_check = dict(DEFAULT_BOUNDS) if unit_checks else {}
    if numeric_bounds:
        bounds_to_check.update({k.lower(): v for k, v in numeric_bounds.items()})

    if bounds_to_check:
        alias_map = {
            "ph": ("ph", "ph_water", "ph_h2o", "soil_ph"),
            "ec": ("ec", "ec_ds_m", "ec_dsm"),
            "oc": ("oc", "oc_pct", "soc", "soc_pct", "organic_carbon"),
            "n": ("n", "n_kg_ha", "nitrogen", "available_n"),
            "p": ("p", "p_kg_ha", "phosphorus", "available_p"),
            "k": ("k", "k_kg_ha", "potassium", "available_k"),
            "moisture": ("moisture", "moisture_pct", "soil_moisture"),
            "sand": ("sand", "sand_pct"),
            "silt": ("silt", "silt_pct"),
            "clay": ("clay", "clay_pct"),
            "bulk_density": ("bulk_density", "bd", "bd_g_cm3"),
        }
        for key, (lo, hi) in bounds_to_check.items():
            cands = alias_map.get(key, (key,))
            col = _find_col(list(df.columns), cands)
            if not col or col not in numeric_cols:
                continue
            vals = pd.to_numeric(df[col], errors="coerce").dropna()
            if vals.empty:
                continue
            out_rng = int(((vals < lo) | (vals > hi)).sum())
            if out_rng > 0:
                warnings.append(
                    f"Column '{col}' has {out_rng} value(s) outside expected physical range [{lo}, {hi}]."
                )
            if key == "oc" and float(vals.median()) > 10.0 and float(vals.max()) <= 60.0:
                warnings.append(
                    f"Column '{col}' median is {vals.median():.2f} — verify whether units are g/kg instead of %."
                )
            if key == "ec" and float(vals.median()) > 20.0:
                warnings.append(
                    f"Column '{col}' median is {vals.median():.2f} — verify whether units are uS/cm or mS/m instead of dS/m."
                )

    return ValidationResult(
        valid=len(errors) == 0,
        n_rows=n_rows,
        n_cols=n_cols,
        duplicate_rows=dup_rows,
        missing_summary=missing_summary,
        missing_pct=missing_pct,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        outlier_counts=outlier_counts,
        errors=errors,
        warnings=warnings,
        info=info,
    )
