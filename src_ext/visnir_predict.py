"""Runtime inference module for OSSL Vis-NIR Soil Spectroscopy ML (Tab 4)."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import requests
from scipy.signal import savgol_filter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_EXT = PROJECT_ROOT / "models_ext"
DEFAULT_HF_MODEL_REPO = "ankur0078/soil-intelligence-models"


def _ensure_model_file(filename: str) -> Path:
    """Return local model path, fetching once from remote mirror when omitted from git (>100 MB)."""
    path = MODELS_EXT / filename
    if path.is_file():
        return path

    url_override = os.environ.get(f"SOIL_URL_{filename.upper().replace('.', '_')}", "").strip()
    repo = os.environ.get("SOIL_HF_MODEL_REPO", DEFAULT_HF_MODEL_REPO).strip()
    url = url_override or f"https://huggingface.co/{repo}/resolve/main/{filename}"

    MODELS_EXT.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".joblib.tmp")
    try:
        with requests.get(url, stream=True, timeout=300) as resp:
            resp.raise_for_status()
            with open(tmp_path, "wb") as fh:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        fh.write(chunk)
        tmp_path.replace(path)
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise FileNotFoundError(
            f"Could not locate {filename} locally or download from {url}. "
            "Upload visnir_models.joblib and mir_models.joblib using scripts_ext/upload_large_models_hf.py."
        ) from exc
    return path


def _preprocess_spectra(X_raw: np.ndarray, mode: str) -> np.ndarray:
    def _snv(A: np.ndarray) -> np.ndarray:
        mu = A.mean(axis=1, keepdims=True)
        sd = A.std(axis=1, keepdims=True)
        return (A - mu) / np.where(sd == 0, 1.0, sd)

    if mode == "snv_refl":
        return _snv(X_raw)
    X_abs = -np.log10(np.clip(X_raw, 1e-4, None))
    X_snv = _snv(X_abs)
    X_sg1 = _snv(savgol_filter(X_abs, window_length=15, polyorder=2, deriv=1, axis=1))
    if mode == "sg1":
        return X_sg1
    if mode == "abs+sg1":
        return np.hstack([X_snv, X_sg1])
    raise ValueError(f"Unknown spectral mode: {mode}")


@lru_cache(maxsize=2)
def get_visnir_meta() -> dict[str, Any]:
    return json.loads((MODELS_EXT / "visnir_meta.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=2)
def get_mir_meta() -> dict[str, Any]:
    return json.loads((MODELS_EXT / "mir_meta.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _load_visnir_artifacts(modality: str = "visnir") -> tuple[dict[str, Any], np.ndarray, dict[str, Any]]:
    if modality == "mir":
        models = joblib.load(_ensure_model_file("mir_models.joblib"))
        ref_snv = np.load(MODELS_EXT / "mir_ref_snv.npy")
        meta = get_mir_meta()
        return models, ref_snv, meta
    models = joblib.load(_ensure_model_file("visnir_models.joblib"))
    ref_snv = np.load(MODELS_EXT / "visnir_ref_snv.npy")
    meta = get_visnir_meta()
    return models, ref_snv, meta


@dataclass
class VisNirSamplePrediction:
    sample_id: str
    predicted_ph: float
    predicted_oc_pct: float
    predicted_sand_pct: float
    predicted_clay_pct: float
    ood_distance_snv: float
    ood_flag: bool
    ood_threshold: float


@dataclass
class VisNirPredictionResult:
    predictions: list[VisNirSamplePrediction]
    model_meta: dict[str, Any]
    warnings: list[str] = field(default_factory=list)


def predict_soil_from_spectra(
    df_spectra: pd.DataFrame,
    modality: str | None = None,
) -> VisNirPredictionResult:
    """Predict soil pH, Organic Carbon %, sand %, and clay % from Vis-NIR or MIR spectra."""
    if df_spectra is None or len(df_spectra) == 0:
        raise ValueError("Spectral CSV is empty.")
    if df_spectra.index.has_duplicates:
        raise ValueError("Duplicate sample IDs found in spectral CSV.")

    # Auto-detect MIR vs Vis-NIR cleanly while keeping >=90% Vis-NIR fallback for partial inputs
    if modality is None:
        mir_present = any(str(c).startswith("scan_mir.") for c in df_spectra.columns)
        vis_present = any(str(c).startswith("scan_visnir.") for c in df_spectra.columns)
        chosen_mod = "mir" if (mir_present and not vis_present and (MODELS_EXT / "mir_models.joblib").exists()) else "visnir"
    else:
        chosen_mod = modality.lower().replace("-", "")

    models, ref_snv, meta = _load_visnir_artifacts(chosen_mod)
    expected_cols: list[str] = list(meta["spectral_columns"])
    present_cols = [c for c in expected_cols if c in df_spectra.columns]
    overlap = len(present_cols) / len(expected_cols)
    mod_label = "MIR" if chosen_mod == "mir" else "Vis-NIR"
    col_hint = "(scan_mir.600_abs .. scan_mir.4000_abs)" if chosen_mod == "mir" else "(scan_visnir.350_ref .. scan_visnir.2500_ref)"
    if overlap < 0.90:
        raise ValueError(
            f"Only {overlap:.1%} of expected {len(expected_cols)} {mod_label} columns "
            f"{col_hint} are present (need >= 90%)."
        )

    aligned = df_spectra.reindex(columns=expected_cols).apply(pd.to_numeric, errors="coerce")
    X_raw = aligned.interpolate(axis=1, limit_direction="both").to_numpy(dtype=float)
    if not np.all(np.isfinite(X_raw)):
        raise ValueError("Spectral matrix contains non-finite values after interpolation.")

    warnings: list[str] = []
    if chosen_mod == "visnir" and (np.any(X_raw < 0) or np.any(X_raw > 1.5)):
        warnings.append(
            "Some reflectance values fall outside typical [0, 1] diffuse reflectance range; verify units."
        )
    elif chosen_mod == "mir" and (np.any(X_raw < -0.5) or np.any(X_raw > 6.0)):
        warnings.append(
            "Some MIR absorbance values fall outside typical [0, 5] absorbance range; verify units."
        )

    # Precompute legacy feature matrices only if needed; v2 pipeline_raw accepts X_raw directly
    feats_by_mode: dict[str, np.ndarray] = {"snv_refl": _preprocess_spectra(X_raw, "snv_refl")}
    for spec in models.values():
        m = spec["mode"]
        if m != "pipeline_raw" and m not in feats_by_mode:
            feats_by_mode[m] = _preprocess_spectra(X_raw, m)

    preds_by_target: dict[str, np.ndarray] = {}
    for tname, spec in models.items():
        if spec["mode"] == "pipeline_raw":
            val_p = np.ravel(spec["estimator"].predict(X_raw))
        else:
            X_in = feats_by_mode[spec["mode"]]
            raw_p = np.ravel(spec["estimator"].predict(X_in))
            val_p = np.expm1(np.clip(raw_p, 0.0, None)) if spec.get("use_log1p", False) else raw_p
        preds_by_target[tname] = np.clip(val_p, spec["clip_min"], spec["clip_max"])

    # SNV OOD check
    X_snv = feats_by_mode["snv_refl"]
    ood_thr = float(meta["ood_threshold_95_snv"])
    ood_dists = []
    ood_flags = []
    for i in range(len(X_snv)):
        dists = np.sqrt(np.sum((ref_snv - X_snv[i].reshape(1, -1)) ** 2, axis=1))
        dmin = float(np.min(dists))
        ood_dists.append(dmin)
        ood_flags.append(dmin > ood_thr)

    if any(ood_flags):
        warnings.append(
            f"OOD warning: {sum(ood_flags)} spectral sample(s) exceed 95th-pct SNV distance ({ood_thr:.2f})."
        )
    clay_ind = meta.get("targets", {}).get("clay_pct", {}).get("india_holdout_r2")
    if clay_ind is not None and float(clay_ind) < 0.0:
        warnings.append(
            f"Note on held-out India OSSL validation ({mod_label}): clay_pct has negative India-only transfer R2 ({float(clay_ind):.2f}) "
            "despite high global/unseen-country accuracy; use local calibration for regional clay."
        )

    sample_preds = []
    for i in range(len(df_spectra)):
        sample_preds.append(
            VisNirSamplePrediction(
                sample_id=str(df_spectra.index[i]),
                predicted_ph=round(float(preds_by_target["pH"][i]), 2),
                predicted_oc_pct=round(float(preds_by_target["OC_pct"][i]), 3),
                predicted_sand_pct=round(float(preds_by_target["sand_pct"][i]), 1),
                predicted_clay_pct=round(float(preds_by_target["clay_pct"][i]), 1),
                ood_distance_snv=round(ood_dists[i], 2),
                ood_flag=ood_flags[i],
                ood_threshold=round(ood_thr, 2),
            )
        )

    return VisNirPredictionResult(
        predictions=sample_preds,
        model_meta=meta,
        warnings=warnings,
    )
