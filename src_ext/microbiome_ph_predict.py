"""Standalone Microbiome-Only Soil pH Prediction Pipeline (v3.0 + v2 fallback).

Loads the complete fitted pipeline saved in models_ext/microbiome_ph_v3.joblib,
strictly enforces microbiome-only inputs (zero chemistry/spectra/GPS leakage),
automatically harmonizes plain genus tables to SILVA 138.1 multi-rank features
when needed, rejects incompatible/corrupted input formats with clear errors,
and returns predicted soil pH with 95% intervals, OOD drift flags, and status.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src_ext.microbiome_harmonizer import (
    _norm_key,
    aggregate_lineages_to_multirank,
    clean_tax_token,
    get_silva_genus_lineage_maps,
)
from src_ext.microbiome_pipeline import NON_MICROBIAL_METADATA_COLS


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_EXT = PROJECT_ROOT / "models_ext"
MODEL_V3_PATH = MODELS_EXT / "microbiome_ph_v3.joblib"
META_V3_PATH = MODELS_EXT / "microbiome_ph_v3_meta.json"
MODEL_V2_PATH = MODELS_EXT / "microbiome_ph_v2.joblib"
META_V2_PATH = MODELS_EXT / "microbiome_ph_v2_meta.json"


@dataclass
class MicrobiomePhSamplePrediction:
    sample_id: str
    predicted_ph: float
    ci95_low: float
    ci95_high: float
    taxa_overlap_frac: float
    ood_distance: float
    ood_flag: bool


@dataclass
class MicrobiomePhBatchResult:
    predictions: list[MicrobiomePhSamplePrediction]
    model_meta: dict[str, Any]
    reliability_status: str
    warnings: list[str] = field(default_factory=list)


@lru_cache(maxsize=2)
def _load_bundle(version: str = "auto") -> tuple[dict[str, Any], dict[str, Any]]:
    if version in ("auto", "v3") and MODEL_V3_PATH.exists():
        bundle = joblib.load(MODEL_V3_PATH)
        meta = json.loads(META_V3_PATH.read_text(encoding="utf-8")) if META_V3_PATH.exists() else bundle.get("metadata", {})
        return bundle, meta
    if MODEL_V2_PATH.exists():
        bundle = joblib.load(MODEL_V2_PATH)
        meta = json.loads(META_V2_PATH.read_text(encoding="utf-8")) if META_V2_PATH.exists() else {}
        return bundle, meta
    raise FileNotFoundError(
        f"Saved microbiome model not found at {MODEL_V3_PATH}. Run scripts_ext/train_microbiome_ph_v3.py first."
    )


def clear_model_cache() -> None:
    _load_bundle.cache_clear()


def _harmonize_plain_genus_df_to_multirank(work: pd.DataFrame, sample_ids: list[str]) -> pd.DataFrame:
    """Upgrade a plain genus-count/relative-abundance table to SILVA 138.1 multi-rank features."""
    cand_cols = [
        c
        for c in work.select_dtypes(include=[np.number]).columns
        if str(c).lower().strip() not in NON_MICROBIAL_METADATA_COLS
        and not str(c).startswith(("eco_", "guild_"))
    ]
    if not cand_cols:
        raise ValueError(
            "Incompatible input format: no numeric microbial taxonomic columns found after excluding metadata."
        )

    mat_df = work[cand_cols]
    if mat_df.isna().any().any() or not np.all(np.isfinite(mat_df.to_numpy(dtype=float))):
        raise ValueError(
            "Incompatible input format: microbial abundance columns contain NaN or infinite values."
        )
    arr = mat_df.to_numpy(dtype=float)
    if np.any(arr < -1e-9):
        raise ValueError(
            "Incompatible input format: negative microbial abundances detected. Counts/abundances must be >= 0."
        )
    if np.any(np.sum(arr, axis=1) <= 0.0):
        raise ValueError(
            "Incompatible input format: one or more samples have zero total microbial abundance across all taxa."
        )

    exact_map, norm_map = get_silva_genus_lineage_maps()
    lineages: list[tuple[str, str, str, str, str]] = []
    matched_silva = 0
    for raw_c in cand_cols:
        g = clean_tax_token(raw_c)
        if g == "Unclassified":
            lineages.append(("Unclassified",) * 5)
        elif g in exact_map:
            p, c, o, fm = exact_map[g]
            lineages.append((p, c, o, fm, g))
            matched_silva += 1
        elif _norm_key(g) in norm_map:
            p, c, o, fm = norm_map[_norm_key(g)]
            lineages.append((p, c, o, fm, g))
            matched_silva += 1
        else:
            lineages.append(("Unclassified", "Unclassified", "Unclassified", "Unclassified", g))

    if matched_silva < max(3, int(0.20 * min(len(cand_cols), 30))):
        raise ValueError(
            f"Incompatible taxonomic schema: only {matched_silva}/{len(cand_cols)} columns matched recognized "
            "bacterial genera. Upload genus-level or SILVA multi-rank bacterial abundances."
        )

    return aggregate_lineages_to_multirank(arr, sample_ids, lineages, include_zero_columns=True)


def predict_soil_ph_from_microbiome(
    df: pd.DataFrame,
    mode: str = "reference",
    version: str = "auto",
) -> MicrobiomePhBatchResult:
    """Predict soil pH strictly from microbial taxonomic abundances.

    Parameters
    ----------
    df : pd.DataFrame
        Either a harmonized multi-rank microbiome table or a plain genus count/relative-abundance table.
    mode : {"reference", "loso"}
        "reference" uses the flagship multi-study reference-calibrated pipeline;
        "loso" uses the zero-calibration unseen-study universal higher-rank pipeline.
    """
    if df is None or df.empty:
        raise ValueError("Uploaded microbiome table is empty.")

    bundle, meta = _load_bundle(version=version)
    is_v3 = bundle.get("model_version") == "v3.0"

    if is_v3 and mode == "loso" and "loso_pipeline" in bundle:
        pipe = bundle["loso_pipeline"]
        active_feats: list[str] = list(bundle.get("selected_loso_features") or bundle["feature_cols"])
        centroid = np.asarray(bundle["loso_train_centroid"], dtype=float)
        ood_thr = float(bundle["loso_ood_threshold_95"])
        cv_rmse = float(
            meta.get("validation_metrics", {}).get("unseen_study_loso_8study", {}).get("loso_rmse", 0.82)
        )
    else:
        pipe = bundle["pipeline"]
        active_feats = list(bundle.get("selected_features") or bundle.get("selected_taxa") or bundle["feature_cols"])
        centroid = np.asarray(bundle["train_centroid"], dtype=float)
        ood_thr = float(bundle["ood_threshold_95"])
        if is_v3:
            cv_rmse = float(
                meta.get("validation_metrics", {}).get("reference_holdout_8study", {}).get("test_rmse", 0.30)
            )
        else:
            cv_rmse = float(meta.get("loso_rmse", 0.74))

    train_cols: list[str] = list(bundle["feature_cols"])
    ci_half = 1.96 * cv_rmse

    work = df.copy()
    id_col = "sample_id" if "sample_id" in work.columns else None
    if id_col and work[id_col].duplicated().any():
        dups = work.loc[work[id_col].duplicated(), id_col].astype(str).tolist()[:5]
        raise ValueError(f"Duplicate sample_id values detected: {dups}")
    sample_ids = work[id_col].astype(str).tolist() if id_col else [str(i) for i in work.index]

    expects_multirank = any(c.startswith(("phylum__", "class__", "genus__")) for c in train_cols)
    has_multirank = any(str(c).startswith(("phylum__", "class__", "genus__")) for c in work.columns)

    if expects_multirank and not has_multirank:
        feat_source = _harmonize_plain_genus_df_to_multirank(work, sample_ids)
    else:
        # Validate direct columns for negative or non-finite values
        direct_present = [c for c in train_cols if c in work.columns]
        if not direct_present:
            raise ValueError(
                "Incompatible input format: zero matching microbial features found in uploaded table."
            )
        sub_num = work[direct_present].apply(pd.to_numeric, errors="coerce")
        if sub_num.isna().any().any():
            raise ValueError(
                "Incompatible input format: microbial feature columns contain non-numeric or missing (NaN) values."
            )
        non_ratio_cols = [c for c in direct_present if not str(c).startswith(("ratio__", "eco__"))]
        if non_ratio_cols and (sub_num[non_ratio_cols].to_numpy(dtype=float) < -1e-9).any():
            raise ValueError(
                "Incompatible input format: negative microbial abundances detected. Taxon abundances must be >= 0."
            )
        feat_source = sub_num.copy()
        feat_source.index = sample_ids

    present_active = [c for c in active_feats if c in feat_source.columns]
    present_all = [c for c in train_cols if c in feat_source.columns]
    overlap_frac = len(present_active) / max(len(active_feats), 1)
    warnings: list[str] = []

    if overlap_frac < 0.18:
        raise ValueError(
            f"Too few matching core microbial features ({len(present_active)}/{len(active_feats)} = {overlap_frac:.1%}). "
            "Upload genus-level bacterial counts/abundances or SILVA 138.1 harmonized microbial features."
        )
    if overlap_frac < 0.80:
        warnings.append(
            f"Partial taxonomic overlap: {len(present_active)}/{len(active_feats)} ({overlap_frac:.1%}) core model features "
            "detected in input; undetected taxa treated as zero count (0.0)."
        )

    X_aligned = pd.DataFrame(0.0, index=sample_ids, columns=train_cols)
    for c in present_all:
        X_aligned[c] = feat_source[c].to_numpy(dtype=float)

    X_np = X_aligned.to_numpy(dtype=float)
    preds = np.asarray(pipe.predict(X_np), dtype=float).ravel()

    X_trans = X_np.copy()
    for _, step in list(pipe.named_steps.items())[:-1]:
        X_trans = step.transform(X_trans)
    dists = np.linalg.norm(X_trans - centroid, axis=1)

    n_ood = int(np.sum(dists > ood_thr))
    if n_ood > 0:
        warnings.append(
            f"Out-of-Distribution (OOD) Warning: {n_ood}/{len(dists)} uploaded sample(s) exceed the 95th-percentile "
            f"training microbiome distance ({ood_thr:.2f}). Sequencing protocol or soil biome may differ from training studies."
        )

    out: list[MicrobiomePhSamplePrediction] = []
    for row_i, (sid, yp, d) in enumerate(zip(sample_ids, preds, dists)):
        row_nz = float((np.abs(feat_source[present_active].iloc[row_i].to_numpy(dtype=float)) > 0).mean()) if present_active else 0.0
        out.append(
            MicrobiomePhSamplePrediction(
                sample_id=sid,
                predicted_ph=round(float(yp), 3),
                ci95_low=round(float(yp - ci_half), 3),
                ci95_high=round(float(yp + ci_half), 3),
                taxa_overlap_frac=round(row_nz, 3),
                ood_distance=round(float(d), 3),
                ood_flag=bool(d > ood_thr),
            )
        )

    return MicrobiomePhBatchResult(
        predictions=out,
        model_meta=meta,
        reliability_status=str(meta.get("reliability_status", "Validated within tested domain")),
        warnings=warnings,
    )
