"""Phase 3: Microbiome -> pH class prediction module.

Provides predict_ph_class(df_counts) that applies the frozen Set B + RandomForest
model to an uploaded genus-count CSV. All preprocessing reuses the research
pipeline's MicrobiomeEnvPreprocessor and clr_transform (read-only import, P6).

All accuracy numbers are READ from saved result files (P9) — never hard-coded.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_TABLES_DIR = PROJECT_ROOT / "results" / "tables"

_MODEL_PATH = MODELS_DIR / "final_rf_model.joblib"
_PREP_PATH = MODELS_DIR / "final_preprocessor.joblib"
_META_PATH = MODELS_DIR / "model_meta.json"
_CUTOFFS_PATH = MODELS_DIR / "ph_cutoffs.json"
_TRAIN_CLR_PATH = MODELS_DIR / "training_clr_matrix.npy"
_TRAIN_META_PATH = MODELS_DIR / "training_sample_metadata.csv"

MIN_READS = 5000
MIN_GENERA_PRESENCE_FRAC = 0.30
CLASS_LABELS = ["Low", "Medium", "High"]

if not _MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Final model not found at {_MODEL_PATH}. Run "
        "scripts_ext/train_final_model.py first."
    )


def _load_artifacts() -> dict[str, Any]:
    model = joblib.load(_MODEL_PATH)
    prep = joblib.load(_PREP_PATH)
    with open(_META_PATH, encoding="utf-8") as fh:
        meta = json.load(fh)
    with open(_CUTOFFS_PATH, encoding="utf-8") as fh:
        cutoffs = json.load(fh)
    training_clr = np.load(_TRAIN_CLR_PATH)
    training_sample_meta = pd.read_csv(_TRAIN_META_PATH)
    return {
        "model": model,
        "prep": prep,
        "meta": meta,
        "cutoffs": cutoffs,
        "training_clr": training_clr,
        "training_sample_meta": training_sample_meta,
    }


_ART = _load_artifacts()
_model: Any = _ART["model"]
_prep: Any = _ART["prep"]
_meta: dict[str, Any] = _ART["meta"]
_cutoffs: dict[str, float] = _ART["cutoffs"]
_training_clr: np.ndarray = _ART["training_clr"]
_training_sample_meta: pd.DataFrame = _ART["training_sample_meta"]

_training_genera: list[str] = list(_meta["training_genera"])
_n_training_genera = len(_training_genera)
_ood_threshold_90: float = float(_meta["ood_threshold_90"])
_training_studies = _training_sample_meta["study_id"].to_numpy()


# ---- Read research results from saved files (P9) ----
_model_comparison = pd.read_csv(RESULTS_TABLES_DIR / "model_comparison.csv")
_micro_row = _model_comparison[
    (_model_comparison["task"] == "classification")
    & (_model_comparison["feature_set"] == "B")
    & (_model_comparison["model"] == "RandomForest")
]
LOSO_BALANCED_ACCURACY = float(_micro_row["balanced_accuracy_mean"].iloc[0])
LOSO_BALANCED_ACCURACY_STD = float(_micro_row["balanced_accuracy_std"].iloc[0])

_perm_df = pd.read_csv(RESULTS_TABLES_DIR / "permutation_test.csv")
PERMUTATION_P_VALUE = float(_perm_df["p_value"].iloc[0])


@dataclass
class SamplePrediction:
    sample_id: str
    predicted_class: str
    class_probabilities: dict[str, float]
    ph_class_range: str
    total_reads: float
    training_genera_presence_frac: float
    reads_not_used_frac: float
    ood_distance: float
    ood_flag: bool
    ood_threshold: float


@dataclass
class PredictionResult:
    predictions: list[SamplePrediction]
    model_info: dict[str, Any]
    warnings: list[str] = field(default_factory=list)


def _compute_ood_distance(clr_row: np.ndarray) -> float:
    """Aitchison distance (Euclidean on CLR) to nearest training sample."""
    diffs = _training_clr - clr_row.reshape(1, -1)
    dists = np.sqrt(np.sum(diffs ** 2, axis=1))
    return float(np.min(dists))


def predict_ph_class(df_counts: pd.DataFrame) -> PredictionResult:
    """Predict pH class (Low/Medium/High) from genus count data.

    Parameters
    ----------
    df_counts : pd.DataFrame
        Rows = samples, columns = genera, values = raw read counts (non-negative integers).
        Index should be sample IDs.

    Returns
    -------
    PredictionResult
        Per-sample predictions with probabilities, OOD flags, and model info.

    Raises
    ------
    ValueError
        If input is empty, has duplicate IDs, negative values, or non-numeric data.
    """
    warnings: list[str] = []

    # ---- Validate input ----
    if df_counts is None or len(df_counts) == 0:
        raise ValueError("Input file is empty: no samples found.")
    if df_counts.index.has_duplicates:
        dups = df_counts.index[df_counts.index.duplicated()].tolist()
        raise ValueError(f"Duplicate sample IDs found: {dups[:5]}")

    counts_arr = df_counts.to_numpy(dtype=float)
    if np.any(counts_arr < 0):
        raise ValueError("Negative read counts found. Counts must be non-negative.")
    if not np.all(np.isfinite(counts_arr)):
        raise ValueError("Non-finite values (NaN/inf) found in count data.")

    # ---- Per-sample QC: min 5,000 reads ----
    total_reads = counts_arr.sum(axis=1)
    low_read_mask = total_reads < MIN_READS
    if np.any(low_read_mask):
        low_samples = df_counts.index[low_read_mask].tolist()
        raise ValueError(
            f"Samples with < {MIN_READS:,} total reads (QC fail): {low_samples[:5]}"
        )

    # ---- Alignment to training genera ----
    input_cols = set(df_counts.columns)
    training_genus_set = set(_training_genera)
    aligned_data = np.zeros((len(df_counts), _n_training_genera), dtype=float)
    for j, gname in enumerate(_training_genera):
        if gname in input_cols:
            aligned_data[:, j] = df_counts[gname].to_numpy(dtype=float)

    # File-level compatibility: what fraction of TRAINING genera appear as columns
    # in the input? If too few training genera are missing from the input, the
    # data is incompatible with the model.
    training_genus_set = set(_training_genera)
    input_cols = set(df_counts.columns)
    training_found_in_input = training_genus_set & input_cols
    training_found_frac = len(training_found_in_input) / _n_training_genera
    if training_found_frac < MIN_GENERA_PRESENCE_FRAC:
        raise ValueError(
            f"Only {training_found_frac:.1%} of the model's {_n_training_genera} "
            f"training genera are present in the input file (need >= {MIN_GENERA_PRESENCE_FRAC:.0%}). "
            f"The data may use different genus names or taxonomic resolution."
        )

    # Reads not used (genera not in training set)
    extra_genera = input_cols - training_genus_set
    reads_not_used_fracs = []
    for i in range(len(df_counts)):
        total = float(total_reads[i])
        if total > 0:
            extra_reads = sum(
                float(df_counts.iloc[i][g]) for g in extra_genera if g in df_counts.columns
            )
            reads_not_used_fracs.append(extra_reads / total)
        else:
            reads_not_used_fracs.append(0.0)

    # ---- Per-sample presence of training genera (informational only) ----
    presence_fracs = []
    for i in range(len(df_counts)):
        present = int(np.sum(aligned_data[i] > 0))
        presence_fracs.append(present / _n_training_genera)

    # ---- CLR transform using the fitted preprocessor (Set B = microbiome only) ----
    genus_df = pd.DataFrame(aligned_data, index=df_counts.index, columns=_training_genera)

    meta_df = pd.DataFrame(
        {"sample_id": df_counts.index.tolist()},
        index=df_counts.index,
    )
    meta_df["latitude"] = np.nan
    meta_df["longitude"] = np.nan
    meta_df["is_rhizosphere"] = 0.0

    X = _prep.transform(genus_df, meta_df)

    # ---- Predict ----
    class_probs = _model.predict_proba(X)
    class_indices = _model.predict(X)

    prob_dict_list = []
    for i in range(len(df_counts)):
        probs = {}
        for cls_label in CLASS_LABELS:
            cls_idx = CLASS_LABELS.index(cls_label)
            if cls_idx in _model.classes_:
                col_idx = list(_model.classes_).index(cls_idx)
                probs[cls_label] = float(class_probs[i][col_idx])
            else:
                probs[cls_label] = 0.0
        prob_dict_list.append(probs)

    predicted_classes = [CLASS_LABELS[int(c)] for c in class_indices]

    # ---- pH range from cut-offs ----
    low_max = _cutoffs["low_max"]
    high_min = _cutoffs["high_min"]

    def ph_range_for_class(cls: str) -> str:
        if cls == "Low":
            return f"pH <= {low_max:.2f}"
        elif cls == "Medium":
            return f"{low_max:.2f} < pH <= {high_min:.2f}"
        else:
            return f"pH > {high_min:.2f}"

    # ---- OOD check ----
    from src.compositional import clr_transform as _clr
    pseudocount = getattr(_prep, "pseudocount", 0.5)
    clr_values = _clr(genus_df, pseudocount=pseudocount)

    ood_distances = []
    ood_flags = []
    for i in range(len(df_counts)):
        dist = _compute_ood_distance(clr_values.to_numpy()[i])
        ood_distances.append(dist)
        ood_flags.append(dist > _ood_threshold_90)

    if np.any(ood_flags):
        ood_samples = df_counts.index[np.array(ood_flags)].tolist()
        warnings.append(
            f"OOD warning: {len(ood_samples)} sample(s) are far from training data "
            f"(Aitchison distance > {_ood_threshold_90:.1f}): {ood_samples[:5]}. "
            f"Predictions for these samples are unreliable."
        )

    warnings.append(
        "Model was trained on 16S V3 and V3-V4 amplicon data from Indian agricultural soils. "
        "If your data used a different hypervariable region or primers, predictions may be unreliable."
    )

    # ---- Build predictions ----
    predictions = []
    for i in range(len(df_counts)):
        predictions.append(
            SamplePrediction(
                sample_id=df_counts.index[i],
                predicted_class=predicted_classes[i],
                class_probabilities=prob_dict_list[i],
                ph_class_range=ph_range_for_class(predicted_classes[i]),
                total_reads=float(total_reads[i]),
                training_genera_presence_frac=presence_fracs[i],
                reads_not_used_frac=reads_not_used_fracs[i],
                ood_distance=ood_distances[i],
                ood_flag=ood_flags[i],
                ood_threshold=_ood_threshold_90,
            )
        )

    model_info = {
        "model_type": _meta["model_type"],
        "feature_set": _meta["feature_set"],
        "target": _meta["target"],
        "n_training_samples": _meta["n_samples"],
        "n_training_studies": _meta["n_studies"],
        "training_studies": _meta["studies"],
        "n_training_genera": _meta["n_genera"],
        "loso_balanced_accuracy": LOSO_BALANCED_ACCURACY,
        "loso_balanced_accuracy_std": LOSO_BALANCED_ACCURACY_STD,
        "permutation_p_value": PERMUTATION_P_VALUE,
        "ph_cutoffs": _cutoffs,
        "ood_threshold_90": _ood_threshold_90,
        "hyperparameters": _meta["hyperparameters"],
    }

    return PredictionResult(
        predictions=predictions,
        model_info=model_info,
        warnings=warnings,
    )