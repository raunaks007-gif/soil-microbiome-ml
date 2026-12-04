"""Honest model evaluation metrics and prediction artifact persistence."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS_DIR = PROJECT_ROOT / "outputs" / "predictions"


def compute_regression_metrics(
    y_true: Any,
    y_pred: Any,
    n_features: int | None = None,
) -> dict[str, float | int | None]:
    """Compute R2, Adjusted R2, MAE, MSE, RMSE, Bias, and RPD without clipping."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(yt) & np.isfinite(yp)
    yt = yt[mask]
    yp = yp[mask]
    n = int(len(yt))
    if n < 2:
        return {
            "n_samples": n,
            "r2": None,
            "adjusted_r2": None,
            "mae": None,
            "mse": None,
            "rmse": None,
            "bias": None,
            "rpd": None,
        }

    r2 = float(r2_score(yt, yp))
    mae = float(mean_absolute_error(yt, yp))
    mse = float(mean_squared_error(yt, yp))
    rmse = float(np.sqrt(mse))
    bias = float(np.mean(yp - yt))
    sd = float(np.std(yt, ddof=1)) if n > 1 else 0.0
    rpd = float(sd / rmse) if rmse > 1e-12 else None

    adj_r2: float | None = None
    if n_features is not None and n_features >= 1 and n > n_features + 1:
        adj_r2 = float(1.0 - (1.0 - r2) * (n - 1) / (n - n_features - 1))

    return {
        "n_samples": n,
        "r2": round(r2, 4),
        "adjusted_r2": round(adj_r2, 4) if adj_r2 is not None else None,
        "mae": round(mae, 4),
        "mse": round(mse, 4),
        "rmse": round(rmse, 4),
        "bias": round(bias, 4),
        "rpd": round(rpd, 4) if rpd is not None else None,
    }


def compute_classification_metrics(
    y_true: Any,
    y_pred: Any,
    y_proba: Any = None,
    labels: list[Any] | None = None,
) -> dict[str, Any]:
    """Compute accuracy, precision, recall, F1, ROC-AUC, and confusion matrix."""
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    n = int(len(yt))
    if n == 0:
        return {
            "n_samples": 0,
            "accuracy": None,
            "balanced_accuracy": None,
            "precision_weighted": None,
            "recall_weighted": None,
            "f1_weighted": None,
            "roc_auc": None,
            "confusion_matrix": [],
            "class_labels": [],
        }

    if labels is None:
        class_labels = sorted({str(v) for v in yt} | {str(v) for v in yp})
        yt_s = yt.astype(str)
        yp_s = yp.astype(str)
        cm = confusion_matrix(yt_s, yp_s, labels=class_labels).tolist()
    else:
        class_labels = [str(x) for x in labels]
        yt_s = yt.astype(str)
        yp_s = yp.astype(str)
        cm = confusion_matrix(yt_s, yp_s, labels=class_labels).tolist()

    acc = float(accuracy_score(yt, yp))
    b_acc = float(balanced_accuracy_score(yt, yp))
    prec = float(precision_score(yt, yp, average="weighted", zero_division=0))
    rec = float(recall_score(yt, yp, average="weighted", zero_division=0))
    f1 = float(f1_score(yt, yp, average="weighted", zero_division=0))

    roc_val: float | None = None
    if y_proba is not None and len(np.unique(yt)) >= 2:
        try:
            proba = np.asarray(y_proba, dtype=float)
            if proba.ndim == 2 and proba.shape[0] == n:
                if proba.shape[1] == 2:
                    roc_val = float(roc_auc_score(yt, proba[:, 1]))
                else:
                    roc_val = float(
                        roc_auc_score(yt, proba, multi_class="ovr", average="weighted")
                    )
        except Exception:
            roc_val = None

    return {
        "n_samples": n,
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(b_acc, 4),
        "precision_weighted": round(prec, 4),
        "recall_weighted": round(rec, 4),
        "f1_weighted": round(f1, 4),
        "roc_auc": round(roc_val, 4) if roc_val is not None else None,
        "confusion_matrix": cm,
        "class_labels": class_labels,
    }


def assess_model_reliability(
    task_type: str,
    cv_metrics: dict[str, Any] | None,
    test_metrics: dict[str, Any] | None,
    baseline_metrics: dict[str, Any] | None = None,
    n_train: int = 0,
    n_test: int = 0,
    is_leakage_free: bool = True,
    distribution_shift_flag: bool = False,
) -> str:
    """Assign transparent prompt-defined reliability status for Tab 5 & Model History."""
    if not test_metrics:
        return "Not evaluated"
    if not is_leakage_free:
        return "Limited validation"
    if n_train < 40 or n_test < 10:
        return "Insufficient data"
    if distribution_shift_flag:
        return "Distribution shift detected"

    cv_m = cv_metrics or {}
    if task_type == "regression":
        tr2 = test_metrics.get("r2")
        cr2 = cv_m.get("r2")
        trmse = test_metrics.get("rmse")
        brmse = (baseline_metrics or {}).get("rmse")
        beats = (brmse is None or (trmse is not None and trmse < brmse))
        if tr2 is None:
            return "Not evaluated"
        if cr2 is not None and ((cr2 - tr2) > 0.35 or (tr2 < -0.5)):
            return "Distribution shift detected"
        if tr2 >= 0.45 and (cr2 is None or cr2 >= 0.30) and n_test >= 25 and beats:
            return "Validated within tested domain"
        if tr2 > 0.0 and beats:
            return "Limited validation"
        return "Limited validation"

    # Classification
    acc = test_metrics.get("balanced_accuracy") or test_metrics.get("accuracy")
    if acc is None:
        return "Not evaluated"
    if acc >= 0.55 and n_test >= 20:
        return "Validated within tested domain"
    return "Limited validation"


def save_prediction_artifacts(
    run_id: str,
    y_true: Any,
    y_pred: Any,
    split_label: str = "test",
    meta_df: pd.DataFrame | None = None,
    task_type: str = "regression",
    y_proba: Any = None,
    class_labels: list[str] | None = None,
    predictions_dir: Path | None = None,
) -> str:
    """Persist paired actual/predicted/residual values to outputs/predictions/*.csv."""
    out_dir = predictions_dir or PREDICTIONS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_id = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in run_id)
    out_path = out_dir / f"{safe_id}_{split_label}.csv"

    df_out = pd.DataFrame({"y_true": np.asarray(y_true), "y_pred": np.asarray(y_pred)})
    if task_type == "regression":
        yt_f = pd.to_numeric(df_out["y_true"], errors="coerce")
        yp_f = pd.to_numeric(df_out["y_pred"], errors="coerce")
        df_out["residual"] = yp_f - yt_f
    elif y_proba is not None:
        proba = np.asarray(y_proba, dtype=float)
        if proba.ndim == 2:
            for idx in range(proba.shape[1]):
                col_name = (
                    f"prob_{class_labels[idx]}"
                    if class_labels and idx < len(class_labels)
                    else f"prob_class_{idx}"
                )
                df_out[col_name] = proba[:, idx]

    if meta_df is not None and len(meta_df) == len(df_out):
        meta_reset = meta_df.reset_index(drop=True)
        for col in meta_reset.columns:
            if col not in df_out.columns:
                df_out[col] = meta_reset[col]

    df_out.to_csv(out_path, index=False)
    try:
        return str(out_path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(out_path)
