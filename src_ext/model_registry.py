"""Persistent JSON registry of evaluated ML runs for Tab 5 comparison."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import pandas as pd


from src_ext.model_evaluation import assess_model_reliability


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REGISTRY_PATH = PROJECT_ROOT / "outputs" / "reports" / "model_registry.json"
MODEL_COMPARISON_CSV_PATH = PROJECT_ROOT / "outputs" / "reports" / "model_comparison.csv"


def load_registry(path: Path | None = None) -> list[dict[str, Any]]:
    """Load all saved model evaluation records."""
    reg_path = path or DEFAULT_REGISTRY_PATH
    if not reg_path.exists():
        return []
    with open(reg_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    return data if isinstance(data, list) else []


def save_registry(records: list[dict[str, Any]], path: Path | None = None) -> Path:
    """Write the registry list to disk."""
    reg_path = path or DEFAULT_REGISTRY_PATH
    reg_path.parent.mkdir(parents=True, exist_ok=True)
    with open(reg_path, "w", encoding="utf-8") as fh:
        json.dump(records, fh, indent=2)
    return reg_path


def upsert_registry_entry(
    entry: dict[str, Any],
    path: Path | None = None,
) -> list[dict[str, Any]]:
    """Insert or replace an evaluation entry keyed by run_id."""
    records = load_registry(path)
    run_id = str(entry["run_id"])
    clean = dict(entry)
    clean.setdefault("timestamp", datetime.now(timezone.utc).isoformat(timespec="seconds"))
    replaced = False
    for idx, rec in enumerate(records):
        if str(rec.get("run_id")) == run_id:
            records[idx] = clean
            replaced = True
            break
    if not replaced:
        records.append(clean)
    save_registry(records, path)
    return records


def get_registry_dataframe(
    path: Path | None = None,
    module: str | None = None,
) -> pd.DataFrame:
    """Flatten registry records into a summary DataFrame for Tab 5."""
    records = load_registry(path)
    if module and module != "All":
        records = [r for r in records if r.get("module") == module]
    rows: list[dict[str, Any]] = []
    for rec in records:
        cv = rec.get("cv_metrics") or {}
        te = rec.get("test_metrics") or {}
        tr = rec.get("train_metrics") or {}
        bl = rec.get("baseline_metrics") or {}
        task = rec.get("task_type", "regression")
        rel_status = rec.get("reliability_status") or assess_model_reliability(
            task_type=task,
            cv_metrics=cv,
            test_metrics=te,
            baseline_metrics=bl,
            n_train=int(rec.get("n_train") or 0),
            n_test=int(rec.get("n_test") or 0),
            is_leakage_free=bool(rec.get("is_leakage_free", True)),
        )
        row: dict[str, Any] = {
            "run_id": rec.get("run_id"),
            "module": rec.get("module"),
            "stage": rec.get("stage"),
            "model_name": rec.get("model_name"),
            "dataset_name": rec.get("dataset_name"),
            "target": rec.get("target"),
            "task_type": task,
            "validation_method": rec.get("validation_method"),
            "leakage_free": bool(rec.get("is_leakage_free", True)),
            "reliability_status": rel_status,
            "n_train": rec.get("n_train"),
            "n_test": rec.get("n_test"),
            "n_features": rec.get("n_features"),
            "train_time_sec": rec.get("train_time_sec"),
            "train_r2": tr.get("r2") if task == "regression" else tr.get("accuracy"),
            "cv_primary": cv.get("r2") if task == "regression" else cv.get("balanced_accuracy", cv.get("accuracy")),
            "cv_rmse": cv.get("rmse") if task == "regression" else None,
            "test_r2": te.get("r2"),
            "test_adj_r2": te.get("adjusted_r2"),
            "test_rmse": te.get("rmse"),
            "test_mae": te.get("mae"),
            "test_mse": te.get("mse"),
            "baseline_r2": bl.get("r2") if task == "regression" else bl.get("accuracy"),
            "baseline_rmse": bl.get("rmse") if task == "regression" else None,
            "test_accuracy": te.get("accuracy"),
            "test_precision": te.get("precision_weighted"),
            "test_recall": te.get("recall_weighted"),
            "test_f1": te.get("f1_weighted"),
            "test_roc_auc": te.get("roc_auc"),
            "prediction_file": rec.get("prediction_file"),
            "model_artifact_path": rec.get("model_artifact_path"),
            "timestamp": rec.get("timestamp"),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def export_model_comparison_csv(
    registry_path: Path | None = None,
    out_csv: Path | None = None,
) -> Path:
    """Export flattened model comparison table to outputs/reports/model_comparison.csv."""
    df = get_registry_dataframe(path=registry_path)
    target = out_csv or MODEL_COMPARISON_CSV_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(target, index=False)
    return target


def load_predictions_for_run(prediction_file: str | None) -> pd.DataFrame | None:
    """Load saved predictions CSV for a registry record."""
    if not prediction_file:
        return None
    p = Path(prediction_file)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    if not p.exists():
        return None
    return pd.read_csv(p)
