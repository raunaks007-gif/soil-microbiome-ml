"""Phase 5: Nested LOSO CV modelling, baselines, permutation test, learning curve, pooled metrics, and verdict."""

from __future__ import annotations

import itertools
import json
import sys
import warnings
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.metrics")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from xgboost import XGBClassifier, XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.features import MicrobiomeEnvPreprocessor
from src.utils import PROJECT_ROOT, load_config, setup_logger

LOGGER = setup_logger("phase5_models", PROJECT_ROOT / "logs" / "phase5_models.log")


def param_grid_iter(grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    keys = list(grid.keys())
    return [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]


def make_model(task: str, model_name: str, params: dict[str, Any], seed: int = 42):
    if task == "classification":
        if model_name == "Dummy":
            return DummyClassifier(strategy="most_frequent")
        if model_name == "LogisticRegression":
            return LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed, **params)
        if model_name == "RandomForest":
            return RandomForestClassifier(class_weight="balanced", random_state=seed, n_jobs=1, **params)
        if model_name == "XGBoost":
            return XGBClassifier(random_state=seed, eval_metric="mlogloss", n_jobs=1, **params)
    else:
        if model_name == "Dummy":
            return DummyRegressor(strategy="mean")
        if model_name == "Ridge":
            return Ridge(random_state=seed, **params)
        if model_name == "RandomForest":
            return RandomForestRegressor(random_state=seed, n_jobs=1, **params)
        if model_name == "XGBoost":
            return XGBRegressor(random_state=seed, n_jobs=1, **params)
    raise ValueError(f"Unknown task/model: {task}/{model_name}")


def get_grid(task: str, model_name: str) -> list[dict[str, Any]]:
    if model_name == "Dummy":
        return [{}]
    if model_name == "LogisticRegression":
        return param_grid_iter({"C": [0.01, 0.1, 1.0, 10.0]})
    if model_name == "Ridge":
        return param_grid_iter({"alpha": [0.1, 1.0, 10.0, 100.0]})
    if model_name == "RandomForest":
        return param_grid_iter({"n_estimators": [300, 600], "max_depth": [None, 10], "min_samples_leaf": [1, 3]})
    if model_name == "XGBoost":
        return param_grid_iter({"max_depth": [3, 5], "learning_rate": [0.05, 0.1], "n_estimators": [200, 400], "subsample": [0.8]})
    raise ValueError(model_name)


def compute_tertile_labels(y_train: np.ndarray, y_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute tertile cutpoints strictly on y_train and apply to both y_train and y_test."""
    q1, q2 = np.quantile(y_train, [1.0 / 3.0, 2.0 / 3.0])
    if q1 == q2:
        q1 = np.quantile(y_train, 0.33)
        q2 = np.quantile(y_train, 0.67) + 1e-6
    y_tr_cls = np.digitize(y_train, bins=[q1, q2], right=False)
    y_te_cls = np.digitize(y_test, bins=[q1, q2], right=False)
    return y_tr_cls, y_te_cls


def safe_roc_auc(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    present = np.unique(y_true)
    if len(present) < 2:
        return float("nan")
    if len(present) == 2:
        pos = present[1]
        return float(roc_auc_score((y_true == pos).astype(int), y_proba[:, pos]))
    try:
        return float(roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro"))
    except Exception:
        return float("nan")


def load_aligned_data(cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    meta = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "metadata.csv")
    genus = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "genus_counts.csv", index_col=0)
    assert not genus.index.has_duplicates, "Duplicate sample_ids in genus_counts.csv"

    min_reads = int(cfg["qc"]["min_reads_per_sample"])
    keep_pos = np.flatnonzero(genus.sum(axis=1).to_numpy() >= min_reads)
    genus = genus.iloc[keep_pos].copy()

    meta = meta.set_index("sample_id", drop=False)
    assert not meta.index.has_duplicates, "Duplicate sample_ids in metadata.csv"
    meta = meta.loc[genus.index].copy()
    assert genus.index.equals(meta.index), "Index mismatch between genus and metadata"
    meta["is_rhizosphere"] = (meta["rhizosphere_or_bulk"] == "rhizosphere").astype(float)
    return genus, meta


def run_nested_loso(
    genus: pd.DataFrame,
    meta: pd.DataFrame,
    cfg: dict[str, Any],
    center_clr_by_study: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    seed = int(cfg["seed"])
    env_cols = ["latitude", "longitude", "is_rhizosphere"]
    logo = LeaveOneGroupOut()
    groups = meta["study_id"].to_numpy()
    y_cont = meta["pH"].to_numpy(dtype=float)

    n_total = len(meta)
    small_n = n_total < int(cfg["features"]["small_n_threshold"])
    max_genera = int(cfg["features"]["small_n_max_genera"]) if small_n else None

    clf_models = ["Dummy", "LogisticRegression", "RandomForest"] + ([] if small_n else ["XGBoost"])
    reg_models = ["Dummy", "Ridge", "RandomForest"] + ([] if small_n else ["XGBoost"])

    fold_data: dict[tuple[str, str], dict[str, Any]] = {}
    for feat_set in ["A", "B", "C"]:
        for tr_idx, te_idx in logo.split(genus, y_cont, groups=groups):
            test_study = str(meta.iloc[te_idx]["study_id"].iloc[0])
            g_tr, g_te = genus.iloc[tr_idx], genus.iloc[te_idx]
            m_tr, m_te = meta.iloc[tr_idx], meta.iloc[te_idx]
            y_tr_raw, y_te_raw = y_cont[tr_idx], y_cont[te_idx]

            prep = MicrobiomeEnvPreprocessor(
                feature_set=feat_set,
                min_prevalence_frac=float(cfg["features"]["min_prevalence_frac"]),
                min_prevalence_studies=int(cfg["features"]["min_prevalence_studies"]),
                pseudocount=float(cfg["features"]["clr_pseudocount"]),
                max_genera=max_genera,
                center_clr_by_study=center_clr_by_study,
                env_cols=env_cols,
            )
            prep.fit(g_tr, m_tr)
            X_tr = prep.transform(g_tr, m_tr)
            X_te = prep.transform(g_te, m_te)

            n_tr_studies = m_tr["study_id"].nunique()
            inner_cv = GroupKFold(n_splits=min(int(cfg["cv"]["inner_max_splits"]), n_tr_studies))
            inner_splits = []
            for itr, iva in inner_cv.split(g_tr, y_tr_raw, groups=m_tr["study_id"].to_numpy()):
                prep_in = MicrobiomeEnvPreprocessor(
                    feature_set=feat_set,
                    min_prevalence_frac=float(cfg["features"]["min_prevalence_frac"]),
                    min_prevalence_studies=int(cfg["features"]["min_prevalence_studies"]),
                    pseudocount=float(cfg["features"]["clr_pseudocount"]),
                    max_genera=max_genera,
                    center_clr_by_study=center_clr_by_study,
                    env_cols=env_cols,
                )
                prep_in.fit(g_tr.iloc[itr], m_tr.iloc[itr])
                inner_splits.append((
                    prep_in.transform(g_tr.iloc[itr], m_tr.iloc[itr]),
                    prep_in.transform(g_tr.iloc[iva], m_tr.iloc[iva]),
                    y_tr_raw[itr],
                    y_tr_raw[iva],
                ))
            fold_data[(feat_set, test_study)] = {
                "X_tr": X_tr,
                "X_te": X_te,
                "y_tr_raw": y_tr_raw,
                "y_te_raw": y_te_raw,
                "inner_splits": inner_splits,
            }

    per_study_rows = []
    best_params_log = {}
    studies_order = sorted(meta["study_id"].unique())

    for task, model_list in [("classification", clf_models), ("regression", reg_models)]:
        for feat_set in ["A", "B", "C"]:
            for model_name in model_list:
                if model_name == "Dummy" and feat_set != "A":
                    continue
                grid = get_grid(task, model_name)
                for test_study in studies_order:
                    fd = fold_data[(feat_set, test_study)]
                    X_tr, X_te = fd["X_tr"], fd["X_te"]
                    y_tr_raw, y_te_raw = fd["y_tr_raw"], fd["y_te_raw"]
                    if task == "classification":
                        y_tr, y_te = compute_tertile_labels(y_tr_raw, y_te_raw)
                    else:
                        y_tr, y_te = y_tr_raw, y_te_raw

                    best_params = grid[0]
                    if len(grid) > 1:
                        best_score = -np.inf
                        for params in grid:
                            scores = []
                            for X_itr, X_iva, yi_tr_raw, yi_va_raw in fd["inner_splits"]:
                                if task == "classification":
                                    yi_tr, yi_va = compute_tertile_labels(yi_tr_raw, yi_va_raw)
                                else:
                                    yi_tr, yi_va = yi_tr_raw, yi_va_raw
                                clf = make_model(task, model_name, params, seed=seed)
                                clf.fit(X_itr, yi_tr)
                                pred = clf.predict(X_iva)
                                if task == "classification":
                                    scores.append(balanced_accuracy_score(yi_va, pred))
                                else:
                                    scores.append(-np.sqrt(mean_squared_error(yi_va, pred)))
                            mean_sc = float(np.mean(scores))
                            if mean_sc > best_score:
                                best_score = mean_sc
                                best_params = params

                    best_params_log[f"{task}|{feat_set}|{model_name}|{test_study}"] = best_params
                    model = make_model(task, model_name, best_params, seed=seed)
                    model.fit(X_tr, y_tr)
                    y_pred = model.predict(X_te)

                    if task == "classification":
                        y_proba = model.predict_proba(X_te)
                        if y_proba.shape[1] < 3:
                            full_p = np.zeros((len(X_te), 3))
                            for c_idx, c_val in enumerate(model.classes_):
                                full_p[:, int(c_val)] = y_proba[:, c_idx]
                            y_proba = full_p
                        per_study_rows.append({
                            "task": task,
                            "feature_set": "Baseline" if model_name == "Dummy" else feat_set,
                            "model": model_name,
                            "held_out_study": test_study,
                            "n_test": len(y_te),
                            "balanced_accuracy": float(balanced_accuracy_score(y_te, y_pred)),
                            "macro_f1": float(f1_score(y_te, y_pred, average="macro", zero_division=0)),
                            "roc_auc_ovr": safe_roc_auc(y_te, y_proba),
                            "r2": np.nan,
                            "rmse": np.nan,
                            "mae": np.nan,
                        })
                    else:
                        per_study_rows.append({
                            "task": task,
                            "feature_set": "Baseline" if model_name == "Dummy" else feat_set,
                            "model": model_name,
                            "held_out_study": test_study,
                            "n_test": len(y_te),
                            "balanced_accuracy": np.nan,
                            "macro_f1": np.nan,
                            "roc_auc_ovr": np.nan,
                            "r2": float(r2_score(y_te, y_pred)),
                            "rmse": float(np.sqrt(mean_squared_error(y_te, y_pred))),
                            "mae": float(mean_absolute_error(y_te, y_pred)),
                        })
                LOGGER.info("Completed %s | Set %s | %s", task, feat_set, model_name)

    per_study_df = pd.DataFrame(per_study_rows)
    metric_cols = ["balanced_accuracy", "macro_f1", "roc_auc_ovr", "r2", "rmse", "mae"]
    summary_rows = []
    for (task, fset, mname), grp in per_study_df.groupby(["task", "feature_set", "model"], sort=False):
        row = {"task": task, "feature_set": fset, "model": mname, "n_folds": len(grp)}
        for mc in metric_cols:
            vals = grp[mc].dropna()
            if len(vals) > 0:
                row[f"{mc}_mean"] = round(float(vals.mean()), 4)
                row[f"{mc}_std"] = round(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0, 4)
            else:
                row[f"{mc}_mean"] = np.nan
                row[f"{mc}_std"] = np.nan
        summary_rows.append(row)
    return pd.DataFrame(summary_rows), per_study_df, best_params_log


def compute_pooled_regression_metrics(
    genus: pd.DataFrame,
    meta: pd.DataFrame,
    cfg: dict[str, Any],
    best_params: dict[str, Any],
) -> pd.DataFrame:
    """Compute R2, RMSE, and MAE on pooled held-out LOSO predictions across all samples."""
    seed = int(cfg["seed"])
    env_cols = ["latitude", "longitude", "is_rhizosphere"]
    logo = LeaveOneGroupOut()
    groups = meta["study_id"].to_numpy()
    y_cont = meta["pH"].to_numpy(dtype=float)

    n_total = len(meta)
    small_n = n_total < int(cfg["features"]["small_n_threshold"])
    max_genera = int(cfg["features"]["small_n_max_genera"]) if small_n else None
    reg_models = ["Dummy", "Ridge", "RandomForest"] + ([] if small_n else ["XGBoost"])

    fold_cache: dict[tuple[str, str], tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]] = {}
    for feat_set in ["A", "B", "C"]:
        for tr_idx, te_idx in logo.split(genus, y_cont, groups=groups):
            st = str(meta.iloc[te_idx]["study_id"].iloc[0])
            prep = MicrobiomeEnvPreprocessor(
                feature_set=feat_set,
                min_prevalence_frac=float(cfg["features"]["min_prevalence_frac"]),
                min_prevalence_studies=int(cfg["features"]["min_prevalence_studies"]),
                pseudocount=float(cfg["features"]["clr_pseudocount"]),
                max_genera=max_genera,
                env_cols=env_cols,
            )
            prep.fit(genus.iloc[tr_idx], meta.iloc[tr_idx])
            fold_cache[(feat_set, st)] = (
                prep.transform(genus.iloc[tr_idx], meta.iloc[tr_idx]),
                prep.transform(genus.iloc[te_idx], meta.iloc[te_idx]),
                y_cont[tr_idx],
                y_cont[te_idx],
            )

    rows = []
    studies = sorted(meta["study_id"].unique())
    for feat_set in ["A", "B", "C"]:
        for model_name in reg_models:
            if model_name == "Dummy" and feat_set != "A":
                continue
            y_true_all, y_pred_all = [], []
            for st in studies:
                X_tr, X_te, y_tr, y_te = fold_cache[(feat_set, st)]
                params = best_params.get(f"regression|{feat_set}|{model_name}|{st}", {})
                mdl = make_model("regression", model_name, params, seed=seed)
                mdl.fit(X_tr, y_tr)
                y_true_all.append(y_te)
                y_pred_all.append(mdl.predict(X_te))
            yt = np.concatenate(y_true_all)
            yp = np.concatenate(y_pred_all)
            rows.append({
                "feature_set": "Baseline" if model_name == "Dummy" else feat_set,
                "model": model_name,
                "n_samples": len(yt),
                "pooled_r2": round(float(r2_score(yt, yp)), 4),
                "pooled_rmse": round(float(np.sqrt(mean_squared_error(yt, yp))), 4),
                "pooled_mae": round(float(mean_absolute_error(yt, yp)), 4),
            })
    return pd.DataFrame(rows)


def run_permutation_test(
    genus: pd.DataFrame,
    meta: pd.DataFrame,
    cfg: dict[str, Any],
    best_task: str,
    best_fset: str,
    best_model_name: str,
    observed_score: float,
    n_perm: int = 200,
) -> pd.DataFrame:
    """Shuffle labels within training studies only (>= 200 times) and re-run LOSO."""
    rng = np.random.default_rng(int(cfg["seed"]))
    logo = LeaveOneGroupOut()
    groups = meta["study_id"].to_numpy()
    y_cont = meta["pH"].to_numpy(dtype=float)
    env_cols = ["latitude", "longitude", "is_rhizosphere"]

    fold_cache = []
    for tr_idx, te_idx in logo.split(genus, y_cont, groups=groups):
        prep = MicrobiomeEnvPreprocessor(
            feature_set=best_fset,
            min_prevalence_frac=float(cfg["features"]["min_prevalence_frac"]),
            min_prevalence_studies=int(cfg["features"]["min_prevalence_studies"]),
            pseudocount=float(cfg["features"]["clr_pseudocount"]),
            env_cols=env_cols,
        )
        prep.fit(genus.iloc[tr_idx], meta.iloc[tr_idx])
        fold_cache.append((
            tr_idx,
            te_idx,
            prep.transform(genus.iloc[tr_idx], meta.iloc[tr_idx]),
            prep.transform(genus.iloc[te_idx], meta.iloc[te_idx]),
            meta.iloc[tr_idx]["study_id"].to_numpy(),
        ))

    default_params = get_grid(best_task, best_model_name)[0]
    perm_scores = []
    for _ in range(n_perm):
        fold_vals = []
        for tr_idx, te_idx, X_tr, X_te, tr_studies in fold_cache:
            y_tr_shuf = y_cont[tr_idx].copy()
            for st in np.unique(tr_studies):
                mask_pos = np.flatnonzero(tr_studies == st)
                y_tr_shuf[mask_pos] = rng.permutation(y_tr_shuf[mask_pos])
            y_te = y_cont[te_idx]
            if best_task == "classification":
                y_tr_use, y_te_use = compute_tertile_labels(y_tr_shuf, y_te)
            else:
                y_tr_use, y_te_use = y_tr_shuf, y_te
            mdl = make_model(best_task, best_model_name, default_params, seed=42)
            mdl.fit(X_tr, y_tr_use)
            pred = mdl.predict(X_te)
            if best_task == "classification":
                fold_vals.append(balanced_accuracy_score(y_te_use, pred))
            else:
                fold_vals.append(r2_score(y_te_use, pred))
        perm_scores.append(float(np.mean(fold_vals)))

    perm_arr = np.array(perm_scores)
    p_val = float((np.sum(perm_arr >= observed_score) + 1) / (n_perm + 1))
    return pd.DataFrame({
        "permutation": list(range(n_perm)),
        "perm_score": perm_scores,
        "observed_score": observed_score,
        "p_value": p_val,
        "metric": "balanced_accuracy" if best_task == "classification" else "r2",
        "model": f"{best_fset}_{best_model_name}",
    })


def run_learning_curve(
    genus: pd.DataFrame,
    meta: pd.DataFrame,
    cfg: dict[str, Any],
    best_fset: str,
    best_model_name: str,
) -> pd.DataFrame:
    """Evaluate classification balanced accuracy as number of training studies k=1..4 increases."""
    rng = np.random.default_rng(int(cfg["seed"]))
    studies = sorted(meta["study_id"].unique())
    study_arr = meta["study_id"].to_numpy()
    env_cols = ["latitude", "longitude", "is_rhizosphere"]
    rows = []

    for test_st in studies:
        train_pool = [s for s in studies if s != test_st]
        te_pos = np.flatnonzero(study_arr == test_st)
        g_te, m_te = genus.iloc[te_pos], meta.iloc[te_pos]
        y_te_raw = m_te["pH"].to_numpy(dtype=float)

        for k in range(1, len(train_pool) + 1):
            combos = list(itertools.combinations(train_pool, k))
            if len(combos) > 4:
                idx = rng.choice(len(combos), size=4, replace=False)
                combos = [combos[i] for i in idx]
            for comb in combos:
                tr_pos = np.flatnonzero(np.isin(study_arr, comb))
                g_tr, m_tr = genus.iloc[tr_pos], meta.iloc[tr_pos]
                y_tr_raw = m_tr["pH"].to_numpy(dtype=float)
                prep = MicrobiomeEnvPreprocessor(
                    feature_set=best_fset,
                    min_prevalence_frac=float(cfg["features"]["min_prevalence_frac"]),
                    min_prevalence_studies=min(int(cfg["features"]["min_prevalence_studies"]), k),
                    pseudocount=float(cfg["features"]["clr_pseudocount"]),
                    env_cols=env_cols,
                )
                prep.fit(g_tr, m_tr)
                X_tr = prep.transform(g_tr, m_tr)
                X_te = prep.transform(g_te, m_te)

                y_tr_cls, y_te_cls = compute_tertile_labels(y_tr_raw, y_te_raw)
                clf = make_model("classification", best_model_name, get_grid("classification", best_model_name)[0], seed=42)
                clf.fit(X_tr, y_tr_cls)
                bal_acc = float(balanced_accuracy_score(y_te_cls, clf.predict(X_te)))
                rows.append({"held_out_study": test_st, "n_train_studies": k, "balanced_accuracy": bal_acc})
    return pd.DataFrame(rows)


def main() -> None:
    cfg = load_config()
    genus, meta = load_aligned_data(cfg)

    tab_dir = PROJECT_ROOT / "results" / "tables"
    fig_dir = PROJECT_ROOT / "results" / "figures"
    tab_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    comp_path = tab_dir / "model_comparison.csv"
    per_study_path = tab_dir / "per_study_performance.csv"
    best_hp_path = tab_dir / "best_hyperparameters.json"
    perm_path = tab_dir / "permutation_test.csv"
    lc_path = tab_dir / "learning_curve.csv"
    pooled_path = tab_dir / "pooled_regression_metrics.csv"

    if comp_path.exists() and per_study_path.exists() and best_hp_path.exists():
        LOGGER.info("Nested LOSO outputs already exist; skipping rerun.")
        summary_df = pd.read_csv(comp_path)
        per_study_df = pd.read_csv(per_study_path)
        best_params = json.loads(best_hp_path.read_text(encoding="utf-8"))
    else:
        summary_df, per_study_df, best_params = run_nested_loso(genus, meta, cfg, center_clr_by_study=False)
        summary_df.to_csv(comp_path, index=False)
        per_study_df.to_csv(per_study_path, index=False)
        best_hp_path.write_text(json.dumps(best_params, indent=2), encoding="utf-8")
        LOGGER.info("Saved model_comparison.csv and per_study_performance.csv")

    if pooled_path.exists():
        LOGGER.info("pooled_regression_metrics.csv already exists; skipping.")
        pooled_df = pd.read_csv(pooled_path)
    else:
        pooled_df = compute_pooled_regression_metrics(genus, meta, cfg, best_params)
        pooled_df.to_csv(pooled_path, index=False)
        LOGGER.info("Saved pooled_regression_metrics.csv:\n%s", pooled_df.to_string(index=False))

    clf_micro = summary_df[(summary_df["task"] == "classification") & (summary_df["feature_set"].isin(["B", "C"]))]
    best_row = clf_micro.sort_values("balanced_accuracy_mean", ascending=False).iloc[0]
    best_fset = str(best_row["feature_set"])
    best_mdl = str(best_row["model"])
    obs_bal_acc = float(best_row["balanced_accuracy_mean"])

    dummy_bal = float(summary_df.loc[(summary_df["task"] == "classification") & (summary_df["model"] == "Dummy"), "balanced_accuracy_mean"].iloc[0])
    best_a_bal = float(summary_df.loc[(summary_df["task"] == "classification") & (summary_df["feature_set"] == "A"), "balanced_accuracy_mean"].max())

    reg_micro = summary_df[(summary_df["task"] == "regression") & (summary_df["feature_set"].isin(["B", "C"]))]
    best_reg = reg_micro.sort_values("rmse_mean", ascending=True).iloc[0]
    dummy_rmse = float(summary_df.loc[(summary_df["task"] == "regression") & (summary_df["model"] == "Dummy"), "rmse_mean"].iloc[0])
    best_a_rmse = float(summary_df.loc[(summary_df["task"] == "regression") & (summary_df["feature_set"] == "A"), "rmse_mean"].min())
    best_pooled = pooled_df[pooled_df["feature_set"].isin(["B", "C"])].sort_values("pooled_r2", ascending=False).iloc[0]
    dummy_pooled_r2 = float(pooled_df.loc[pooled_df["model"] == "Dummy", "pooled_r2"].iloc[0])
    best_a_pooled_r2 = float(pooled_df.loc[pooled_df["feature_set"] == "A", "pooled_r2"].max())

    if perm_path.exists():
        LOGGER.info("permutation_test.csv already exists; skipping.")
        perm_df = pd.read_csv(perm_path)
    else:
        perm_df = run_permutation_test(
            genus, meta, cfg, "classification", best_fset, best_mdl, obs_bal_acc,
            n_perm=int(cfg["cv"]["n_permutations"]),
        )
        perm_df.to_csv(perm_path, index=False)
        LOGGER.info("Saved permutation_test.csv")
    p_val = float(perm_df["p_value"].iloc[0])

    if lc_path.exists():
        LOGGER.info("learning_curve.csv already exists; skipping.")
        lc_df = pd.read_csv(lc_path)
    else:
        lc_df = run_learning_curve(genus, meta, cfg, best_fset, best_mdl)
        lc_df.to_csv(lc_path, index=False)
        LOGGER.info("Saved learning_curve.csv (%d rows)", len(lc_df))

    verdict = (
        f"VERDICT (Primary target: Soil pH, 5-study LOSO CV, n={len(meta)}):\n"
        f"- Best classification model with microbiome: Feature Set {best_fset} + {best_mdl} "
        f"(Balanced Accuracy = {obs_bal_acc:.3f} +/- {best_row['balanced_accuracy_std']:.3f}, Macro-F1 = {best_row['macro_f1_mean']:.3f}).\n"
        f"- Baselines: Dummy = {dummy_bal:.3f}; Best Feature Set A (Env/Location only) = {best_a_bal:.3f}.\n"
        f"- Microbiome vs Baselines (Classification): {obs_bal_acc - best_a_bal:+.3f} vs Set A; {obs_bal_acc - dummy_bal:+.3f} vs Dummy.\n"
        f"- Permutation test (200 within-study shuffles): p = {p_val:.4f} "
        f"({'statistically distinguishable from chance at alpha=0.05' if p_val < 0.05 else 'NOT statistically distinguishable from chance at alpha=0.05'}).\n"
        f"- Regression (per-study mean): Best microbiome model = Set {best_reg['feature_set']} + {best_reg['model']} "
        f"(RMSE = {best_reg['rmse_mean']:.3f}, per-study R2 = {best_reg['r2_mean']:.3f}) vs Set A best RMSE = {best_a_rmse:.3f} and Dummy RMSE = {dummy_rmse:.3f}.\n"
        f"- Regression (pooled held-out predictions): Best microbiome pooled R2 = {best_pooled['pooled_r2']:.3f} (Set {best_pooled['feature_set']} + {best_pooled['model']}) "
        f"vs Set A best pooled R2 = {best_a_pooled_r2:.3f} and Dummy pooled R2 = {dummy_pooled_r2:.3f}.\n"
    )
    (tab_dir / "verdict.txt").write_text(verdict, encoding="utf-8")
    print(verdict)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    clf_plot = summary_df[summary_df["task"] == "classification"].copy()
    clf_plot["label"] = clf_plot["feature_set"] + " | " + clf_plot["model"]
    sns.barplot(data=clf_plot, x="balanced_accuracy_mean", y="label", ax=axes[0], color="steelblue")
    axes[0].axvline(dummy_bal, color="red", linestyle="--", label=f"Dummy ({dummy_bal:.2f})")
    axes[0].set_title("Classification: LOSO Balanced Accuracy")
    axes[0].set_xlabel("Mean Balanced Accuracy")
    axes[0].set_ylabel("")
    axes[0].legend()

    reg_plot = summary_df[summary_df["task"] == "regression"].copy()
    reg_plot["label"] = reg_plot["feature_set"] + " | " + reg_plot["model"]
    sns.barplot(data=reg_plot, x="rmse_mean", y="label", ax=axes[1], color="darkorange")
    axes[1].axvline(dummy_rmse, color="red", linestyle="--", label=f"Dummy ({dummy_rmse:.2f})")
    axes[1].set_title("Regression: LOSO RMSE (Lower is Better)")
    axes[1].set_xlabel("Mean RMSE (pH units)")
    axes[1].set_ylabel("")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "performance_comparison.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.hist(perm_df["perm_score"], bins=20, color="lightgray", edgecolor="black", label="Null (200 within-study shuffles)")
    ax.axvline(obs_bal_acc, color="crimson", linewidth=2.0, label=f"Observed = {obs_bal_acc:.3f} (p={p_val:.4f})")
    ax.set_xlabel("LOSO Balanced Accuracy")
    ax.set_ylabel("Count")
    ax.set_title(f"Label-Permutation Test: Set {best_fset} + {best_mdl}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "performance_permutation_test.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    sns.lineplot(data=lc_df, x="n_train_studies", y="balanced_accuracy", estimator="mean", errorbar="sd", marker="o", ax=ax)
    ax.axhline(dummy_bal, color="red", linestyle="--", label=f"Dummy ({dummy_bal:.2f})")
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlabel("Number of Training Studies")
    ax.set_ylabel("Held-Out Balanced Accuracy")
    ax.set_title(f"Learning Curve: Set {best_fset} + {best_mdl}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "performance_learning_curve.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
