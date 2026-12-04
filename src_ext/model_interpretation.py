"""Model interpretation helpers: SHAP, permutation importance, correlation pruning, OOD."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.inspection import partial_dependence, permutation_importance
from sklearn.model_selection import learning_curve


class CorrelationPruner(BaseEstimator, TransformerMixin):
    """Fit-on-train transformer removing redundant features with |r| > threshold."""

    def __init__(self, threshold: float = 0.95) -> None:
        self.threshold = float(threshold)
        self.keep_indices_: np.ndarray | None = None
        self.dropped_count_: int = 0

    def fit(self, X: Any, y: Any = None) -> "CorrelationPruner":
        arr = np.asarray(X, dtype=float)
        if arr.ndim != 2 or arr.shape[1] < 2:
            self.keep_indices_ = np.arange(arr.shape[1] if arr.ndim == 2 else 0)
            self.dropped_count_ = 0
            return self
        with np.errstate(divide="ignore", invalid="ignore"):
            corr = np.abs(np.corrcoef(arr, rowvar=False))
        corr = np.nan_to_num(corr, nan=0.0)
        n_feat = arr.shape[1]
        keep = []
        dropped = set()
        for i in range(n_feat):
            if i in dropped:
                continue
            keep.append(i)
            high = np.where(corr[i, i + 1 :] > self.threshold)[0]
            for h in high:
                dropped.add(i + 1 + int(h))
        self.keep_indices_ = np.asarray(keep, dtype=int)
        self.dropped_count_ = int(n_feat - len(keep))
        return self

    def transform(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        if self.keep_indices_ is None or len(self.keep_indices_) == 0:
            return arr
        return arr[:, self.keep_indices_]


def compute_feature_importance_df(
    estimator: Any,
    X_test: pd.DataFrame | np.ndarray,
    y_test: Any,
    feature_names: list[str],
    scoring: str | None = None,
    n_repeats: int = 5,
    random_state: int = 42,
    top_n: int = 20,
) -> pd.DataFrame:
    """Compute native/SHAP + permutation feature importance DataFrame."""
    n_cols = len(feature_names)
    if n_cols == 0 or len(y_test) < 4:
        return pd.DataFrame(columns=["feature", "importance", "std"])

    # Try permutation importance first (model-agnostic, measured on held-out split)
    try:
        eval_est = estimator
        eval_X = X_test
        eval_names = list(feature_names)
        if hasattr(estimator, "named_steps") and n_cols > 120:
            xt = np.asarray(X_test, dtype=float)
            steps = list(estimator.named_steps.values())
            for st in steps[:-1]:
                xt = st.transform(xt)
            res_n = _resolve_pipeline_feature_names(estimator, feature_names)
            if xt.shape[1] == len(res_n) and xt.shape[1] > 0:
                eval_est = steps[-1]
                eval_X = xt
                eval_names = res_n

        perm = permutation_importance(
            eval_est,
            eval_X,
            y_test,
            scoring=scoring,
            n_repeats=n_repeats,
            random_state=random_state,
            n_jobs=1,
        )
        df = pd.DataFrame(
            {
                "feature": eval_names,
                "importance": perm.importances_mean,
                "std": perm.importances_std,
            }
        )
        df = df.reindex(df["importance"].abs().sort_values(ascending=False).index)
        return df.head(top_n).reset_index(drop=True)
    except Exception:
        pass

    # Fallback to coef_ or feature_importances_
    model = estimator
    if hasattr(estimator, "named_steps"):
        model = list(estimator.named_steps.values())[-1]
    if hasattr(model, "feature_importances_"):
        vals = np.asarray(model.feature_importances_, dtype=float)
        if len(vals) == n_cols:
            df = pd.DataFrame({"feature": feature_names, "importance": vals, "std": 0.0})
            return df.sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)
    if hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=float)
        vals = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)
        if len(vals) == n_cols:
            df = pd.DataFrame({"feature": feature_names, "importance": vals, "std": 0.0})
            return df.sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)

    return pd.DataFrame(columns=["feature", "importance", "std"])


def _resolve_pipeline_feature_names(estimator: Any, input_names: list[str]) -> list[str]:
    """Trace exact transformed feature names through Pipeline/FeatureUnion/PCA cleanly."""
    if not hasattr(estimator, "named_steps"):
        return list(input_names)
    names = list(input_names)
    for step_name, st in list(estimator.named_steps.items())[:-1]:
        cls_n = type(st).__name__
        if cls_n == "PCA":
            n_out = int(st.n_components_)
            names = [f"PCA_Component_{i+1} (Linear Axis)" for i in range(n_out)]
        elif step_name == "features" and hasattr(st, "transformer_list"):
            out_names: list[str] = []
            for branch_name, branch in st.transformer_list:
                if branch_name == "taxa":
                    out_names.extend(_resolve_taxa_branch_names(branch, names))
                elif branch_name == "ecology":
                    from src_ext.microbiome_pipeline import ECOLOGICAL_FEATURE_NAMES
                    out_names.extend(ECOLOGICAL_FEATURE_NAMES)
            names = out_names
        elif step_name == "features" and hasattr(st, "named_steps"):
            names = _resolve_taxa_branch_names(st, names)
        elif hasattr(st, "output_feature_names_") and st.output_feature_names_ is not None:
            names = list(st.output_feature_names_)
        elif hasattr(st, "keep_indices_") and st.keep_indices_ is not None:
            names = [names[i] for i in st.keep_indices_ if i < len(names)]
        elif hasattr(st, "keep_mask_") and st.keep_mask_ is not None:
            names = [n for n, k in zip(names, st.keep_mask_) if k]
        elif hasattr(st, "get_support"):
            try:
                supp = st.get_support()
                names = [n for n, k in zip(names, supp) if k]
            except Exception:
                pass
    return names


def _resolve_taxa_branch_names(branch: Any, orig_names: list[str]) -> list[str]:
    cur = list(orig_names)
    steps = branch.named_steps.values() if hasattr(branch, "named_steps") else [branch]
    for st in steps:
        if hasattr(st, "output_feature_names_") and st.output_feature_names_ is not None:
            cur = list(st.output_feature_names_)
        elif hasattr(st, "keep_mask_") and st.keep_mask_ is not None and len(st.keep_mask_) == len(cur):
            cur = [n for n, k in zip(cur, st.keep_mask_) if k]
        elif hasattr(st, "keep_indices_") and st.keep_indices_ is not None:
            cur = [cur[i] for i in st.keep_indices_ if i < len(cur)]
        elif hasattr(st, "get_support"):
            try:
                supp = st.get_support()
                if len(supp) == len(cur):
                    cur = [n for n, k in zip(cur, supp) if k]
            except Exception:
                pass
    return cur


def compute_shap_summary_df(
    estimator: Any,
    X_sample: np.ndarray,
    feature_names: list[str],
    max_samples: int = 100,
    top_n: int = 20,
) -> pd.DataFrame | None:
    """Compute mean(|SHAP|) with exact transformed feature names, rank, and association direction."""
    try:
        import shap
    except ImportError:
        return None

    try:
        from src_ext.microbiome_harmonizer import infer_feature_taxonomic_rank

        arr = np.asarray(X_sample, dtype=float)
        if arr.shape[0] > max_samples:
            arr = arr[:max_samples]
        model = estimator
        X_trans = arr
        resolved_names = list(feature_names)
        if hasattr(estimator, "named_steps"):
            steps = list(estimator.named_steps.values())
            for st in steps[:-1]:
                X_trans = st.transform(X_trans)
            model = steps[-1]
            resolved_names = _resolve_pipeline_feature_names(estimator, feature_names)
            if X_trans.shape[1] != len(resolved_names):
                resolved_names = [f"Transformed_Feature_{i+1}" for i in range(X_trans.shape[1])]

        cls_name = type(model).__name__
        if cls_name in {
            "RandomForestRegressor",
            "RandomForestClassifier",
            "ExtraTreesRegressor",
            "ExtraTreesClassifier",
            "GradientBoostingRegressor",
            "GradientBoostingClassifier",
            "HistGradientBoostingRegressor",
            "HistGradientBoostingClassifier",
            "XGBRegressor",
            "XGBClassifier",
        }:
            explainer = shap.TreeExplainer(model)
            sv = explainer.shap_values(X_trans)
        elif hasattr(model, "coef_") and cls_name in {
            "Ridge",
            "Lasso",
            "ElasticNet",
            "LinearRegression",
            "LogisticRegression",
            "PLSRegression",
        }:
            if cls_name == "PLSRegression":
                coefs = np.asarray(model.coef_, dtype=float).ravel()
                centered = X_trans - np.mean(X_trans, axis=0, keepdims=True)
                sv = centered * coefs[None, :]
            else:
                explainer = shap.LinearExplainer(model, X_trans)
                sv = explainer.shap_values(X_trans)
        else:
            return None

        sv_arr = np.asarray(sv, dtype=float)
        is_2d_reg = False
        if sv_arr.ndim == 3:
            mean_abs = np.mean(np.abs(sv_arr), axis=(0, 2))
        elif isinstance(sv, list):
            mean_abs = np.mean([np.mean(np.abs(s), axis=0) for s in sv], axis=0)
        else:
            mean_abs = np.mean(np.abs(sv_arr), axis=0)
            is_2d_reg = (sv_arr.ndim == 2 and sv_arr.shape == X_trans.shape)

        if len(mean_abs) != len(resolved_names):
            return None

        directions = []
        for j in range(len(resolved_names)):
            if is_2d_reg and np.std(X_trans[:, j]) > 1e-12 and np.std(sv_arr[:, j]) > 1e-12:
                r_val = float(np.corrcoef(X_trans[:, j], sv_arr[:, j])[0, 1])
                if r_val > 0.05:
                    directions.append("Positive (+pH / Alkaline-associated)")
                elif r_val < -0.05:
                    directions.append("Negative (-pH / Acidic-associated)")
                else:
                    directions.append("Non-linear / Context-dependent")
            else:
                directions.append("Multi-class / Non-directional")

        df = pd.DataFrame(
            {
                "feature": resolved_names,
                "taxonomic_rank": [infer_feature_taxonomic_rank(n) for n in resolved_names],
                "mean_abs_shap": np.round(mean_abs, 5),
                "direction": directions,
            }
        )
        return df.sort_values("mean_abs_shap", ascending=False).head(top_n).reset_index(drop=True)
    except Exception:
        return None


def compute_partial_dependence_df(
    estimator: Any,
    X_sample: np.ndarray,
    feature_names: list[str],
    top_features: list[str] | None = None,
    max_features: int = 3,
    grid_resolution: int = 18,
) -> pd.DataFrame:
    """Compute 1D partial dependence curves on raw input features."""
    arr = np.asarray(X_sample, dtype=float)
    if arr.ndim != 2 or arr.shape[0] < 8 or len(feature_names) == 0:
        return pd.DataFrame(columns=["feature", "grid_value", "avg_prediction"])
    chosen = [f for f in (top_features or feature_names) if f in feature_names][:max_features]
    rows: list[dict[str, Any]] = []
    for fname in chosen:
        col_idx = feature_names.index(fname)
        try:
            pd_res = partial_dependence(
                estimator, arr, features=[col_idx], grid_resolution=grid_resolution, kind="average"
            )
            grid_vals = pd_res["grid_values"][0]
            avg_vals = np.asarray(pd_res["average"][0], dtype=float).ravel()
            for gv, av in zip(grid_vals, avg_vals):
                rows.append({"feature": fname, "grid_value": float(gv), "avg_prediction": float(av)})
        except Exception:
            continue
    return pd.DataFrame(rows)


def compute_learning_curve_df(
    estimator: Any,
    X: np.ndarray,
    y: np.ndarray,
    cv: Any,
    groups: np.ndarray | None = None,
    scoring: str = "r2",
) -> pd.DataFrame:
    """Compute leak-free training & cross-validation learning curves."""
    try:
        train_sizes, tr_scores, val_scores = learning_curve(
            estimator,
            X,
            y,
            groups=groups,
            cv=cv,
            scoring=scoring,
            train_sizes=np.linspace(0.35, 1.0, 5),
            n_jobs=1,
        )
        return pd.DataFrame(
            {
                "train_size": train_sizes,
                "train_score_mean": np.nanmean(tr_scores, axis=1),
                "train_score_std": np.nanstd(tr_scores, axis=1),
                "val_score_mean": np.nanmean(val_scores, axis=1),
                "val_score_std": np.nanstd(val_scores, axis=1),
            }
        )
    except Exception:
        return pd.DataFrame()
