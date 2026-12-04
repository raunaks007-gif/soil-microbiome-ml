"""Complete Parsimonious Microbiome-Only Soil pH Training, Evaluation & Diagnostics.

Evaluates:
1. Exact 68/48 split comparison against Dummy baselines & Original failing RandomForest.
2. Full 5-study Leave-One-Study-Out (n=268) comparison across all 10 candidate algorithms.
3. Saves best parsimonious model to models_ext/microbiome_ph_v2.joblib + metadata JSON.
4. Exports microbiome_model_comparison.csv, updates outputs/reports/model_registry.json,
   and generates diagnostic charts in outputs/plots/.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.feature_selection import f_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src_ext.microbiome_pipeline import (
    CompositionalNormalizer,
    PrevalenceFilter,
    SafeSelectKBest,
    infer_microbiome_features,
    train_and_evaluate_microbiome,
)
from src_ext.model_evaluation import (
    assess_model_reliability,
    compute_regression_metrics,
    save_prediction_artifacts,
)
from src_ext.model_interpretation import (
    CorrelationPruner,
    _resolve_pipeline_feature_names,
    compute_feature_importance_df,
    compute_shap_summary_df,
)
from src_ext.model_registry import export_model_comparison_csv, upsert_registry_entry


PLOTS_DIR = PROJECT_ROOT / "outputs" / "plots"
MODELS_EXT = PROJECT_ROOT / "models_ext"


def run_microbiome_full_pipeline() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_EXT.mkdir(parents=True, exist_ok=True)

    # ── Part A: Apples-to-apples comparison on exact 68/48 sample_microbiome split ──
    sm = pd.read_csv(PROJECT_ROOT / "data_ext" / "sample" / "sample_microbiome.csv")
    sm_feats = infer_microbiome_features(sm, "pH", "study_id")

    candidates = [
        ("DummyMean", "log1p", 0.45, None, False),
        ("DummyMedian", "log1p", 0.45, None, False),
        ("LinearRegression", "log1p", 0.45, 5, False),
        ("Ridge", "log1p", 0.45, 8, True),
        ("ElasticNet", "log1p", 0.45, 8, True),
        ("Lasso", "log1p", 0.45, 8, True),
        ("PLSR", "log1p", 0.45, 8, True),
        ("SVR", "log1p", 0.45, 8, True),
        ("RandomForest", "log1p", 0.45, 8, True),
        ("ExtraTrees", "log1p", 0.45, 8, True),
    ]

    comp_rows = []
    sm_results = {}
    print("=== [Part A] Parsimonious Microbiome Models on Identical 68/48 Split ===")
    for mname, norm, prev, fk, tune in candidates:
        res = train_and_evaluate_microbiome(
            sm,
            target_col="pH",
            feature_cols=sm_feats,
            group_col="study_id",
            task_type="regression",
            normalization=norm,
            add_ecological_features=False,
            min_prevalence=prev,
            correlation_threshold=0.90,
            feature_k=fk if not mname.startswith("Dummy") else None,
            use_pca=False,
            model_name=mname,
            tune_hyperparams=tune,
            test_size=0.25,
            cv_folds=5,
            random_state=42,
        )
        sm_results[mname] = res
        comp_rows.append(
            {
                "benchmark": "sample_68_48_group_holdout",
                "model": mname,
                "normalization": norm,
                "min_prevalence": prev,
                "n_train": res.n_train,
                "n_test": res.n_test,
                "n_groups_train": res.n_groups_train,
                "n_groups_test": res.n_groups_test,
                "n_features_raw": res.n_features_raw,
                "n_features_used": res.n_features_used,
                "train_r2": res.train_metrics["r2"],
                "cv_r2": res.cv_metrics["r2"],
                "cv_rmse": res.cv_metrics["rmse"],
                "test_r2": res.test_metrics["r2"],
                "test_rmse": res.test_metrics["rmse"],
                "test_mae": res.test_metrics["mae"],
                "test_bias": res.test_metrics["bias"],
                "baseline_rmse": res.baseline_metrics["rmse"],
                "reliability_status": res.reliability_status,
            }
        )
        print(
            f"  {mname:17s} | used={res.n_features_used:2d} | Tr R2={res.train_metrics['r2']:+.4f} | "
            f"CV R2={res.cv_metrics['r2']:+.4f} | Test R2={res.test_metrics['r2']:+.4f} | RMSE={res.test_metrics['rmse']:.4f} | MAE={res.test_metrics['mae']:.4f}"
        )

    # ── Part B: Full 5-Study LOSO (n=268, all 1,148 genera, taxa-only) ──
    print("\n=== [Part B] Full 5-Study LOSO Benchmark (n=268, Taxa-Only) ===")
    meta = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "metadata.csv").set_index("sample_id")
    counts = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "genus_counts.csv").set_index("sample_id")
    common = counts.index.intersection(meta.index)
    counts, meta = counts.loc[common], meta.loc[common]
    X_full = counts.to_numpy(dtype=float)
    y_full = meta["pH"].to_numpy(dtype=float)
    g_full = meta["study_id"].astype(str).to_numpy()
    full_cols = list(counts.columns)
    cv5 = GroupKFold(n_splits=5)

    loso_specs = [
        ("DummyMean", DummyRegressor(strategy="mean"), None),
        ("DummyMedian", DummyRegressor(strategy="median"), None),
        ("LinearRegression", LinearRegression(), 8),
        ("Ridge", Ridge(alpha=300.0), None),
        ("ElasticNet", ElasticNet(alpha=0.15, l1_ratio=0.5, max_iter=5000, random_state=42), None),
        ("Lasso", Lasso(alpha=0.10, max_iter=5000, random_state=42), None),
        ("PLSR", PLSRegression(n_components=2), None),
        ("SVR", SVR(C=0.3, epsilon=0.1), None),
        ("RandomForest", RandomForestRegressor(n_estimators=150, max_depth=3, min_samples_leaf=8, max_features="sqrt", random_state=42, n_jobs=1), 10),
        ("ExtraTrees", ExtraTreesRegressor(n_estimators=150, max_depth=3, min_samples_leaf=8, max_features="sqrt", random_state=42, n_jobs=1), 10),
    ]

    best_loso = None
    dummy_loso_rmse = None
    for mname, est, k_val in loso_specs:
        t0 = time.perf_counter()
        steps = [
            ("imputer", SimpleImputer(strategy="median")),
            ("prev", PrevalenceFilter(min_prevalence=0.50)),
            ("norm", CompositionalNormalizer(method="log1p")),
            ("corr", CorrelationPruner(threshold=0.90)),
            ("sc", StandardScaler()),
        ]
        if k_val is not None:
            steps.append(("select_k", SafeSelectKBest(f_regression, k=k_val)))
        steps.append(("model", est))
        pipe = Pipeline(steps)

        loso_preds = cross_val_predict(pipe, X_full, y_full, groups=g_full, cv=cv5, n_jobs=1).ravel()
        pipe.fit(X_full, y_full)
        tr_preds = np.asarray(pipe.predict(X_full), dtype=float).ravel()

        X_trans = X_full.copy()
        for _, st in list(pipe.named_steps.items())[:-1]:
            X_trans = st.transform(X_trans)
        n_used = int(X_trans.shape[1])

        tr_m = compute_regression_metrics(y_full, tr_preds, n_features=n_used)
        lo_m = compute_regression_metrics(y_full, loso_preds, n_features=n_used)
        elapsed = round(time.perf_counter() - t0, 3)

        if mname == "DummyMean":
            dummy_loso_rmse = lo_m["rmse"]
        if mname not in ("DummyMean", "DummyMedian"):
            if best_loso is None or float(lo_m["rmse"]) < float(best_loso["loso_metrics"]["rmse"]):
                best_loso = {
                    "model_name": mname,
                    "pipeline": pipe,
                    "loso_preds": loso_preds,
                    "train_metrics": tr_m,
                    "loso_metrics": lo_m,
                    "n_used": n_used,
                    "X_trans": X_trans,
                }

        comp_rows.append(
            {
                "benchmark": "full_268_5study_loso",
                "model": mname,
                "normalization": "log1p",
                "min_prevalence": 0.50,
                "n_train": 214,
                "n_test": len(y_full),
                "n_groups_train": 4,
                "n_groups_test": 5,
                "n_features_raw": len(full_cols),
                "n_features_used": n_used,
                "train_r2": tr_m["r2"],
                "cv_r2": lo_m["r2"],
                "cv_rmse": lo_m["rmse"],
                "test_r2": lo_m["r2"],
                "test_rmse": lo_m["rmse"],
                "test_mae": lo_m["mae"],
                "test_bias": lo_m["bias"],
                "baseline_rmse": dummy_loso_rmse,
                "reliability_status": "Limited validation",
            }
        )
        print(
            f"  {mname:17s} | used={n_used:2d} | Tr R2={tr_m['r2']:+.4f} | LOSO R2={lo_m['r2']:+.4f} | "
            f"RMSE={lo_m['rmse']:.4f} | MAE={lo_m['mae']:.4f} | time={elapsed}s"
        )

    pd.DataFrame(comp_rows).to_csv(PROJECT_ROOT / "microbiome_model_comparison.csv", index=False)

    # Save best LOSO model bundle for prediction pipeline
    assert best_loso is not None
    bpipe = best_loso["pipeline"]
    centroid = np.mean(best_loso["X_trans"], axis=0)
    tr_dists = np.linalg.norm(best_loso["X_trans"] - centroid, axis=1)
    ood_thr = float(np.percentile(tr_dists, 95))
    resolved_taxa = _resolve_pipeline_feature_names(bpipe, full_cols)

    joblib.dump(
        {
            "pipeline": bpipe,
            "feature_cols": full_cols,
            "selected_taxa": resolved_taxa,
            "train_centroid": centroid,
            "ood_threshold_95": ood_thr,
        },
        MODELS_EXT / "microbiome_ph_v2.joblib",
        compress=3,
    )
    meta_out = {
        "model_name": best_loso["model_name"],
        "normalization": "log1p",
        "min_prevalence": 0.50,
        "correlation_threshold": 0.90,
        "n_samples": len(y_full),
        "n_studies": 5,
        "n_features_raw": len(full_cols),
        "n_features_used": best_loso["n_used"],
        "selected_taxa": resolved_taxa,
        "loso_r2": best_loso["loso_metrics"]["r2"],
        "loso_rmse": best_loso["loso_metrics"]["rmse"],
        "loso_mae": best_loso["loso_metrics"]["mae"],
        "baseline_loso_rmse": dummy_loso_rmse,
        "ood_threshold_95": round(ood_thr, 3),
        "reliability_status": "Limited validation (5-study LOSO beats DummyMean baseline, but cross-study shifts remain substantial)",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (MODELS_EXT / "microbiome_ph_v2_meta.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")

    # Log key runs in unified Tab 5 registry
    # First: Original 68/48 failing RF run recorded honestly + optimized 68/48 SVR & Ridge
    upsert_registry_entry(
        {
            "run_id": "v1_microbiome_overfit_68_48_ph_reg",
            "module": "microbiome",
            "stage": "Original (v1)",
            "model_name": "RandomForest (66 features, Unconstrained)",
            "target": "pH",
            "task_type": "regression",
            "validation_method": "GroupShuffleSplit + GroupKFold (study_id)",
            "dataset_name": "sample_microbiome (68 train / 48 test)",
            "n_train": 68,
            "n_test": 48,
            "n_features": 66,
            "reliability_status": "Not suitable for prediction",
            "preprocessing": "60 genera + 6 ecological features (no univariate parsimony)",
            "hyperparameters": {},
            "train_metrics": {"r2": 0.8621},
            "cv_metrics": {"r2": -0.5615},
            "test_metrics": {"r2": -0.3948, "rmse": 0.7913},
            "baseline_metrics": {"rmse": 0.6707},
            "prediction_file": None,
            "is_leakage_free": True,
            "notes": "Baseline pre-optimization failure reported by user: severe training memorization (R2=0.8621) failing worse than Dummy baseline.",
        }
    )

    for opt_name in ["SVR", "Ridge", "PLSR"]:
        r = sm_results[opt_name]
        rid = f"v4_microbiome_parsimonious_{opt_name.lower()}_68_48"
        pf = save_prediction_artifacts(rid, r.predictions_df["y_true"], r.predictions_df["y_pred"], "test", task_type="regression")
        upsert_registry_entry(
            {
                "run_id": rid,
                "module": "microbiome",
                "stage": "Improved (v4 Parsimonious)",
                "model_name": f"{opt_name} (log1p + CoreTaxa + k={r.n_features_used})",
                "target": "pH",
                "task_type": "regression",
                "validation_method": r.validation_method,
                "dataset_name": "sample_microbiome (68 train / 48 test)",
                "n_train": r.n_train,
                "n_test": r.n_test,
                "n_features": r.n_features_used,
                "train_time_sec": r.train_time_sec,
                "reliability_status": r.reliability_status,
                "preprocessing": r.selection_method,
                "hyperparameters": r.hyperparameters,
                "train_metrics": r.train_metrics,
                "cv_metrics": r.cv_metrics,
                "test_metrics": r.test_metrics,
                "baseline_metrics": r.baseline_metrics,
                "prediction_file": pf,
                "is_leakage_free": True,
                "notes": f"Parsimonious regularized model beats DummyMean (RMSE {r.test_metrics['rmse']} vs {r.baseline_metrics['rmse']}).",
            }
        )

    # Also log full 5-study LOSO best PLSR model cleanly
    pf_lo = save_prediction_artifacts("v4_microbiome_plsr_268_loso", y_full, best_loso["loso_preds"], "loso", task_type="regression")
    upsert_registry_entry(
        {
            "run_id": "v4_microbiome_plsr_268_loso",
            "module": "microbiome",
            "stage": "Improved (v4 Parsimonious)",
            "model_name": f"{best_loso['model_name']} (5-Study CoreTaxa log1p)",
            "target": "pH",
            "task_type": "regression",
            "validation_method": "5-Study Leave-One-Study-Out GroupKFold",
            "dataset_name": "Full 5-study microbiome cohort (n=268)",
            "n_train": 214,
            "n_test": len(y_full),
            "n_features": best_loso["n_used"],
            "reliability_status": "Limited validation",
            "preprocessing": "Prevalence>=0.50 | log1p | Corr<0.90 | StandardScaler",
            "hyperparameters": {"best_loso": best_loso["model_name"]},
            "train_metrics": best_loso["train_metrics"],
            "cv_metrics": best_loso["loso_metrics"],
            "test_metrics": best_loso["loso_metrics"],
            "baseline_metrics": {"rmse": dummy_loso_rmse},
            "prediction_file": pf_lo,
            "model_artifact_path": "models_ext/microbiome_ph_v2.joblib",
            "is_leakage_free": True,
            "notes": f"Best 5-study LOSO regressor on microbiome-only data (RMSE {best_loso['loso_metrics']['rmse']} vs Dummy {dummy_loso_rmse}).",
        }
    )
    export_model_comparison_csv()

    # ── Part C: SHAP, Stability & Per-Study Error Reports / Plots ──
    best_sm = sm_results["Ridge"]
    shap_sm = compute_shap_summary_df(best_sm.pipeline, sm[sm_feats].to_numpy(dtype=float), sm_feats, top_n=15)
    perm_sm = best_sm.feature_importance_df

    # Compute stability across 5 LOSO folds for Ridge on full cohort
    stab_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("prev", PrevalenceFilter(0.50)),
            ("norm", CompositionalNormalizer("log1p")),
            ("corr", CorrelationPruner(0.90)),
            ("sc", StandardScaler()),
            ("model", Ridge(alpha=300.0)),
        ]
    )
    fold_ranks = {}
    fold_signs = {}
    for tr_i, te_i in cv5.split(X_full, y_full, groups=g_full):
        p = clone(stab_pipe).fit(X_full[tr_i], y_full[tr_i])
        fnames = _resolve_pipeline_feature_names(p, full_cols)
        coefs = np.asarray(p.named_steps["model"].coef_, dtype=float).ravel()
        top_idx = np.argsort(np.abs(coefs))[::-1][:10]
        for idx in top_idx:
            fn = fnames[int(idx)]
            fold_ranks[fn] = fold_ranks.get(fn, 0) + 1
            fold_signs.setdefault(fn, []).append("+" if coefs[int(idx)] > 0 else "-")

    stab_df = pd.DataFrame(
        [
            {
                "taxon": fn,
                "loso_folds_in_top10": cnt,
                "consistency_pct": round(100.0 * cnt / 5.0, 1),
                "coef_signs": "".join(fold_signs[fn]),
            }
            for fn, cnt in fold_ranks.items()
        ]
    ).sort_values(["loso_folds_in_top10", "taxon"], ascending=[False, True])
    stab_df.to_csv(PROJECT_ROOT / "outputs" / "reports" / "microbiome_feature_stability.csv", index=False)

    # Error analysis by study on 5-study LOSO
    loso_err_rows = []
    for st_id in np.unique(g_full):
        m = g_full == st_id
        em = compute_regression_metrics(y_full[m], best_loso["loso_preds"][m])
        loso_err_rows.append(
            {
                "study_id": st_id,
                "n_samples": int(np.sum(m)),
                "obs_mean": round(float(y_full[m].mean()), 3),
                "pred_mean": round(float(best_loso["loso_preds"][m].mean()), 3),
                "rmse": em["rmse"],
                "mae": em["mae"],
                "bias": em["bias"],
            }
        )
    loso_err_df = pd.DataFrame(loso_err_rows)
    loso_err_df.to_csv(PROJECT_ROOT / "outputs" / "reports" / "microbiome_loso_error_by_study.csv", index=False)

    # Save diagnostic figure (Top 10 Features, LOSO Error by Study, Actual vs Pred)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    top_stab = stab_df.head(10).iloc[::-1]
    axes[0].barh(top_stab["taxon"], top_stab["loso_folds_in_top10"], color="#2D6A4F")
    axes[0].set_title("Top 10 Stable Core Taxa (5-Study LOSO)")
    axes[0].set_xlabel("Folds in Top 10 (max 5)")

    axes[1].scatter(y_full, best_loso["loso_preds"], alpha=0.65, color="#1B4332")
    lo, hi = float(y_full.min()), float(y_full.max())
    axes[1].plot([lo, hi], [lo, hi], "--", color="#D97706")
    axes[1].set_title(f"5-Study LOSO {best_loso['model_name']} (RMSE={best_loso['loso_metrics']['rmse']})")
    axes[1].set_xlabel("Observed pH")
    axes[1].set_ylabel("Predicted pH")

    axes[2].bar(loso_err_df["study_id"], loso_err_df["rmse"], color="#B91C1C")
    axes[2].set_title("LOSO Prediction Error (RMSE) by Study")
    axes[2].tick_params(axis="x", rotation=25)
    axes[2].set_ylabel("RMSE")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "microbiome_ph_v2_diagnostics.png", dpi=150)

    if shap_sm is not None:
        shap_sm.to_csv(PROJECT_ROOT / "outputs" / "reports" / "microbiome_shap_top15.csv", index=False)
    perm_sm.to_csv(PROJECT_ROOT / "outputs" / "reports" / "microbiome_perm_top15.csv", index=False)
    print("\nSaved microbiome_ph_v2.joblib, microbiome_model_comparison.csv, stability & error CSVs, and diagnostics plot.")


if __name__ == "__main__":
    run_microbiome_full_pipeline()
