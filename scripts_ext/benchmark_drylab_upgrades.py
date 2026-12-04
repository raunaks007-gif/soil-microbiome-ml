"""Honest dry-lab benchmark of MIR spectroscopy, Local MBL India transfer, and Microbiome guilds."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src_ext.microbiome_pipeline import (
    load_v1_cohort_dataframe,
    train_and_evaluate_microbiome,
)
from src_ext.model_evaluation import compute_regression_metrics, save_prediction_artifacts
from src_ext.model_registry import upsert_registry_entry
from src_ext.spectroscopy_pipeline import (
    SpectralPreprocessor,
    detect_spectral_columns,
    load_ossl_mir_dataset,
    load_ossl_visnir_dataset,
    train_and_evaluate_spectroscopy,
    LocalSpectralMBLRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import PLSRegression
from sklearn.svm import SVR


def eval_microbiome_guilds() -> None:
    print("=== [1/3] Microbiome + Dry-Lab Diversity & Functional Guilds ===")
    df_coh = load_v1_cohort_dataframe(max_genera=100)
    non_feat = {"sample_id", "study_id", "pH", "ph_class", "SOC", "N", "P", "K", "EC", "crop", "country"}
    feat_cols = [c for c in df_coh.columns if c not in non_feat]

    for m in ["LogisticRegression", "GradientBoosting"]:
        res = train_and_evaluate_microbiome(
            df_coh,
            target_col="ph_class",
            feature_cols=feat_cols,
            group_col="study_id",
            task_type="classification",
            normalization="clr",
            add_ecological_features=True,
            correlation_threshold=0.92,
            model_name=m,
            test_size=0.25,
            cv_folds=4,
            random_state=42,
        )
        run_id = f"v3_microbiome_eco_{m.lower()}_ph_class"
        pfile = save_prediction_artifacts(run_id, res.predictions_df["y_true"], res.predictions_df["y_pred"], "test", task_type="classification")
        upsert_registry_entry(
            {
                "run_id": run_id,
                "module": "microbiome",
                "stage": "Dry-Lab Upgrade (v3)",
                "model_name": f"{m} (+EcoGuilds)",
                "target": "ph_class",
                "task_type": "classification",
                "validation_method": res.validation_method,
                "dataset_name": "5-study soil microbiome + Shannon/Guilds",
                "n_train": res.n_train,
                "n_test": res.n_test,
                "n_features": res.n_features_used,
                "preprocessing": "CLR + AlphaDiversity + FunctionalGuilds + CorrPrune(0.92)",
                "hyperparameters": res.hyperparameters,
                "cv_metrics": res.cv_metrics,
                "test_metrics": res.test_metrics,
                "prediction_file": pfile,
                "is_leakage_free": True,
                "notes": "Tests whether adding dry-lab Shannon diversity & nutrient-cycling guild ratios helps cross-study pH classification.",
            }
        )
        print(f"  ph_class (+Eco) | {m:18s} | CV BalAcc={res.cv_metrics.get('balanced_accuracy')} | Test Acc={res.test_metrics.get('accuracy')}")

    for m in ["Ridge", "SVR"]:
        res = train_and_evaluate_microbiome(
            df_coh,
            target_col="pH",
            feature_cols=feat_cols,
            group_col="study_id",
            task_type="regression",
            normalization="clr",
            add_ecological_features=True,
            correlation_threshold=0.92,
            model_name=m,
            test_size=0.25,
            cv_folds=4,
            random_state=42,
        )
        run_id = f"v3_microbiome_eco_{m.lower()}_ph_reg"
        pfile = save_prediction_artifacts(run_id, res.predictions_df["y_true"], res.predictions_df["y_pred"], "test", task_type="regression")
        upsert_registry_entry(
            {
                "run_id": run_id,
                "module": "microbiome",
                "stage": "Dry-Lab Upgrade (v3)",
                "model_name": f"{m} (+EcoGuilds)",
                "target": "pH",
                "task_type": "regression",
                "validation_method": res.validation_method,
                "dataset_name": "5-study soil microbiome + Shannon/Guilds",
                "n_train": res.n_train,
                "n_test": res.n_test,
                "n_features": res.n_features_used,
                "preprocessing": "CLR + AlphaDiversity + FunctionalGuilds + CorrPrune(0.92)",
                "hyperparameters": res.hyperparameters,
                "cv_metrics": res.cv_metrics,
                "test_metrics": res.test_metrics,
                "prediction_file": pfile,
                "is_leakage_free": True,
                "notes": "Tests whether ecological guilds improve cross-study pH regression.",
            }
        )
        print(f"  pH reg (+Eco)   | {m:18s} | CV R2={res.cv_metrics.get('r2')} | Test R2={res.test_metrics.get('r2')} | RMSE={res.test_metrics.get('rmse')}")


def eval_ossl_mir_and_mbl() -> None:
    print("\n=== [2/3] OSSL Mid-Infrared (MIR) Country-Grouped Benchmark ===")
    df_mir = load_ossl_mir_dataset(stride=6, max_rows=None)
    mir_cols, mir_wls = detect_spectral_columns(df_mir)
    print(f"  Loaded MIR shape={df_mir.shape}, bands={len(mir_cols)}")

    for tgt, log_y in [("pH", False), ("OC_pct", True), ("clay_pct", False), ("sand_pct", False)]:
        sub = df_mir.dropna(subset=[tgt, "country"]).copy()
        if tgt == "OC_pct":
            sub = sub[sub[tgt] <= 12.0].copy()
        for model_name in ["PLSR", "SVR", "Local_MBL (Spectral Neighbors)"]:
            res = train_and_evaluate_spectroscopy(
                sub,
                spectral_cols=mir_cols,
                wavelengths=mir_wls,
                target_col=tgt,
                group_col="country",
                model_name=model_name,
                convert_to_absorbance=False,  # MIR is already _abs
                savgol_smooth=True,
                savgol_window=11,
                snv=True,
                derivative=1,
                detrend=True,
                log1p_target=log_y,
                n_pls_components=18,
                test_size=0.2,
                cv_folds=5,
                random_state=42,
            )
            safe_m = model_name.split()[0].lower()
            run_id = f"v3_mir_{tgt}_{safe_m}"
            pfile = save_prediction_artifacts(run_id, res.predictions_df["y_true"], res.predictions_df["y_pred"], "test", task_type="regression")
            upsert_registry_entry(
                {
                    "run_id": run_id,
                    "module": "spectroscopy",
                    "stage": "Dry-Lab Upgrade (v3 MIR)",
                    "model_name": f"MIR + {model_name}",
                    "target": tgt,
                    "task_type": "regression",
                    "validation_method": res.validation_method,
                    "dataset_name": "OSSL ICRAF-ISRIC Mid-Infrared (MIR)",
                    "n_train": res.n_train,
                    "n_test": res.n_test,
                    "n_features": res.n_wavelengths,
                    "preprocessing": res.preprocessing_summary,
                    "hyperparameters": {},
                    "cv_metrics": res.cv_metrics,
                    "test_metrics": res.test_metrics,
                    "prediction_file": pfile,
                    "is_leakage_free": True,
                    "notes": "Mid-Infrared OSSL benchmark on untouched country-grouped test set.",
                }
            )
            print(f"  MIR {tgt:9s} | {model_name:30s} | CV R2={res.cv_metrics.get('r2')} | Test R2={res.test_metrics.get('r2')} | RMSE={res.test_metrics.get('rmse')}")

    print("\n=== [3/3] India Zero-Shot Transfer Check: Global Vis-NIR vs MIR + Local MBL ===")
    df_vis = load_ossl_visnir_dataset(stride=4, max_rows=None)
    vis_cols, _ = detect_spectral_columns(df_vis)
    for label, dframe, scols, use_abs in [
        ("Vis-NIR", df_vis, vis_cols, True),
        ("MIR", df_mir, mir_cols, False),
    ]:
        for tgt in ["pH", "OC_pct", "clay_pct", "sand_pct"]:
            sub = dframe.dropna(subset=[tgt, "country"]).copy()
            if tgt == "OC_pct":
                sub = sub[sub[tgt] <= 12.0].copy()
            tr = sub[sub["country"] != "India"]
            te = sub[sub["country"] == "India"]
            X_tr = tr[scols].to_numpy(dtype=float)
            y_tr = tr[tgt].to_numpy(dtype=float)
            X_te = te[scols].to_numpy(dtype=float)
            y_te = te[tgt].to_numpy(dtype=float)
            for mname, est in [
                ("PLSR", PLSRegression(n_components=18)),
                ("SVR", SVR(C=10.0, epsilon=0.1)),
                ("Local_MBL", LocalSpectralMBLRegressor(k_neighbors=80, n_pca=24, ridge_alpha=15.0)),
            ]:
                pipe = Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="median")),
                        ("spec", SpectralPreprocessor(convert_to_absorbance=use_abs, savgol_smooth=True, savgol_window=11, snv=True, derivative=1, detrend=True)),
                        ("sc", StandardScaler()),
                        ("est", est),
                    ]
                )
                pipe.fit(X_tr, y_tr)
                preds = np.asarray(pipe.predict(X_te), dtype=float).ravel()
                mets = compute_regression_metrics(y_te, preds)
                print(f"  India {label:7s} {tgt:8s} | {mname:9s} | n={len(y_te)} | R2={mets['r2']} | RMSE={mets['rmse']}")


if __name__ == "__main__":
    eval_microbiome_guilds()
    eval_ossl_mir_and_mbl()
