"""Tab 1: Soil Microbiome Model — Streamlit UI Module (v3.0 High-Accuracy Multi-Rank Pipeline).

Strictly uses legitimate microbial taxonomic abundance features (zero soil chemistry,
spectroscopy, GPS, study_id, or sample_id leakage). Displays dynamic saved v3.0
validation benchmarks, study-wise generalization, Top-20 predictive taxa, OOD warnings,
saved-model inference, and interactive custom model training.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src_ext.data_validation import detect_target_type, validate_dataframe
from src_ext.microbiome_ph_predict import predict_soil_ph_from_microbiome
from src_ext.microbiome_pipeline import (
    MICROBIOME_CLASSIFICATION_MODELS,
    MICROBIOME_REGRESSION_MODELS,
    NORMALIZATION_METHODS,
    compute_microbiome_ecological_summary,
    infer_microbiome_features,
    load_harmonized_510_dataframe,
    load_v1_cohort_dataframe,
    train_and_evaluate_microbiome,
)
from src_ext.microbiome_predict import predict_ph_class
from src_ext.model_evaluation import save_prediction_artifacts
from src_ext.model_interpretation import compute_partial_dependence_df
from src_ext.model_registry import upsert_registry_entry
from src_ext.visualization import (
    plot_actual_vs_predicted,
    plot_confusion_matrix,
    plot_correlation_heatmap,
    plot_distribution_histogram,
    plot_feature_importance,
    plot_partial_dependence,
    plot_residuals,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PATH = PROJECT_ROOT / "data_ext" / "sample" / "sample_microbiome.csv"
V3_META_PATH = PROJECT_ROOT / "models_ext" / "microbiome_ph_v3_meta.json"
TOP20_CSV_PATH = PROJECT_ROOT / "outputs" / "reports" / "microbiome_top20_feature_importance.csv"
LOSO_STUDY_CSV_PATH = PROJECT_ROOT / "outputs" / "reports" / "microbiome_v3_loso_by_study.csv"
PRED_DIR = PROJECT_ROOT / "outputs" / "predictions"


@st.cache_data(show_spinner=False)
def _load_v3_summary_artifacts() -> dict[str, Any]:
    out: dict[str, Any] = {}
    if V3_META_PATH.exists():
        out["meta"] = json.loads(V3_META_PATH.read_text(encoding="utf-8"))
    if TOP20_CSV_PATH.exists():
        out["top20"] = pd.read_csv(TOP20_CSV_PATH)
    if LOSO_STUDY_CSV_PATH.exists():
        out["loso_study"] = pd.read_csv(LOSO_STUDY_CSV_PATH)

    meta = out.get("meta") or {}
    ref_m = meta.get("best_reference_model", "").lower()
    loso_m = meta.get("best_unseen_study_loso_model", "").lower()
    if ref_m:
        p_ref = PRED_DIR / f"v5_microbiome_ref_{ref_m}_510_test.csv"
        if p_ref.exists():
            out["ref_preds"] = pd.read_csv(p_ref)
    if loso_m:
        p_loso = PRED_DIR / f"v5_microbiome_loso_{loso_m}_510_loso.csv"
        if p_loso.exists():
            out["loso_preds"] = pd.read_csv(p_loso)
    return out


def _render_saved_v3_benchmark_summary() -> None:
    art = _load_v3_summary_artifacts()
    meta = art.get("meta")
    if not meta:
        return

    tm = meta.get("training_data_metadata", {})
    vm = meta.get("validation_metrics", {})
    ref = vm.get("reference_holdout_8study", {})
    loso = vm.get("unseen_study_loso_8study", {})
    ind = vm.get("india_agricultural_5study_holdout", {})

    with st.expander(
        f"Verified Saved Microbiome pH Model ({meta.get('model_version', 'v3.0')}) — Performance, LOSO Generalization & Top Taxa",
        expanded=True,
    ):
        st.success(f"**Model Generalization Status:** {meta.get('reliability_status')}")
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("Best Reference Model", str(ref.get("model")))
        c2.metric("5-Fold CV R²", f"{ref.get('cv_r2')}")
        c3.metric("Untouched Test R²", f"{ref.get('test_r2')}")
        c4.metric("Test RMSE / MAE", f"{ref.get('test_rmse')} / {ref.get('test_mae')}")
        c5.metric(
            "vs Dummy Baseline",
            f"-{ref.get('rmse_improvement_pct')}% RMSE",
            help=f"DummyMean RMSE = {ref.get('baseline_rmse')} vs Model RMSE = {ref.get('test_rmse')}",
        )
        c6.metric("8-Study Unseen LOSO R²", f"{loso.get('loso_r2')}", help=f"Model: {loso.get('model')} | LOSO RMSE = {loso.get('loso_rmse')}")

        st.caption(
            f"**Matched Cohort:** `{tm.get('n_samples')}` QC-verified soil samples across `{tm.get('n_studies')}` independent studies "
            f"(laboratory pH `{tm.get('ph_min')} – {tm.get('ph_max')}`) | **Raw Microbial Features:** `{tm.get('n_raw_microbial_features')}` -> "
            f"**Selected Features:** `{tm.get('n_selected_reference_features')}` (Reference) / `{tm.get('n_selected_loso_features')}` (LOSO) | "
            f"**5-Study Indian Agricultural Holdout Test R²:** `{ind.get('test_r2')}` (`RMSE = {ind.get('test_rmse')}`)"
        )

        ref_preds = art.get("ref_preds")
        loso_preds = art.get("loso_preds")
        if ref_preds is not None and not ref_preds.empty:
            p1, p2 = st.columns(2)
            p1.plotly_chart(
                plot_actual_vs_predicted(
                    ref_preds["y_true"],
                    ref_preds["y_pred"],
                    title=f"Saved Best Model ({ref.get('model')}): Untouched Holdout Test (R² = {ref.get('test_r2')})",
                    unit="pH",
                ),
                width="stretch",
            )
            p2.plotly_chart(
                plot_residuals(
                    ref_preds["y_true"],
                    ref_preds["y_pred"],
                    title=f"Untouched Holdout Residuals (RMSE = {ref.get('test_rmse')}, MAE = {ref.get('test_mae')})",
                ),
                width="stretch",
            )

        sub_t1, sub_t2 = st.columns(2)
        with sub_t1:
            loso_st = art.get("loso_study")
            if loso_st is not None and not loso_st.empty:
                st.markdown(
                    f"**Study-Wise Performance (`{loso.get('model')}` Zero-Calibration 8-Study LOSO, R² = `{loso.get('loso_r2')}`)**"
                )
                st.dataframe(loso_st, width="stretch")
                if loso_preds is not None and not loso_preds.empty:
                    st.plotly_chart(
                        plot_actual_vs_predicted(
                            loso_preds["y_true"],
                            loso_preds["y_pred"],
                            title=f"Strict 8-Study Unseen-Lab LOSO (R² = {loso.get('loso_r2')}, RMSE = {loso.get('loso_rmse')})",
                            unit="pH",
                        ),
                        width="stretch",
                    )
        with sub_t2:
            top20 = art.get("top20")
            if top20 is not None and not top20.empty:
                st.markdown("**Top 20 Predictive Microbial Taxa & Log-Ratios (Associative, Non-Causal)**")
                st.dataframe(top20, width="stretch")


def _render_validation_box(val: Any) -> None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", val.n_rows)
    c2.metric("Columns", val.n_cols)
    c3.metric("Missing Cells", sum(val.missing_summary.values()))
    c4.metric("Duplicate Rows", val.duplicate_rows)
    for err in val.errors:
        st.error(err)
    for warn in val.warnings:
        st.warning(warn)
    for msg in val.info:
        st.info(msg)


def render_microbiome_tab() -> None:
    st.header("Tab 1 · Soil Microbiome Model")
    st.caption(
        "Predict laboratory soil pH strictly from bacterial 16S rRNA community composition "
        "(SILVA 138.1 harmonized Phylum/Class/Order/Family/Genus + Compositional Log-Ratios; zero soil chemistry, spectra, or GPS leakage)."
    )
    o1, o2 = st.columns(2)
    with o1:
        st.info(
            "**Objective:** Predict laboratory soil pH exclusively from bacterial 16S rRNA abundance profiles "
            "(harmonized taxonomic ranks and log-ratios), without using soil chemistry, spectra, or GPS coordinates as predictors."
        )
    with o2:
        st.info(
            "**Research Gap:** Soil microbiome models often overfit single-study cohorts and fail (`R² < 0`) across unseen labs "
            "due to primer differences and sparse count noise. This module harmonizes 8 global and Indian studies (`n=510`) "
            "to evaluate strict Leave-One-Study-Out (LOSO) transfer alongside within-domain generalization."
        )

    _render_saved_v3_benchmark_summary()

    # ── STEP 1: Upload microbiome dataset ─────────────────────────────────
    st.subheader("STEP 1: Select or Upload Microbiome Dataset")
    src_col, mode_col = st.columns([2, 1])
    with src_col:
        source_choice = st.radio(
            "Choose a Microbiome Dataset",
            [
                "Built-in Balanced 5-Study Sample (116 soils)",
                "Verified 8-Study Harmonized Cohort (510 soils, pH 3.56–10.00)",
                "Full 5-Study Indian Agricultural Cohort (268 soils)",
                "Upload My Own Microbiome CSV",
            ],
            horizontal=True,
            key="micro_source_choice",
        )
    with mode_col:
        workflow_mode = st.radio(
            "Mode",
            [
                "Predict Soil pH with Saved Optimized Model (v3.0)",
                "Train & Test Custom Microbiome Model",
                "Predict pH Group (Low/Med/High v1 Model)",
            ],
            key="micro_workflow_mode",
        )

    df: pd.DataFrame | None = None
    dataset_name = ""
    if source_choice == "Upload My Own Microbiome CSV":
        up = st.file_uploader(
            "Upload CSV (sample_id, bacterial genus counts/relative abundances OR SILVA multi-rank features, optional pH/study_id)",
            type=["csv"],
            key="micro_csv_upload",
        )
        if up is not None:
            df = pd.read_csv(up)
            dataset_name = up.name
    elif source_choice == "Verified 8-Study Harmonized Cohort (510 soils, pH 3.56–10.00)":
        df = load_harmonized_510_dataframe()
        dataset_name = "Verified 8-Study Soil Microbiome Cohort (n=510)"
    elif source_choice == "Full 5-Study Indian Agricultural Cohort (268 soils)":
        df = load_v1_cohort_dataframe(max_genera=150)
        dataset_name = "Full 5-Study Indian Soil Microbiome (n=268)"
    else:
        if SAMPLE_PATH.exists():
            df = pd.read_csv(SAMPLE_PATH)
            dataset_name = SAMPLE_PATH.name
        else:
            df = load_v1_cohort_dataframe(max_genera=60)
            dataset_name = "Balanced 5-Study Microbiome Sample"

    if df is None:
        st.info("Please upload a CSV file or select one of the built-in microbiome datasets above.")
        _render_scientific_explanation()
        return

    # ── STEP 2: Preview & Validate microbial features ─────────────────────
    st.subheader("STEP 2: Preview & Validate Microbial Features")
    st.dataframe(df.iloc[:8, : min(25, df.shape[1])], width="stretch")
    val = validate_dataframe(df.iloc[:, : min(80, df.shape[1])], unit_checks=False)
    _render_validation_box(val)
    if not val.valid:
        _render_scientific_explanation()
        return

    # ── Saved Model Inference Modes ───────────────────────────────────────
    if workflow_mode == "Predict Soil pH with Saved Optimized Model (v3.0)":
        st.subheader("STEP 3: Predict Soil pH Using Saved Complete Pipeline (v3.0)")
        pipe_mode_label = st.radio(
            "Saved Pipeline Calibration Mode",
            [
                "Reference-Calibrated Multi-Study Pipeline (best when your soils resemble the training studies)",
                "Unseen-Lab Universal Higher-Rank LOSO Pipeline (for samples from a new lab / protocol)",
            ],
            horizontal=True,
            key="micro_v3_mode_pick",
        )
        sel_mode = "loso" if "LOSO" in pipe_mode_label else "reference"
        if st.button("Predict Soil pH (Microbiome Only)", type="primary", key="micro_v2_pred_btn"):
            try:
                res_pred = predict_soil_ph_from_microbiome(df, mode=sel_mode)
                st.info(f"**Model Generalization Status:** {res_pred.reliability_status}")
                for w in res_pred.warnings:
                    st.warning(w)
                out_df = pd.DataFrame(
                    [
                        {
                            "sample_id": p.sample_id,
                            "predicted_pH": p.predicted_ph,
                            "ci95_low": p.ci95_low,
                            "ci95_high": p.ci95_high,
                            "taxa_overlap_frac": p.taxa_overlap_frac,
                            "ood_distance": p.ood_distance,
                            "ood_flag": p.ood_flag,
                        }
                        for p in res_pred.predictions
                    ]
                )
                n_ood = int(out_df["ood_flag"].sum())
                if n_ood > 0:
                    st.error(
                        f"Out-of-Distribution Alert: {n_ood}/{len(out_df)} sample(s) lie outside the 95th-percentile "
                        "training microbiome manifold (`ood_flag = True`). Treat extrapolated pH estimates with caution."
                    )
                if "pH" in df.columns and df["pH"].notna().sum() >= 3:
                    obs = pd.to_numeric(df["pH"], errors="coerce")
                    out_df.insert(1, "observed_pH", obs.values)
                    out_df.insert(3, "residual", (out_df["predicted_pH"] - out_df["observed_pH"]).round(3))
                    pc1, pc2 = st.columns(2)
                    pc1.plotly_chart(
                        plot_actual_vs_predicted(out_df["observed_pH"], out_df["predicted_pH"], title="Observed vs Predicted Soil pH", unit="pH"),
                        width="stretch",
                    )
                    pc2.plotly_chart(
                        plot_residuals(out_df["observed_pH"], out_df["predicted_pH"], title="Prediction Residuals"),
                        width="stretch",
                    )
                st.dataframe(out_df, width="stretch")
                st.download_button(
                    "Download Predicted Soil pH CSV",
                    data=out_df.to_csv(index=False).encode("utf-8"),
                    file_name="microbiome_predicted_ph_v3.csv",
                    mime="text/csv",
                )
            except Exception as exc:
                st.error(f"Prediction rejected: {exc}")
        _render_scientific_explanation()
        return

    if workflow_mode == "Predict pH Group (Low/Med/High v1 Model)":
        if st.button("Run Pre-trained v1 pH Group Predictor", type="primary", key="micro_v1_btn"):
            try:
                id_col = "sample_id" if "sample_id" in df.columns else df.columns[0]
                count_df = df.set_index(id_col).select_dtypes(include="number")
                res_v1 = predict_ph_class(count_df)
                out_df = pd.DataFrame(
                    [
                        {
                            "sample_id": p.sample_id,
                            "predicted_ph_class": p.predicted_class,
                            "ph_range": p.ph_class_range,
                            "ood_distance": p.ood_distance,
                            "ood_flag": p.ood_flag,
                            **{f"prob_{k}": v for k, v in p.class_probabilities.items()},
                        }
                        for p in res_v1.predictions
                    ]
                )
                for w in res_v1.warnings:
                    st.warning(w)
                st.dataframe(out_df, width="stretch")
            except Exception as exc:
                st.error(f"Could not score with pre-trained v1 genus model: {exc}")
        _render_scientific_explanation()
        return

    # ── STEP 3: Select target & validation strategy ───────────────────────
    st.subheader("STEP 3: Select Target & Validation Strategy")
    all_cols = list(df.columns)
    default_tgt_idx = next((i for i, c in enumerate(all_cols) if c in ("pH", "ph", "ph_class")), 0)
    c_t1, c_t2, c_t3, c_t4 = st.columns(4)
    with c_t1:
        target_col = st.selectbox("Target Variable", all_cols, index=default_tgt_idx, key="micro_target")
    inferred_task = detect_target_type(df[target_col])
    with c_t2:
        task_type = st.selectbox(
            "Task Type",
            ["regression", "classification"],
            index=0 if inferred_task == "regression" else 1,
            key="micro_task",
        )
    candidate_groups = ["None"] + [c for c in all_cols if c != target_col and df[c].nunique() < max(2, len(df) // 2)]
    default_grp_idx = next((i for i, c in enumerate(candidate_groups) if c in ("study_id", "batch", "site_id")), 0)
    with c_t3:
        group_choice = st.selectbox(
            "Study / Group Column",
            candidate_groups,
            index=default_grp_idx,
            key="micro_grp",
        )
    with c_t4:
        val_label = st.selectbox(
            "Validation Strategy",
            [
                "Study-Stratified Holdout + 5-Fold CV (Within-Domain)",
                "Leave-One-Study-Out LOSO (Unseen Study)",
                "Grouped Study Holdout + GroupKFold",
            ],
            index=0,
            key="micro_val_strat",
        )
        val_strat = (
            "stratified_holdout"
            if "Stratified" in val_label
            else ("loso" if "LOSO" in val_label else "group_holdout")
        )

    # ── STEP 4: Select preprocessing and model ────────────────────────────
    st.subheader("STEP 4: Select Preprocessing & Model")
    model_pool = MICROBIOME_REGRESSION_MODELS if task_type == "regression" else MICROBIOME_CLASSIFICATION_MODELS
    c_m1, c_m2, c_m3 = st.columns(3)
    with c_m1:
        model_name = st.selectbox("Model Algorithm", model_pool, index=0, key="micro_model")
    with c_m2:
        normalization = st.selectbox(
            "Microbial Abundance Transform",
            NORMALIZATION_METHODS,
            index=0,
            help="log1p preserves cross-study zero stability; CLR applies zero-replacement + centered log-ratio.",
            key="micro_norm",
        )
    with c_m3:
        k_choice = st.selectbox(
            "Feature Count Limit",
            ["All Filtered Taxa", 15, 25, 40, 60, 8, 5],
            index=2 if val_strat == "loso" else 0,
            key="micro_k_pick",
        )

    inferred_feats = infer_microbiome_features(df, target_col, None if group_choice == "None" else group_choice)
    has_hier = any(c.startswith(("phylum__", "class__", "ratio__")) for c in inferred_feats)

    with st.expander("Advanced Settings (SILVA Multi-Rank Harmonization, Prevalence, Correlation & Tuning)"):
        a1, a2, a3 = st.columns(3)
        with a1:
            min_prev = st.slider("Minimum Taxon Prevalence (Train Only)", 0.05, 0.70, 0.35 if val_strat == "loso" else 0.10, 0.05, key="micro_prev")
            corr_thresh = st.slider("Drop Redundant Taxa |r| >", 0.75, 1.00, 0.95, 0.02, key="micro_corr")
        with a2:
            auto_mr = st.checkbox("Auto-Aggregate Genus to SILVA Multi-Rank + Log-Ratios", value=(not has_hier), key="micro_automr")
            hr_only = st.checkbox("Universal Higher-Rank Taxa Only (Recommended for LOSO)", value=(val_strat == "loso" and has_hier), key="micro_hronly")
            add_eco = st.checkbox("Append Extra Functional Guild Shares", value=False, key="micro_eco")
        with a3:
            test_size = st.slider("Untouched Test Fraction", 0.15, 0.35, 0.20, 0.05, key="micro_test")
            cv_folds = st.slider("CV Folds", 3, 10, 5, key="micro_cv")
            tune_hp = st.checkbox("Hyperparameter Tuning in Train CV", value=True, key="micro_tune")
            save_to_registry = st.checkbox("Log run to Tab 5 Registry", value=True, key="micro_reg")

        use_all_micro = st.checkbox(
            f"Use all {len(inferred_feats)} strict microbial features (non-microbial metadata automatically excluded)",
            value=True,
            key="micro_use_all_feats",
        )
        if use_all_micro:
            feature_cols = inferred_feats
        else:
            feature_cols = st.multiselect(
                "Select Custom Subset of Microbial Features",
                options=inferred_feats,
                default=inferred_feats[: min(40, len(inferred_feats))],
                key="micro_feats",
            )

    with st.expander("Dry-Lab Microbial Diversity & Sparsity Diagnostics (Computed Strictly from Taxa)"):
        eco_df = compute_microbiome_ecological_summary(df.head(200), feature_cols[:250])
        if not eco_df.empty:
            num_mat = df[feature_cols].to_numpy(dtype=float)
            sparsity_pct = 100.0 * float((num_mat == 0.0).mean())
            e1, e2, e3, e4 = st.columns(4)
            e1.metric("Matrix Zero Sparsity", f"{sparsity_pct:.1f}%")
            e2.metric("Avg Taxa Richness", f"{eco_df['eco_richness'].mean():.1f}")
            e3.metric("Avg Shannon Diversity", f"{eco_df['eco_shannon_diversity'].mean():.2f}")
            e4.metric("Avg Simpson Index", f"{eco_df['eco_simpson_diversity'].mean():.3f}")
            st.dataframe(eco_df.head(12), width="stretch")

    # ── STEP 5: Run training and prediction ───────────────────────────────
    st.subheader("STEP 5: Run Training and Validation")
    if st.button("Train & Validate Microbiome Model", type="primary", key="micro_run_btn"):
        with st.spinner("Fitting leakage-free microbiome pipeline on training folds and evaluating untouched test data..."):
            try:
                eff_k = None if k_choice == "All Filtered Taxa" else int(k_choice)
                res = train_and_evaluate_microbiome(
                    df=df,
                    target_col=target_col,
                    feature_cols=feature_cols,
                    group_col=None if group_choice == "None" else group_choice,
                    task_type=task_type,
                    normalization=normalization,
                    add_ecological_features=add_eco,
                    auto_multirank=auto_mr,
                    higher_rank_only=hr_only,
                    min_prevalence=min_prev,
                    correlation_threshold=None if corr_thresh >= 0.999 else corr_thresh,
                    feature_k=eff_k,
                    model_name=model_name,
                    validation_strategy=val_strat,
                    tune_hyperparams=tune_hp,
                    test_size=test_size,
                    cv_folds=cv_folds,
                    random_state=42,
                )
                st.session_state["micro_result"] = res
                if save_to_registry:
                    run_id = f"interactive_microbiome_{model_name.lower()}_{target_col}"
                    pfile = save_prediction_artifacts(
                        run_id,
                        res.predictions_df["y_true"],
                        res.predictions_df["y_pred"],
                        split_label="test",
                        task_type=res.task_type,
                    )
                    upsert_registry_entry(
                        {
                            "run_id": run_id,
                            "module": "microbiome",
                            "stage": "Interactive",
                            "model_name": res.model_name,
                            "target": res.target_col,
                            "task_type": res.task_type,
                            "validation_method": res.validation_method,
                            "dataset_name": dataset_name,
                            "n_train": res.n_train,
                            "n_test": res.n_test,
                            "n_features": res.n_features_used,
                            "train_time_sec": res.train_time_sec,
                            "reliability_status": res.reliability_status,
                            "preprocessing": res.selection_method,
                            "hyperparameters": res.hyperparameters,
                            "train_metrics": res.train_metrics,
                            "cv_metrics": res.cv_metrics,
                            "test_metrics": res.test_metrics,
                            "baseline_metrics": res.baseline_metrics,
                            "prediction_file": pfile,
                            "is_leakage_free": True,
                            "notes": "Interactive microbiome-only run from Tab 1.",
                        }
                    )
            except Exception as exc:
                st.error(f"Model training failed: {exc}")

    # ── STEP 6: View results ──────────────────────────────────────────────
    res = st.session_state.get("micro_result")
    if res is not None:
        st.subheader("STEP 6: View Results (Untouched Test Set & Cross-Validation)")
        for w in res.warnings:
            st.warning(w)
        st.info(
            f"**Model Generalization Status:** {res.reliability_status} | "
            f"OOD Test Distance Median = {res.ood_summary.get('test_dist_median')} (95% Threshold = {res.ood_summary.get('threshold_95')}) | "
            f"Runtime = {res.train_time_sec}s"
        )
        st.caption(
            f"Validation: **{res.validation_method}** | Train={res.n_train} ({res.n_groups_train} studies), "
            f"Test={res.n_test} ({res.n_groups_test} studies) | Microbial Features: {res.n_features_raw} -> {res.n_features_used}"
        )

        if res.task_type == "regression":
            m1, m2, m3, m4, m5, m6, m7 = st.columns(7)
            m1.metric("Train R²", f"{res.train_metrics.get('r2')}")
            m2.metric("CV R²", f"{res.cv_metrics.get('r2')}")
            m3.metric("Test R²", f"{res.test_metrics.get('r2')}")
            m4.metric("Test RMSE", f"{res.test_metrics.get('rmse')}")
            m5.metric("Test MAE", f"{res.test_metrics.get('mae')}")
            m6.metric("Baseline RMSE", f"{res.baseline_metrics.get('rmse')}")
            m7.metric("RMSE Gain vs Dummy", f"{res.rmse_improvement_pct}%")

            ch1, ch2 = st.columns(2)
            ch1.plotly_chart(
                plot_actual_vs_predicted(res.predictions_df["y_true"], res.predictions_df["y_pred"], title=f"{res.target_col}: Actual vs Predicted"),
                width="stretch",
            )
            ch2.plotly_chart(
                plot_residuals(res.predictions_df["y_true"], res.predictions_df["y_pred"], title="Residuals (Predicted - Actual)"),
                width="stretch",
            )
            st.plotly_chart(
                plot_distribution_histogram(res.predictions_df["residual"], title="Residual Error Distribution", x_label="Residual"),
                width="stretch",
            )
        else:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("CV Balanced Acc", f"{res.cv_metrics.get('balanced_accuracy')}")
            m2.metric("Test Accuracy", f"{res.test_metrics.get('accuracy')}")
            m3.metric("Test F1", f"{res.test_metrics.get('f1_weighted')}")
            m4.metric("Test ROC-AUC", f"{res.test_metrics.get('roc_auc')}")
            st.plotly_chart(
                plot_confusion_matrix(res.test_metrics.get("confusion_matrix", []), res.test_metrics.get("class_labels", [])),
                width="stretch",
            )

        if not res.error_by_study_df.empty:
            st.markdown("**Study-Wise Test Performance**")
            st.dataframe(res.error_by_study_df, width="stretch")

        # ── STEP 7: View SHAP and microbial interpretation ────────────────
        st.subheader("STEP 7: Top 20 Predictive Taxa, SHAP & Fold Stability")
        with st.expander("Feature Selection Audit Panel (Microbiome-Only Compliance)", expanded=True):
            fa1, fa2, fa3 = st.columns(3)
            fa1.metric("Microbial Columns Available", res.n_features_raw)
            fa2.metric("Non-Microbial Columns Excluded", len(res.excluded_cols))
            fa3.metric("Final Selected Taxa / Ratios", len(res.selected_taxa))
            st.markdown(f"**Selection Pipeline:** `{res.selection_method}`")
            st.markdown(f"**Selected Features:** `{', '.join(res.selected_taxa[:18])}`" + (" ..." if len(res.selected_taxa) > 18 else ""))
            st.markdown(f"**Excluded Non-Microbial / ID Columns:** `{', '.join(res.excluded_cols[:18])}`")

        if res.shap_df is not None and not res.shap_df.empty:
            st.markdown("**Top 20 Predictive Microbial Features (SHAP + Taxonomic Rank + Direction)**")
            st.dataframe(res.shap_df.head(20), width="stretch")
        else:
            st.markdown("**Top 20 Predictive Microbial Features (Permutation Importance)**")
            st.dataframe(res.feature_importance_df.head(20), width="stretch")

        c_sh, c_im = st.columns(2)
        with c_sh:
            if res.shap_df is not None and not res.shap_df.empty:
                st.plotly_chart(
                    plot_feature_importance(res.shap_df.head(15), x_col="mean_abs_shap", y_col="feature", title="SHAP Summary (Top 15 Taxa / Log-Ratios)"),
                    width="stretch",
                )
            else:
                st.plotly_chart(
                    plot_feature_importance(res.feature_importance_df.head(15), title="Top 15 Permuted Microbial Features"),
                    width="stretch",
                )
        with c_im:
            top_feats = [f for f in res.feature_importance_df["feature"].head(10).tolist() if f in df.columns]
            if len(top_feats) >= 2:
                st.plotly_chart(
                    plot_correlation_heatmap(df[top_feats], title="Top Microbial Taxa Correlation Heatmap"),
                    width="stretch",
                )

        if not res.feature_stability_df.empty:
            st.markdown("**Feature Stability Across Cross-Validation Folds**")
            st.dataframe(res.feature_stability_df, width="stretch")

        if res.task_type == "regression" and not res.feature_importance_df.empty and res.pipeline is not None:
            top_pdp = [f for f in res.feature_importance_df["feature"].tolist() if f in feature_cols][:3]
            if top_pdp:
                pdp_df = compute_partial_dependence_df(
                    res.pipeline, df[feature_cols].dropna().head(120).to_numpy(dtype=float), feature_cols, top_features=top_pdp
                )
                if not pdp_df.empty:
                    st.plotly_chart(
                        plot_partial_dependence(pdp_df, title="Partial Dependence Curves for Top Microbial Taxa"),
                        width="stretch",
                    )

        # ── STEP 8: Download predictions and reports ──────────────────────
        st.subheader("STEP 8: Download Predictions and Feature Reports")
        dl1, dl2 = st.columns(2)
        dl1.download_button(
            "Download Test Predictions CSV",
            data=res.predictions_df.to_csv(index=False).encode("utf-8"),
            file_name=f"microbiome_{res.target_col}_{res.model_name.lower()}_predictions.csv",
            mime="text/csv",
            key="micro_dl_btn",
        )
        if not res.feature_stability_df.empty:
            dl2.download_button(
                "Download Feature Stability CSV",
                data=res.feature_stability_df.to_csv(index=False).encode("utf-8"),
                file_name=f"microbiome_{res.target_col}_feature_stability.csv",
                mime="text/csv",
                key="micro_dl_stab",
            )

    _render_scientific_explanation()


def _render_scientific_explanation() -> None:
    st.divider()
    st.subheader("Scientific Explanation, Methodology & Limitations")
    meta = _load_v3_summary_artifacts().get("meta") or {}
    vm = meta.get("validation_metrics", {})
    ref = vm.get("reference_holdout_8study", {})
    loso = vm.get("unseen_study_loso_8study", {})
    conf = meta.get("study_identity_confound_check", {})
    st.markdown(
        f"""
- **What this module does & why it matters**: Soil pH strongly structures bacterial community composition across soils. Estimating pH from 16S rRNA amplicon profiles tests whether microbial community signatures retain measurable soil acidity/alkalinity signals across studies.
- **Inputs & outputs**: Takes strictly **microbial taxonomic abundance features** (SILVA 138.1 genus/family/order/class/phylum counts + diversity & compositional log-ratios) and predicts **continuous laboratory soil pH** (plus `Low / Medium / High` pH class in the legacy `v1` workflow). Chemistry, GPS coordinates, `study_id`, and sequencing depth are strictly excluded from features.
- **Methodology (Machine Learning Pipeline)**: Uses training-fold-only prevalence/variance filtering, normalization (`log1p` depth-normalized multi-rank features or `CLR`), correlation pruning, and regularized/ensemble ML (`ExtraTrees` for reference holdout `Test R² = {ref.get('test_r2')}`; `PLSR` with `40` universal higher-rank features for unseen-study `LOSO R² = {loso.get('loso_r2')}`, `RMSE = {loso.get('loso_rmse')}`).
- **Study-identity confound disclosure**: Predicting each test soil using only its training study mean gives `R² = {conf.get('study_mean_baseline_test_r2')}` because the 8 cohorts span distinct pH regimes; within-study performance (`outputs/reports/microbiome_v3_within_study_holdout.csv`) confirms microbial features improve predictions beyond study means on wide-gradient cohorts.
- **Practical applications & limitations**: Useful for ecological biomonitoring and cross-cohort microbiome modeling, **not** as a standalone replacement for cheap field pH meters. Cross-study primer differences (`V1–V2`, `V3–V4`, `V4`), sequencing platforms (454 vs. Illumina), and pH methods (water vs. KCl) remain partial batch effects, and SHAP associations reflect correlation rather than causation.
"""
    )
