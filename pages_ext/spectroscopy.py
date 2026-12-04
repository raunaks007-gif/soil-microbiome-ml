"""Tab 2: Soil Spectroscopy Model (Vis-NIR / MIR) — Streamlit UI Module.

Workflow:
UPLOAD DATA -> PREVIEW -> VALIDATE -> CONFIGURE -> RUN MODEL -> RESULTS -> DOWNLOAD -> SCIENTIFIC EXPLANATION
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src_ext.data_validation import validate_dataframe
from src_ext.model_evaluation import save_prediction_artifacts
from src_ext.model_registry import upsert_registry_entry
from src_ext.spectroscopy_pipeline import (
    SPECTROSCOPY_MODELS,
    detect_spectral_columns,
    infer_spectral_targets,
    load_ossl_mir_dataset,
    load_ossl_visnir_dataset,
    train_and_evaluate_spectroscopy,
)
from src_ext.visnir_predict import get_mir_meta, get_visnir_meta, predict_soil_from_spectra
from src_ext.visualization import (
    plot_actual_vs_predicted,
    plot_residuals,
    plot_spectral_curves,
    plot_wavelength_importance,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_SPEC_PATH = PROJECT_ROOT / "data_ext" / "sample" / "sample_spectroscopy.csv"


def render_spectroscopy_tab() -> None:
    st.header("Tab 2 · Soil Spectroscopy Model (Vis-NIR / MIR)")
    st.caption(
        "Predict soil carbon, pH, sand, and clay quickly using dried soil light scans (spectra) "
        "so labs need fewer slow and expensive wet-chemical tests."
    )
    o1, o2 = st.columns(2)
    with o1:
        st.info(
            "**Objective:** Predict `pH`, organic carbon (`OC %`), `clay %`, and `sand %` rapidly from dried soil diffuse "
            "Vis-NIR (`350–2500 nm`) and Mid-Infrared MIR (`600–4000 cm⁻¹`) scans as a rapid complement to wet chemistry."
        )
    with o2:
        st.info(
            "**Research Gap:** Baseline Vis-NIR linear PLSR degrades across unseen countries (`India clay R² = -0.1801`) due to scatter "
            "and mineral shifts. This module evaluates multi-derivative pretreatments (`SNV + SG1 + SG2`) and Country-OOF ensembles "
            "across `4,071` OSSL soils (`56` countries), showing strong cross-country transfer with MIR (`R² = 0.79–0.87`)."
        )

    # ── 1. UPLOAD DATA ────────────────────────────────────────────────────
    st.subheader("1. Upload Data")
    c_src, c_mode = st.columns([2, 1])
    with c_src:
        source = st.radio(
            "Choose a Spectral Dataset",
            [
                "Upload My Spectroscopy CSV",
                "Built-in Global Vis-NIR Scans (OSSL)",
                "Built-in Global Mid-Infrared (MIR) Scans (OSSL)",
                "India Demo Scans (MIR + Lab Truth)",
                "India Demo Scans (Vis-NIR + Lab Truth)",
                "Ready-Made Sample Spectra File",
            ],
            horizontal=True,
            key="spec_source",
        )
    with c_mode:
        mode = st.radio(
            "What would you like to do?",
            ["Train & Test a Custom Model", "Predict pH, Carbon, Sand & Clay with Saved Model"],
            key="spec_mode",
        )

    df: pd.DataFrame | None = None
    dataset_name = ""
    if source == "Upload My Spectroscopy CSV":
        up = st.file_uploader(
            "Upload your Spectral CSV (light wavelength columns + lab soil measurements)",
            type=["csv"],
            key="spec_upload",
        )
        if up is not None:
            df = pd.read_csv(up)
            dataset_name = up.name
    elif source == "Built-in Global Vis-NIR Scans (OSSL)":
        @st.cache_data(show_spinner="Loading global soil Vis-NIR scan dataset...")
        def _cached_ossl() -> pd.DataFrame:
            return load_ossl_visnir_dataset(stride=2, max_rows=1800)

        df = _cached_ossl()
        dataset_name = "Built-in OSSL Vis-NIR Soil Dataset (1,800 soils)"
    elif source == "Built-in Global Mid-Infrared (MIR) Scans (OSSL)":
        @st.cache_data(show_spinner="Loading global soil Mid-Infrared (MIR) dataset...")
        def _cached_ossl_mir() -> pd.DataFrame:
            return load_ossl_mir_dataset(stride=4, max_rows=1800)

        df = _cached_ossl_mir()
        dataset_name = "Built-in OSSL Mid-Infrared MIR Dataset (1,800 soils)"
    elif source == "India Demo Scans (MIR + Lab Truth)":
        p_mir = PROJECT_ROOT / "models_ext" / "mir_india_demo_spectra.csv"
        if p_mir.exists():
            df = pd.read_csv(p_mir)
            dataset_name = p_mir.name
    elif source == "India Demo Scans (Vis-NIR + Lab Truth)":
        p_vis = PROJECT_ROOT / "models_ext" / "visnir_india_demo_spectra.csv"
        if p_vis.exists():
            df = pd.read_csv(p_vis)
            dataset_name = p_vis.name
    else:
        if SAMPLE_SPEC_PATH.exists():
            df = pd.read_csv(SAMPLE_SPEC_PATH)
            dataset_name = SAMPLE_SPEC_PATH.name

    if df is None:
        st.info("Please upload a CSV file or pick one of the built-in soil scan datasets above.")
        _render_scientific_explanation()
        return

    # ── Pre-trained Scoring Path ──────────────────────────────────────────
    if mode == "Predict pH, Carbon, Sand & Clay with Saved Model":
        st.subheader("2. Preview & 3. Check Spectral Data")
        st.dataframe(df.head(8), width="stretch")
        if st.button("Predict pH, Carbon %, Sand % & Clay %", type="primary", key="spec_score_btn"):
            try:
                id_col = "sample_id" if "sample_id" in df.columns else None
                work = df.set_index(id_col) if id_col else df
                res = predict_soil_from_spectra(work)
                for w in res.warnings:
                    st.warning(w)
                out_df = pd.DataFrame(
                    [
                        {
                            "sample_id": p.sample_id,
                            "pred_pH": p.predicted_ph,
                            "pred_OC_pct": p.predicted_oc_pct,
                            "pred_sand_pct": p.predicted_sand_pct,
                            "pred_clay_pct": p.predicted_clay_pct,
                            "ood_distance_snv": p.ood_distance_snv,
                            "ood_flag": p.ood_flag,
                        }
                        for p in res.predictions
                    ]
                )
                st.caption(
                    f"Scored via `{res.model_meta.get('dataset', 'OSSL v2')}` (`{res.model_meta.get('preprocessing', '')}`)."
                )
                st.dataframe(out_df, width="stretch")
                st.download_button(
                    "Download Saved-Model Predictions CSV",
                    data=out_df.to_csv(index=False).encode("utf-8"),
                    file_name="spectroscopy_saved_predictions.csv",
                    mime="text/csv",
                )
            except Exception as exc:
                st.error(
                    "Scoring failed (check that wavelength columns match either "
                    "`scan_visnir.350_ref..2500_ref` or `scan_mir.600_abs..4000_abs`): "
                    f"{exc}"
                )
        _render_scientific_explanation()
        return

    # ── 2. PREVIEW ────────────────────────────────────────────────────────
    st.subheader("2. Preview")
    st.dataframe(df.head(8), width="stretch")

    # ── 3. VALIDATE ───────────────────────────────────────────────────────
    st.subheader("3. Check Data Quality")
    auto_spec_cols, auto_wls = detect_spectral_columns(df)
    val = validate_dataframe(df, unit_checks=False, max_outlier_cols=25)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Soil Samples", val.n_rows)
    c2.metric("Light Bands Found", len(auto_spec_cols))
    c3.metric("Missing Cells", sum(val.missing_summary.values()))
    c4.metric("Duplicate Rows", val.duplicate_rows)
    for err in val.errors:
        st.error(err)
    for warn in val.warnings:
        st.warning(warn)

    # ── 4. CONFIGURE ──────────────────────────────────────────────────────
    st.subheader("4. Choose Soil Target, Cleaning Steps & Model")
    cand_targets = infer_spectral_targets(df, auto_spec_cols)
    if not cand_targets:
        cand_targets = [c for c in df.select_dtypes(include="number").columns]

    c_t, c_m, c_g = st.columns(3)
    with c_t:
        default_t = next((i for i, c in enumerate(cand_targets) if c in ("pH", "OC_pct", "clay_pct")), 0)
        target_col = st.selectbox("Soil Property to Predict", cand_targets, index=default_t, key="spec_target")
    with c_m:
        model_name = st.selectbox("Machine Learning Model", SPECTROSCOPY_MODELS, index=0, key="spec_model")
    with c_g:
        group_opts = ["None"] + [c for c in df.columns if c not in auto_spec_cols and c != target_col and df[c].nunique() < max(2, len(df) // 2)]
        def_g = next((i for i, c in enumerate(group_opts) if c in ("country", "study_id", "site")), 0)
        group_col = st.selectbox("Keep Same Country/Site Together", group_opts, index=def_g, key="spec_group")

    is_already_abs = bool(auto_spec_cols and any(str(c).endswith("_abs") for c in auto_spec_cols[:5]))
    with st.expander("Advanced Settings (Optional: Curve Cleaning & Split Options)"):
        p1, p2, p3 = st.columns(3)
        with p1:
            use_abs = st.checkbox(
                "Convert Light Bounce to Absorbance",
                value=not is_already_abs,
                help="Unchecked automatically for MIR absorbance (_abs) files.",
                key="spec_abs",
            )
            use_sg = st.checkbox("Smooth Noisy Curves (Savitzky-Golay)", value=True, key="spec_sg")
            sg_win = st.slider("Smoothing Window Size", 5, 25, 11, 2, key="spec_sg_w")
        with p2:
            use_snv = st.checkbox("Balance Curve Brightness (SNV)", value=True, key="spec_snv")
            use_msc = st.checkbox("Fix Grain-Size Scatter (MSC)", value=False, key="spec_msc")
            use_detrend = st.checkbox("Remove Slope Tilt (Detrend)", value=True, key="spec_detrend")
        with p3:
            deriv = st.selectbox(
                "Spectral Derivative Mode ('multi' = SNV+1st+2nd Deriv)",
                ["multi", 0, 1, 2],
                index=0,
                key="spec_deriv",
            )
            log_y = st.checkbox("Log-Scale Skewed Target (good for Carbon %)", value=(target_col == "OC_pct"), key="spec_logy")
            n_comp = st.slider("PLSR Latent Components", 2, 32, 24, key="spec_ncomp")

        spec_cols_override = st.multiselect(
            "Manually Pick Wavelength Columns (optional)",
            options=list(df.select_dtypes(include="number").columns),
            default=auto_spec_cols,
            key="spec_cols_manual",
        )
        test_size = st.slider("Holdout Test Share (Kept Untouched)", 0.15, 0.40, 0.20, 0.05, key="spec_test_frac")
        save_to_reg = st.checkbox("Save score to Tab 5 Comparison Table", value=True, key="spec_save_reg")

    # ── 5. RUN MODEL ──────────────────────────────────────────────────────
    st.subheader("5. Run Model")
    if st.button("Train & Test Spectroscopy Model", type="primary", key="spec_run_btn"):
        with st.spinner("Cleaning light curves, training model, and testing on unseen samples..."):
            try:
                use_cols = spec_cols_override if spec_cols_override else auto_spec_cols
                wls = auto_wls if len(use_cols) == len(auto_spec_cols) else list(range(len(use_cols)))
                res = train_and_evaluate_spectroscopy(
                    df=df,
                    spectral_cols=use_cols,
                    wavelengths=wls,
                    target_col=target_col,
                    group_col=None if group_col == "None" else group_col,
                    model_name=model_name,
                    convert_to_absorbance=use_abs,
                    savgol_smooth=use_sg,
                    savgol_window=sg_win,
                    snv=use_snv,
                    msc=use_msc,
                    derivative=deriv,
                    detrend=use_detrend,
                    standardize=True,
                    log1p_target=log_y,
                    n_pls_components=n_comp,
                    test_size=test_size,
                    cv_folds=5,
                    random_state=42,
                )
                st.session_state["spec_result"] = res
                if save_to_reg:
                    run_id = f"interactive_spec_{model_name.lower()}_{target_col}"
                    pfile = save_prediction_artifacts(
                        run_id,
                        res.predictions_df["y_true"],
                        res.predictions_df["y_pred"],
                        split_label="test",
                        task_type="regression",
                    )
                    upsert_registry_entry(
                        {
                            "run_id": run_id,
                            "module": "spectroscopy",
                            "stage": "Interactive",
                            "model_name": res.model_name,
                            "target": res.target_col,
                            "task_type": "regression",
                            "validation_method": res.validation_method,
                            "dataset_name": dataset_name,
                            "n_train": res.n_train,
                            "n_test": res.n_test,
                            "n_features": res.n_wavelengths,
                            "preprocessing": res.preprocessing_summary,
                            "hyperparameters": {"n_pls_components": n_comp if model_name == "PLSR" else None},
                            "cv_metrics": res.cv_metrics,
                            "test_metrics": res.test_metrics,
                            "prediction_file": pfile,
                            "is_leakage_free": True,
                            "notes": "Interactive user run from Tab 2.",
                        }
                    )
            except Exception as exc:
                st.error(f"Spectroscopy training failed: {exc}")

    # ── 6. RESULTS ────────────────────────────────────────────────────────
    res = st.session_state.get("spec_result")
    if res is not None:
        st.subheader("6. Results")
        for w in res.warnings:
            st.warning(w)
        st.caption(
            f"Validation: **{res.validation_method}** | Pipeline: `{res.preprocessing_summary}` | "
            f"Train={res.n_train}, Test={res.n_test}, Bands={res.n_wavelengths}"
        )
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("CV R² (Train)", f"{res.cv_metrics.get('r2')}")
        m2.metric("Test R²", f"{res.test_metrics.get('r2')}")
        m3.metric("Test RMSE", f"{res.test_metrics.get('rmse')}")
        m4.metric("Test MAE", f"{res.test_metrics.get('mae')}")
        m5.metric("RPD", f"{res.test_metrics.get('rpd')}")

        st.plotly_chart(
            plot_spectral_curves(res.wavelengths, res.X_raw_sample, res.X_preprocessed_sample),
            width="stretch",
        )
        c_left, c_right = st.columns(2)
        c_left.plotly_chart(
            plot_actual_vs_predicted(res.predictions_df["y_true"], res.predictions_df["y_pred"], title=f"{res.target_col}: Observed vs Predicted"),
            width="stretch",
        )
        c_right.plotly_chart(
            plot_residuals(res.predictions_df["y_true"], res.predictions_df["y_pred"]),
            width="stretch",
        )
        st.plotly_chart(plot_wavelength_importance(res.wavelength_importance_df), width="stretch")
        st.dataframe(res.predictions_df.head(50), width="stretch")

        # ── 7. DOWNLOAD ───────────────────────────────────────────────────
        st.subheader("7. Download")
        st.download_button(
            "Download Spectroscopy Predictions & 95% Intervals CSV",
            data=res.predictions_df.to_csv(index=False).encode("utf-8"),
            file_name=f"spectroscopy_{res.target_col}_{res.model_name.lower()}_predictions.csv",
            mime="text/csv",
            key="spec_dl_btn",
        )

    _render_scientific_explanation()


def _render_scientific_explanation() -> None:
    st.divider()
    st.subheader("8. Validated Spectroscopy v2 Performance & Science")
    try:
        vis_m = get_visnir_meta()
        mir_m = get_mir_meta()
        rows = []
        for mod_label, mdoc in [("Vis-NIR (350-2500 nm)", vis_m), ("MIR (600-4000 cm-1)", mir_m)]:
            for tname, info in mdoc.get("targets", {}).items():
                rows.append(
                    {
                        "Sensor": mod_label,
                        "Property": tname,
                        "Samples": info.get("n_samples_total"),
                        "Country 5-CV R2": info.get("country_cv_r2"),
                        "Unseen-Country Test R2": info.get("country_test_r2"),
                        "Test RMSE": info.get("country_test_rmse"),
                        "India Holdout R2": info.get("india_holdout_r2"),
                        "Within-Lib 5-CV R2": info.get("within_lib_5cv_r2"),
                    }
                )
        if rows:
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        bench_img = PROJECT_ROOT / "outputs" / "plots" / "spectroscopy_v2_benchmark.png"
        if bench_img.exists():
            st.image(str(bench_img), caption="OSSL v1.3 Spectroscopy v2 Generalization Benchmark", width="stretch")
    except Exception:
        pass

    st.markdown("### Scientific Explanation, Methodology & Limitations")
    st.markdown(
        """
- **What it does & why it matters**: Diffuse reflectance spectroscopy shines light onto dried, sieved soil and reads molecular/mineral absorption features in seconds—reducing reliance on slow wet-lab acid digestion for `OC`, texture, and `pH`.
- **Inputs & outputs**: Accepts aligned **Vis-NIR (`350–2500 nm`)** or **MIR (`600–4000 cm⁻¹`)** spectral bands and predicts **`pH`, `OC %`, `clay %`, and `sand %`** along with `95%` SNV out-of-distribution (OOD) flags.
- **Methodology (Machine Learning Model)**: Applies `Absorbance = -log10(R)` (for Vis-NIR reflectance), Savitzky-Golay smoothing/1st/2nd derivatives + `SNV` (and optional `MSC`/`Detrend` fitted strictly on training folds), followed by Country-OOF weighted **Ensembles (`Ridge + PLS-XGBoost + RBF-SVR + Local MBL`)** or custom user-selected regressors (`PLSR`, `SVR`, `Local_MBL`, `XGBoost`).
- **Practical applications & limitations**: Suitable for high-throughput soil survey screening when soils are dry and sieved. Moisture, clods, regional clay mineralogy shifts (e.g., negative India-only MIR `clay_pct` transfer `R² = -0.23` despite `0.79` global unseen-country `R²`), and indirect `pH` inference require local calibration samples (`spiking`) before regional field deployment.
"""
    )
