"""Tab 5: Model Performance and Comparison — Clear & Interactive Streamlit UI.

Strictly driven by saved, verified artifacts:
- outputs/reports/model_registry.json
- outputs/predictions/*.csv
- results/tables/*.csv (read-only v1 microbiome benchmark files)
Never displays fabricated or hardcoded performance metrics.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from src_ext.microbiome_pipeline import load_v1_cohort_dataframe
from src_ext.model_evaluation import compute_classification_metrics
from src_ext.model_registry import (
    get_registry_dataframe,
    load_predictions_for_run,
    load_registry,
)
from src_ext.spectroscopy_pipeline import (
    SpectralPreprocessor,
    detect_spectral_columns,
    load_ossl_visnir_dataset,
)
from src_ext.visualization import (
    format_readable_label,
    plot_actual_vs_predicted,
    plot_confusion_matrix,
    plot_correlation_heatmap,
    plot_cv_vs_test_comparison,
    plot_distribution_histogram,
    plot_feature_importance,
    plot_generalization_scatter,
    plot_learning_curve,
    plot_model_comparison_bars,
    plot_prediction_error_distribution,
    plot_residuals,
    plot_spectral_curves,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_TABLES = PROJECT_ROOT / "results" / "tables"

_MODULE_LABELS = {
    "All Domains": None,
    "Soil Microbiome": "microbiome",
    "Soil Spectroscopy (Vis-NIR & MIR)": "spectroscopy",
    "Punjab Soil Mapping": "punjab_mapping",
}


def _pretty_module(mod: str) -> str:
    return {
        "microbiome": "Soil Microbiome",
        "spectroscopy": "Soil Spectroscopy",
        "punjab_mapping": "Punjab Soil Map",
    }.get(str(mod), format_readable_label(mod))


def _build_original_vs_improved_table(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Pair Original (v1) vs best Improved / v2 / v3 model per (module, target)."""
    rows: list[dict[str, Any]] = []
    grouped: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = {}
    for rec in records:
        key = (str(rec.get("module")), str(rec.get("target")))
        bucket = grouped.setdefault(key, {"orig": [], "imp": []})
        stage = str(rec.get("stage", ""))
        if "Original" in stage:
            bucket["orig"].append(rec)
        elif "Improved" in stage or "Upgrade" in stage or "Spectroscopy v2" in stage:
            bucket["imp"].append(rec)

    for (mod, tgt), bucket in sorted(grouped.items()):
        if not bucket["orig"] and not bucket["imp"]:
            continue
        orig = bucket["orig"][0] if bucket["orig"] else None
        task = (orig or bucket["imp"][0]).get("task_type", "regression")
        metric_key = "r2" if task == "regression" else "balanced_accuracy"
        best_imp = None
        if bucket["imp"]:
            def _score(r: dict[str, Any]) -> float:
                val = (r.get("test_metrics") or {}).get(metric_key)
                if val is None and task == "classification":
                    val = (r.get("test_metrics") or {}).get("accuracy")
                return float(val) if val is not None else -1e9
            best_imp = max(bucket["imp"], key=_score)

        o_test = (orig.get("test_metrics") or {}) if orig else {}
        i_test = (best_imp.get("test_metrics") or {}) if best_imp else {}
        i_cv = (best_imp.get("cv_metrics") or {}) if best_imp else {}

        o_val = o_test.get(metric_key) or (o_test.get("accuracy") if task == "classification" else None)
        i_val = i_test.get(metric_key) or (i_test.get("accuracy") if task == "classification" else None)
        delta_primary = (
            round(float(i_val) - float(o_val), 4)
            if (o_val is not None and i_val is not None)
            else None
        )
        rows.append(
            {
                "Domain": _pretty_module(mod),
                "_raw_module": mod,
                "Soil Property": format_readable_label(tgt),
                "Original Model": format_readable_label(orig.get("model_name") if orig else "N/A", 36),
                "Original Test Score": o_val,
                "Best Upgraded Model": format_readable_label(best_imp.get("model_name") if best_imp else "N/A", 42),
                "Upgraded CV Score": i_cv.get(metric_key),
                "Upgraded Test Score": i_val,
                "Upgraded Error (RMSE)": i_test.get("rmse"),
                "Gain vs Original": delta_primary,
                "Test Samples": best_imp.get("n_test") if best_imp else (orig.get("n_test") if orig else None),
            }
        )
    return pd.DataFrame(rows)


def _select_display_rows(sub_df: pd.DataFrame, view_mode: str, metric_col: str, max_items: int) -> pd.DataFrame:
    """Filter registry rows into crisp, non-crowded slices for visualization."""
    if sub_df.empty:
        return sub_df
    if view_mode == "Best Model per Soil Property":
        asc = "rmse" in metric_col.lower()
        clean = sub_df.dropna(subset=[metric_col]).sort_values(metric_col, ascending=asc)
        return clean.groupby(["module", "target"], as_index=False).first()
    if view_mode == "Original (v1) vs Latest Upgrade":
        is_orig = sub_df["stage"].astype(str).str.contains("Original", case=False)
        is_up = sub_df["stage"].astype(str).str.contains("Improved|v2|v3|Upgrade", case=False)
        picked = pd.concat(
            [
                sub_df[is_orig].groupby(["module", "target"], as_index=False).first(),
                sub_df[is_up].dropna(subset=["test_r2"]).sort_values("test_r2", ascending=False).groupby(["module", "target"], as_index=False).first(),
            ],
            ignore_index=True,
        )
        return picked.head(max_items)
    # Compare All Models (Top N)
    asc = "rmse" in metric_col.lower()
    return sub_df.dropna(subset=[metric_col]).sort_values(metric_col, ascending=asc).head(max_items)


def render_model_performance_tab() -> None:
    st.header("Tab 5 · Model Performance & Interactive Comparison")
    st.caption(
        "Explore real, leakage-free accuracy scores across Soil Microbiome, Light Spectroscopy (Vis-NIR & MIR), "
        "and Punjab Soil Mapping. Higher R² and lower RMSE error mean stronger predictions."
    )
    o1, o2 = st.columns(2)
    with o1:
        st.info(
            "**Objective:** Audit, compare, and inspect every baseline (`v1`) and upgraded (`v2`/`v3`) machine learning model "
            "across Soil Microbiome, Vis-NIR/MIR Spectroscopy, and Punjab Spatial Mapping in one transparent leaderboard."
        )
    with o2:
        st.info(
            "**Research Gap:** Agricultural ML studies often report non-comparable random-split metrics or conceal cross-study/cross-country "
            "domain drops. This dashboard enforces leakage-free grouped benchmarks (`study_id`, `country`, GPS coordinates) paired side-by-side "
            "with `DummyRegressor` baselines and untouched holdout error diagnostics."
        )

    records = load_registry()
    df_reg = get_registry_dataframe()
    if df_reg.empty:
        st.warning("No saved model results found yet in `outputs/reports/model_registry.json`.")
        return

    # ── 1. Domain Switcher & Headline KPIs ────────────────────────────────
    sel_domain_label = st.radio(
        "Choose a Soil Modeling Domain to Inspect",
        list(_MODULE_LABELS.keys()),
        horizontal=True,
        key="tab5_domain_radio",
    )
    sel_mod_code = _MODULE_LABELS[sel_domain_label]
    dom_df = df_reg if sel_mod_code is None else df_reg[df_reg["module"] == sel_mod_code]

    clean_reg = dom_df[(dom_df["task_type"] == "regression") & (dom_df["leakage_free"])].dropna(subset=["test_r2"])
    if not clean_reg.empty:
        top_row = clean_reg.sort_values("test_r2", ascending=False).iloc[0]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Top Validated Test R²", f"{float(top_row['test_r2']):.3f}", help=f"{top_row['model_name']} ({top_row['target']})")
        k2.metric("Top Cross-Validation R²", f"{float(top_row['cv_primary']):.3f}" if pd.notna(top_row.get("cv_primary")) else "—")
        k3.metric("Top Target & Domain", f"{format_readable_label(top_row['target'])}", delta=_pretty_module(top_row["module"]))
        k4.metric("Fair Validated Runs", f"{int(dom_df['leakage_free'].sum())}", delta=f"{len(dom_df)} total saved")

    # ── 2. Before vs. After Plain Summary ─────────────────────────────────
    st.subheader("1. Before vs. After Upgrade Summary")
    ov_imp = _build_original_vs_improved_table(records)
    if sel_mod_code is not None and not ov_imp.empty:
        ov_imp = ov_imp[ov_imp["_raw_module"] == sel_mod_code]
    if not ov_imp.empty:
        show_ov = ov_imp.drop(columns=["_raw_module"])
        st.dataframe(show_ov, width="stretch", hide_index=True)

    # ── 3. Interactive Leaderboard & Visual Comparison ────────────────────
    st.subheader("2. Interactive Model Leaderboard & Generalization Charts")
    c1, c2, c3, c4 = st.columns([1.4, 1.2, 1.0, 1.0])
    view_mode = c1.selectbox(
        "Comparison View",
        ["Best Model per Soil Property", "Original (v1) vs Latest Upgrade", "Compare Top N Models"],
        key="tab5_view_mode",
    )
    metric_label = c2.selectbox(
        "Primary Metric on Axis",
        ["Untouched Test R²", "Cross-Validation R²", "Untouched Test RMSE (Error)"],
        key="tab5_metric_pick",
    )
    metric_col = {
        "Untouched Test R²": "test_r2",
        "Cross-Validation R²": "cv_primary",
        "Untouched Test RMSE (Error)": "test_rmse",
    }[metric_label]
    max_items = c3.slider("Max Bars to Plot", 5, 20, 12, key="tab5_max_bars")
    only_clean = c4.checkbox("Hide Leaky Splits", value=True, key="tab5_clean")

    tgt_all = sorted(dom_df["target"].dropna().unique().tolist())
    sel_tgts = st.multiselect(
        "Filter Soil Properties (leave empty to include all)",
        tgt_all,
        default=[],
        format_func=format_readable_label,
        key="tab5_tgt_multi",
    )

    sub_df = dom_df.copy()
    if only_clean:
        sub_df = sub_df[sub_df["leakage_free"]]
    if sel_tgts:
        sub_df = sub_df[sub_df["target"].isin(sel_tgts)]

    reg_sub = sub_df[sub_df["task_type"] == "regression"]
    cls_sub = sub_df[sub_df["task_type"] == "classification"]
    chart_df = _select_display_rows(reg_sub, view_mode, metric_col, max_items)

    vt_bar, vt_gap, vt_tbl = st.tabs(
        ["Accuracy & Error Bars", "CV vs. Test Generalization", "Detailed Benchmark Table"]
    )
    with vt_bar:
        if chart_df.empty:
            st.info("No regression models match your current filter selection.")
        else:
            st.plotly_chart(
                plot_model_comparison_bars(
                    chart_df,
                    metric_col,
                    title=f"{sel_domain_label}: {metric_label}",
                    max_items=max_items,
                ),
                width="stretch",
            )
            if not cls_sub.empty:
                st.plotly_chart(
                    plot_model_comparison_bars(
                        cls_sub,
                        "test_accuracy",
                        title="Classification Accuracy Comparison (pH Classes)",
                        max_items=10,
                    ),
                    width="stretch",
                )
    with vt_gap:
        if chart_df.empty:
            st.info("No regression models match your current filter selection.")
        else:
            st.plotly_chart(
                plot_cv_vs_test_comparison(
                    chart_df,
                    title=f"{sel_domain_label}: Cross-Validation vs. Untouched Test R²",
                    max_items=max_items,
                ),
                width="stretch",
            )
            st.plotly_chart(
                plot_generalization_scatter(
                    reg_sub,
                    title="Cross-Validation vs. Untouched Test R² Across All Filtered Models",
                ),
                width="stretch",
            )
    with vt_tbl:
        simple_cols = [
            "module",
            "target",
            "stage",
            "model_name",
            "cv_primary",
            "test_r2",
            "test_rmse",
            "test_mae",
            "baseline_rmse",
            "n_train",
            "n_test",
            "leakage_free",
        ]
        avail = [c for c in simple_cols if c in sub_df.columns]
        pretty_tbl = sub_df[avail].copy()
        if "module" in pretty_tbl.columns:
            pretty_tbl["module"] = pretty_tbl["module"].map(_pretty_module)
        if "target" in pretty_tbl.columns:
            pretty_tbl["target"] = pretty_tbl["target"].map(format_readable_label)
        st.dataframe(pretty_tbl, width="stretch", hide_index=True)

    # ── 4. Hierarchical Interactive Run Deep-Dive ─────────────────────────
    st.subheader("3. Inspect Any Saved Model's Predictions & Errors")
    runs_with_preds = [
        r for r in records
        if r.get("prediction_file") and (sel_mod_code is None or r.get("module") == sel_mod_code)
    ]
    if runs_with_preds:
        d_tgts = sorted({str(r.get("target")) for r in runs_with_preds})
        r1, r2 = st.columns([1.0, 2.2])
        pick_tgt = r1.selectbox(
            "Select Soil Property",
            ["All"] + d_tgts,
            format_func=lambda v: "All Properties" if v == "All" else format_readable_label(v),
            key="tab5_deep_tgt",
        )
        cand_runs = [r for r in runs_with_preds if pick_tgt == "All" or r.get("target") == pick_tgt]
        cand_runs.sort(key=lambda r: float((r.get("test_metrics") or {}).get("r2") or -99.0), reverse=True)
        run_labels = {
            r["run_id"]: (
                f"{_pretty_module(r.get('module'))} | {format_readable_label(r.get('target'))} | "
                f"{format_readable_label(r.get('model_name'), 34)} (Test R² = {(r.get('test_metrics') or {}).get('r2')})"
            )
            for r in cand_runs
        }
        sel_run_id = r2.selectbox(
            "Select Saved Run",
            list(run_labels.keys()),
            format_func=lambda k: run_labels[k],
            key="tab5_run_pick",
        )
        rec = next(r for r in cand_runs if r["run_id"] == sel_run_id)
        pred_df = load_predictions_for_run(rec.get("prediction_file"))

        tm = rec.get("test_metrics") or {}
        st.caption(
            f"**Validation:** {rec.get('validation_method')}  |  **Preprocessing:** `{rec.get('preprocessing')}`"
        )
        if pred_df is not None and not pred_df.empty:
            if rec.get("task_type") == "regression":
                abs_err = np.abs(pred_df["y_pred"] - pred_df["y_true"])
                s1, s2, s3, s4 = st.columns(4)
                s1.metric("Untouched Test R²", f"{tm.get('r2', '—')}")
                s2.metric("Test RMSE", f"{tm.get('rmse', '—')}")
                s3.metric("Median Abs Error", f"{float(np.median(abs_err)):.3f}")
                s4.metric("90th Pct Abs Error", f"{float(np.percentile(abs_err, 90)):.3f}")

                p1, p2 = st.columns(2)
                p1.plotly_chart(
                    plot_actual_vs_predicted(
                        pred_df["y_true"],
                        pred_df["y_pred"],
                        title=f"{format_readable_label(rec.get('target'))}: Observed vs. Predicted",
                    ),
                    width="stretch",
                )
                p2.plotly_chart(
                    plot_residuals(
                        pred_df["y_true"],
                        pred_df["y_pred"],
                        title=f"{format_readable_label(rec.get('target'))}: Prediction Error vs. Predicted",
                    ),
                    width="stretch",
                )
                d1, d2 = st.columns(2)
                d1.plotly_chart(
                    plot_distribution_histogram(
                        pred_df["residual"],
                        title="Signed Error Distribution (Predicted - Observed)",
                        x_label="Signed Error (Predicted - Observed)",
                    ),
                    width="stretch",
                )
                d2.plotly_chart(
                    plot_prediction_error_distribution(
                        pred_df["y_true"],
                        pred_df["y_pred"],
                        title="Absolute Error Magnitude |Predicted - Observed|",
                    ),
                    width="stretch",
                )
                with st.expander("Inspect Top 10 Largest Prediction Errors for This Run"):
                    err_tbl = pred_df.assign(abs_error=np.round(abs_err, 4)).sort_values("abs_error", ascending=False).head(10)
                    st.dataframe(err_tbl, width="stretch", hide_index=True)
            else:
                cm_info = compute_classification_metrics(pred_df["y_true"], pred_df["y_pred"])
                p1, p2 = st.columns(2)
                p1.plotly_chart(
                    plot_confusion_matrix(cm_info["confusion_matrix"], cm_info["class_labels"], title="Confusion Matrix (Untouched Test)"),
                    width="stretch",
                )
                p2.plotly_chart(
                    plot_distribution_histogram(pred_df["y_pred"], title="Predicted pH Class Counts", x_label="Predicted pH Class"),
                    width="stretch",
                )

    # ── 5. Interactive Scientific Context Tabs ────────────────────────────
    st.subheader("4. Features, Light Curves & Training Diagnostics")
    tab_bio, tab_spec, tab_lc = st.tabs(
        ["Microbiome SHAP & Correlations", "Interactive Spectral Curve Preview", "Learning Curve & Full Audit Export"]
    )

    with tab_bio:
        top_k_shap = st.slider("Number of Top Genera to Show", 5, 20, 15, key="tab5_shap_k")
        c_art1, c_art2 = st.columns(2)
        with c_art1:
            shap_csv = RESULTS_TABLES / "shap_top20_genera.csv"
            if shap_csv.exists():
                shap_df = pd.read_csv(shap_csv)
                val_col = next((c for c in shap_df.columns if c not in ("genus", "feature", "taxon")), shap_df.columns[1])
                name_col = next((c for c in shap_df.columns if c in ("genus", "feature", "taxon")), shap_df.columns[0])
                st.plotly_chart(
                    plot_feature_importance(
                        shap_df,
                        x_col=val_col,
                        y_col=name_col,
                        title=f"Top {top_k_shap} Soil Microbiome Genera (SHAP Impact)",
                        top_n=top_k_shap,
                    ),
                    width="stretch",
                )
        with c_art2:
            try:
                n_corr = st.slider("Correlation Matrix Variables", 6, 14, 10, key="tab5_corr_k")
                coh = load_v1_cohort_dataframe(max_genera=15)
                corr_cols = [c for c in ["pH", "SOC", "N", "P", "K", "EC"] if c in coh.columns] + [
                    c for c in coh.select_dtypes(include="number").columns if c not in {"pH", "SOC", "N", "P", "K", "EC"}
                ]
                st.plotly_chart(
                    plot_correlation_heatmap(
                        coh[corr_cols[:n_corr]],
                        title="Soil Chemistry & Top Microbiome Taxa Correlations",
                    ),
                    width="stretch",
                )
            except Exception as exc:
                st.info(f"Correlation heatmap unavailable: {exc}")

    with tab_spec:
        try:
            spec_sample = PROJECT_ROOT / "data_ext" / "sample" / "sample_spectroscopy.csv"
            sdf = pd.read_csv(spec_sample) if spec_sample.exists() else load_ossl_visnir_dataset(stride=8, max_rows=12)
            scols, wls = detect_spectral_columns(sdf)
            if len(scols) >= 5:
                sc1, sc2 = st.columns(2)
                n_curves = sc1.slider("Number of Sample Light Curves", 3, min(15, len(sdf)), 6, key="tab5_spec_n")
                deriv_opt = sc2.selectbox(
                    "Curve Pretreatment View",
                    ["1st Derivative + SNV", "Smoothed SNV Only", "2nd Derivative + SNV"],
                    key="tab5_spec_prep",
                )
                d_ord = {"1st Derivative + SNV": 1, "Smoothed SNV Only": 0, "2nd Derivative + SNV": 2}[deriv_opt]
                X_raw = sdf[scols].dropna().head(n_curves).to_numpy(dtype=float)
                X_prep = SpectralPreprocessor(convert_to_absorbance=True, savgol_smooth=True, snv=True, derivative=d_ord).fit_transform(X_raw)
                st.plotly_chart(
                    plot_spectral_curves(wls, X_raw, X_prep, title=f"Vis-NIR Raw Reflectance vs. {deriv_opt}"),
                    width="stretch",
                )
        except Exception as exc:
            st.info(f"Spectral curve preview skipped: {exc}")

    with tab_lc:
        lc_csv = RESULTS_TABLES / "learning_curve.csv"
        if lc_csv.exists():
            lc_raw = pd.read_csv(lc_csv)
            if {"n_train_studies", "balanced_accuracy"}.issubset(lc_raw.columns):
                grp_lc = lc_raw.groupby("n_train_studies")["balanced_accuracy"].agg(["mean", "std"]).reset_index()
                lc_plot_df = pd.DataFrame(
                    {
                        "train_size": grp_lc["n_train_studies"],
                        "train_score_mean": grp_lc["mean"],
                        "val_score_mean": grp_lc["mean"],
                    }
                )
                st.plotly_chart(
                    plot_learning_curve(
                        lc_plot_df,
                        metric_label="LOSO Balanced Accuracy",
                        title="Microbiome Learning Curve (Training Studies vs. Unseen-Study Accuracy)",
                    ),
                    width="stretch",
                )
        with st.expander("Frozen v1 Statistical Evidence & Full Raw History"):
            t1, t2 = st.columns(2)
            if (RESULTS_TABLES / "permutation_test.csv").exists():
                t1.markdown("**Permutation Test (`results/tables/permutation_test.csv`)**")
                t1.dataframe(pd.read_csv(RESULTS_TABLES / "permutation_test.csv").head(10), width="stretch")
            if (RESULTS_TABLES / "permanova_results.csv").exists():
                t2.markdown("**PERMANOVA Results (`results/tables/permanova_results.csv`)**")
                t2.dataframe(pd.read_csv(RESULTS_TABLES / "permanova_results.csv").head(10), width="stretch")
            if (RESULTS_TABLES / "verdict.txt").exists():
                st.text((RESULTS_TABLES / "verdict.txt").read_text(encoding="utf-8"))

        st.download_button(
            "Download Filtered Model Comparison Table (CSV)",
            data=sub_df.to_csv(index=False).encode("utf-8"),
            file_name="soil_intelligence_model_registry.csv",
            mime="text/csv",
            key="tab5_dl_reg",
        )

    st.divider()
    st.subheader("Scientific Explanation, Validation Rules & Limitations")
    st.markdown(
        """
- **What this tab does & why it matters**: Aggregates saved training, cross-validation, untouched test, and baseline metrics strictly from `outputs/reports/model_registry.json`, `outputs/predictions/*.csv`, and read-only `results/tables/*.csv` so every displayed score is reproducible with zero hardcoded numbers.
- **Validation Methodology**: Uses domain-appropriate grouped splits—`study_id` (`GroupKFold` / `LOSO`) for Microbiome, `country` (`GroupShuffleSplit` + `GroupKFold`) for Vis-NIR/MIR Spectroscopy, and duplicate-GPS `coordinate_grouped` / `spatial_block` splitting for Punjab SHC mapping—fitting all scalers, filters, and feature selections strictly inside training folds.
- **Limitations**: Cross-domain comparisons depend on target variance, sample counts, and split definitions; use the `Hide Leaky Splits` toggle and `CV vs. Untouched Test` chart to inspect potential generalization gaps before interpreting model R².
"""
    )
