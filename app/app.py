"""Streamlit dashboard for Soil Microbiome -> Soil pH Class & Soil Profile Prototype.

Research prototype trained on 5 Indian agricultural studies.
All research metrics and figures are read dynamically from saved files (P9).
NOT a validated farm decision tool.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGS_DIR = RESULTS_DIR / "figures"
DATA_DIR = PROJECT_ROOT / "data" / "processed"

st.set_page_config(
    page_title="Soil Microbiome & Soil Health Research Dashboard",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Cached file readers (P9 — read all figures/metrics dynamically from files)
# ---------------------------------------------------------------------------
@st.cache_data(ttl=600)
def read_model_comparison() -> pd.DataFrame:
    return pd.read_csv(TABLES_DIR / "model_comparison.csv")


@st.cache_data(ttl=600)
def read_per_study_performance() -> pd.DataFrame:
    return pd.read_csv(TABLES_DIR / "per_study_performance.csv")


@st.cache_data(ttl=600)
def read_verdict() -> list[str]:
    return (TABLES_DIR / "verdict.txt").read_text(encoding="utf-8").strip().splitlines()


@st.cache_data(ttl=600)
def read_permutation_test() -> pd.DataFrame:
    return pd.read_csv(TABLES_DIR / "permutation_test.csv")


@st.cache_data(ttl=600)
def read_permanova() -> pd.DataFrame:
    return pd.read_csv(TABLES_DIR / "permanova_results.csv")


@st.cache_data(ttl=600)
def read_shap_top20() -> pd.DataFrame:
    return pd.read_csv(TABLES_DIR / "shap_top20_genera.csv")


@st.cache_data(ttl=600)
def read_pooled_regression() -> pd.DataFrame:
    return pd.read_csv(TABLES_DIR / "pooled_regression_metrics.csv")


@st.cache_data(ttl=600)
def read_learning_curve() -> pd.DataFrame:
    return pd.read_csv(TABLES_DIR / "learning_curve.csv")


@st.cache_data(ttl=600)
def read_sensitivity_clr() -> pd.DataFrame:
    return pd.read_csv(TABLES_DIR / "sensitivity_centered_clr_setC.csv")


@st.cache_data(ttl=600)
def read_metadata_summary() -> dict:
    meta = pd.read_csv(DATA_DIR / "metadata.csv")
    study_locs = []
    for sid, grp in meta.groupby("study_id"):
        crops = ", ".join(sorted(grp["crop"].dropna().astype(str).unique()))
        loc = ", ".join(sorted(grp["state"].dropna().astype(str).unique())) if "state" in grp.columns else "India"
        study_locs.append(f"{sid} ({loc}; {crops}; n={len(grp)})")
    return {
        "n_samples": int(len(meta)),
        "n_studies": int(meta["study_id"].nunique()),
        "study_labels": study_locs,
        "ph_min": float(meta["pH"].min()),
        "ph_max": float(meta["pH"].max()),
    }


@st.cache_data(ttl=600)
def read_model_meta() -> dict:
    return json.loads((MODELS_DIR / "model_meta.json").read_text(encoding="utf-8"))


@st.cache_data(ttl=600)
def read_ph_cutoffs() -> dict:
    return json.loads((MODELS_DIR / "ph_cutoffs.json").read_text(encoding="utf-8"))


@st.cache_data(ttl=600)
def build_demo_dataframes() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (in_distribution_cohort_df, ood_synthetic_df) for 1-click Tab 2 demos."""
    mmeta = read_model_meta()
    train_genera = list(mmeta["training_genera"])
    counts = pd.read_csv(DATA_DIR / "genus_counts.csv", index_col=0)
    # Pick 2 real cohort samples for sanity demo (disclosed clearly as training-cohort samples)
    in_dist = counts.loc[counts.sum(axis=1) >= 5000, train_genera].iloc[:2].copy()
    in_dist.index = [f"cohort_sanity_{idx}" for idx in in_dist.index]

    # Synthetic extreme-skew OOD sample to demonstrate red OOD distance warning
    ood_vals = np.zeros((1, len(train_genera)), dtype=int)
    ood_vals[0, ::3] = 25000
    ood_df = pd.DataFrame(ood_vals, index=["synthetic_ood_extreme"], columns=train_genera)
    return in_dist, ood_df


def render_banner() -> None:
    meta_info = read_metadata_summary()
    studies_str = "; ".join(meta_info["study_labels"])
    st.markdown(
        "<h1 style='text-align: center; color: #1b5e20; margin-bottom: 0.25rem;'>"
        "Soil Microbiome & Soil Profile Research Dashboard</h1>",
        unsafe_allow_html=True,
    )
    st.warning(
        f"**Research Prototype Only — NOT a Validated Farm Decision Tool.** "
        f"Microbiome model trained on {meta_info['n_studies']} studies (n={meta_info['n_samples']}, "
        f"soil pH range {meta_info['ph_min']:.2f}–{meta_info['ph_max']:.2f}): {studies_str}. "
        f"Not validated for Punjab field deployment. Confirm decisions with a soil-testing laboratory and local agricultural experts."
    )


# ---------------------------------------------------------------------------
# Tab 1: Results & Visuals
# ---------------------------------------------------------------------------
def tab1_results() -> None:
    st.header("Tab 1: Research Results & Visuals")

    mc = read_model_comparison()
    cls_df = mc[mc["task"] == "classification"].copy()
    per_study_df = read_per_study_performance()
    perm = read_permutation_test()
    pp = read_permanova()
    shap_df = read_shap_top20()
    reg_df = read_pooled_regression()
    sens_df = read_sensitivity_clr()
    verdict_lines = read_verdict()
    mmeta = read_model_meta()
    ph_c = read_ph_cutoffs()

    rf_b = cls_df[(cls_df["feature_set"] == "B") & (cls_df["model"] == "RandomForest")].iloc[0]
    best_a = cls_df[cls_df["feature_set"] == "A"].sort_values("balanced_accuracy_mean", ascending=False).iloc[0]
    dummy_cls = cls_df[cls_df["feature_set"] == "Baseline"].iloc[0]
    perm_p = float(perm["p_value"].iloc[0])
    n_perm = int(len(perm))

    study_row = pp[pp["factor"] == "study_id"].iloc[0]
    ph_row = pp[pp["factor"] == "pH_class"].iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Best Microbiome (Set B + RF)",
        f"{rf_b['balanced_accuracy_mean']:.3f} ± {rf_b['balanced_accuracy_std']:.3f}",
        f"vs Dummy ({dummy_cls['balanced_accuracy_mean']:.3f})",
    )
    c2.metric(
        f"Best Env/Location Baseline (Set A + {best_a['model']})",
        f"{best_a['balanced_accuracy_mean']:.3f} ± {best_a['balanced_accuracy_std']:.3f}",
        f"Diff (B - A): {rf_b['balanced_accuracy_mean'] - best_a['balanced_accuracy_mean']:+.3f}",
    )
    c3.metric(
        f"Permutation Test ({n_perm} shuffles)",
        f"p = {perm_p:.4f}",
        "Significant (alpha=0.05)" if perm_p < 0.05 else "Not sig. at alpha=0.05",
    )
    c4.metric(
        "Study Batch Effect (PERMANOVA)",
        f"R² = {study_row['R2']:.4f}",
        f"vs pH_class R² = {ph_row['R2']:.4f}",
    )

    st.subheader("Key Honest Findings")
    st.markdown(
        f"1. **Strong study batch effect:** PERMANOVA on Aitchison distances shows `study_id` explains "
        f"**R² = {study_row['R2']:.4f}** (pseudo-F = {study_row['pseudo_F']:.2f}, p = {study_row['p_value']:.3f}), "
        f"whereas `pH_class` explains **R² = {ph_row['R2']:.4f}** (p = {ph_row['p_value']:.3f}).\n"
        f"2. **Microbiome vs baseline (5-study LOSO):** Set B + RandomForest reached balanced accuracy "
        f"**{rf_b['balanced_accuracy_mean']:.3f} ± {rf_b['balanced_accuracy_std']:.3f}** "
        f"(Macro-F1 = {rf_b['macro_f1_mean']:.3f}, ROC-AUC = {rf_b['roc_auc_ovr_mean']:.3f}), "
        f"which outperformed Dummy ({dummy_cls['balanced_accuracy_mean']:.3f}) but did **not** beat "
        f"Set A ({best_a['model']}: **{best_a['balanced_accuracy_mean']:.3f} ± {best_a['balanced_accuracy_std']:.3f}**).\n"
        f"3. **Permutation check:** Across {n_perm} within-study label shuffles, p = **{perm_p:.4f}** "
        f"({'below' if perm_p < 0.05 else 'above'} alpha = 0.05).\n"
        f"4. **Target is soil pH class, NOT broad soil health:** SOC qualified in only 2 studies, so pooled "
        f"regression failed (negative pooled R² across all models) and classification predicts relative pH tertiles."
    )

    with st.expander("Saved Verdict File (results/tables/verdict.txt)", expanded=False):
        st.code("\n".join(verdict_lines), language="text")

    st.markdown("---")
    st.subheader("Interactive Model Visuals")

    vis1, vis2 = st.columns(2)
    with vis1:
        cls_df["Label"] = "Set " + cls_df["feature_set"] + " | " + cls_df["model"]
        fig_comp = px.bar(
            cls_df,
            x="Label",
            y="balanced_accuracy_mean",
            error_y="balanced_accuracy_std",
            color="feature_set",
            title="LOSO Balanced Accuracy by Feature Set & Model",
            labels={"balanced_accuracy_mean": "Mean Balanced Accuracy", "Label": "Model"},
        )
        fig_comp.update_layout(xaxis_tickangle=-35, height=420)
        st.plotly_chart(fig_comp, width="stretch")

    with vis2:
        fig_perm = px.histogram(
            perm,
            x="perm_score",
            nbins=25,
            title=f"Permutation Null Distribution (Set B + RF, p = {perm_p:.4f})",
            labels={"perm_score": "Null Balanced Accuracy"},
        )
        fig_perm.add_vline(
            x=float(perm["observed_score"].iloc[0]),
            line_dash="dash",
            line_color="red",
            annotation_text=f"Observed ({float(perm['observed_score'].iloc[0]):.3f})",
        )
        fig_perm.update_layout(height=420)
        st.plotly_chart(fig_perm, width="stretch")

    vis3, vis4 = st.columns(2)
    with vis3:
        fig_perm_r2 = px.bar(
            pp,
            x="factor",
            y="R2",
            color="factor",
            text=pp["R2"].map(lambda x: f"{x:.4f}"),
            title="PERMANOVA Variance Explained (Aitchison Distance)",
            labels={"R2": "Variance Explained (R²)", "factor": "Factor"},
        )
        fig_perm_r2.update_layout(height=400, showlegend=False)
        st.plotly_chart(fig_perm_r2, width="stretch")

    with vis4:
        shap_sorted = shap_df.sort_values("mean_abs_shap", ascending=True)
        fig_shap = px.bar(
            shap_sorted,
            x="mean_abs_shap",
            y="genus",
            color="direction",
            orientation="h",
            title="Top 20 Genera by Mean |SHAP| (Interpretability Table)",
            labels={"mean_abs_shap": "Mean |SHAP|", "genus": "Genus"},
        )
        fig_shap.update_layout(height=460)
        st.plotly_chart(fig_shap, width="stretch")

    st.markdown("---")
    st.subheader("Crop Microbiome Comparison Explorer")
    crop_row = pp[pp["factor"] == "crop"].iloc[0]
    from src_ext.crop_microbiome import compute_crop_microbiome_summary

    crop_summary_df, crop_long_df = compute_crop_microbiome_summary(top_n=12)
    st.caption(
        f"PERMANOVA shows `crop` accounts for R² = {crop_row['R2']:.4f} (p = {crop_row['p_value']:.3f}) "
        f"of Aitchison community variance — partially confounded with `study_id` (R² = {study_row['R2']:.4f}) "
        "because different studies sampled different crops."
    )
    c_left, c_right = st.columns([2, 1])
    with c_left:
        fig_crop_mb = px.bar(
            crop_long_df,
            x="genus",
            y="mean_rel_abundance_pct",
            color="crop",
            barmode="group",
            title="Mean Relative Abundance (%) of Top 12 Genera by Crop Cohort (n >= 10 samples)",
            labels={"mean_rel_abundance_pct": "Mean Relative Abundance (%)", "genus": "Genus"},
        )
        fig_crop_mb.update_layout(xaxis_tickangle=-35, height=420)
        st.plotly_chart(fig_crop_mb, width="stretch")
    with c_right:
        st.dataframe(crop_summary_df.round(2), width="stretch")

    st.markdown("---")
    st.subheader("Publication Figures Gallery (results/figures/)")
    figure_specs = [
        ("performance_comparison.png", "LOSO Classification & Regression Performance Comparison"),
        ("pcoa_aitchison_batch_check.png", "PCoA on Aitchison Distance — Study Batch Effect vs Soil pH"),
        ("performance_permutation_test.png", "Within-Study Label Permutation Test (Set B + RandomForest)"),
        ("performance_learning_curve.png", "LOSO Learning Curve (1 to 4 Training Studies)"),
        ("shap_summary_top20.png", "SHAP Top 20 Genera Feature Importance"),
        ("alpha_diversity_by_study.png", "Alpha Diversity (Shannon & Observed Features) by Study"),
        ("rarefaction_curves.png", "Sequencing Rarefaction Curves Across Studies"),
    ]
    gcols = st.columns(2)
    for idx, (fname, caption) in enumerate(figure_specs):
        fpath = FIGS_DIR / fname
        if fpath.exists():
            with gcols[idx % 2]:
                st.image(str(fpath), caption=f"{fname} — {caption}", width="stretch")

    st.markdown("---")
    st.subheader("Saved Result Tables & Model Card")
    t1, t2, t3, t4, t5 = st.tabs(
        ["Model Comparison", "Per-Study LOSO", "Pooled Regression", "CLR Sensitivity", "Model Card"]
    )
    with t1:
        st.dataframe(mc, width="stretch")
    with t2:
        st.dataframe(per_study_df, width="stretch")
    with t3:
        st.dataframe(reg_df, width="stretch")
    with t4:
        st.dataframe(sens_df, width="stretch")
    with t5:
        st.write(f"- **Model:** {mmeta.get('model_type', '?')} — Feature Set {mmeta.get('feature_set', '?')}")
        st.write(
            f"- **Target:** {mmeta.get('target', '?')} (pooled pH tertiles: Low ≤ {ph_c.get('low_max', 0):.4f}, "
            f"Medium {ph_c.get('low_max', 0):.4f} < pH ≤ {ph_c.get('high_min', 0):.4f}, High > {ph_c.get('high_min', 0):.4f})"
        )
        st.write(f"- **Training Studies ({mmeta.get('n_studies', '?')}):** {', '.join(mmeta.get('studies', []))}")
        st.write(f"- **Samples / Filtered Genera:** {mmeta.get('n_samples', '?')} samples / {mmeta.get('n_genera', '?')} genera")
        st.write(
            f"- **LOSO Balanced Accuracy:** {mmeta.get('loso_balanced_accuracy_mean', 0):.4f} ± "
            f"{mmeta.get('loso_balanced_accuracy_std', 0):.4f}"
        )
        st.write(f"- **Permutation p-value:** {mmeta.get('permutation_p_value', 0):.4f}")
        st.write(f"- **OOD Threshold (90th pct cross-study NN Aitchison distance):** {mmeta.get('ood_threshold_90', 0):.2f}")
        st.write(f"- **Disclosure:** {mmeta.get('target_definition', '')}")


# ---------------------------------------------------------------------------
# Tab 2: Microbiome -> pH class
# ---------------------------------------------------------------------------
def _render_prediction_output(df_counts: pd.DataFrame, source_label: str) -> None:
    from src_ext.microbiome_predict import predict_ph_class

    result = predict_ph_class(df_counts)
    st.success(f"Prediction complete ({source_label}; Set B + RandomForest).")

    pred_rows = []
    for pred in result.predictions:
        pred_rows.append(
            {
                "sample_id": pred.sample_id,
                "predicted_pH_class": pred.predicted_class,
                "pH_range": pred.ph_class_range,
                "total_reads": int(pred.total_reads),
                "training_genera_present": f"{pred.training_genera_presence_frac:.1%}",
                "reads_not_used": f"{pred.reads_not_used_frac:.1%}",
                "ood_distance": round(pred.ood_distance, 2),
                "ood_flag": pred.ood_flag,
                **{f"prob_{k}": round(v, 4) for k, v in pred.class_probabilities.items()},
            }
        )
    pred_df = pd.DataFrame(pred_rows)
    st.dataframe(pred_df, width="stretch")

    v1, v2 = st.columns(2)
    with v1:
        prob_records = [
            {"sample_id": str(pred.sample_id), "pH_class": cls_name, "probability": prob_val}
            for pred in result.predictions
            for cls_name, prob_val in pred.class_probabilities.items()
        ]
        fig_probs = px.bar(
            pd.DataFrame(prob_records),
            x="sample_id",
            y="probability",
            color="pH_class",
            barmode="group",
            title="Predicted Soil pH Class Probabilities",
        )
        fig_probs.update_layout(height=360)
        st.plotly_chart(fig_probs, width="stretch")

    with v2:
        ood_records = [
            {"sample_id": str(pred.sample_id), "aitchison_distance": pred.ood_distance, "ood": pred.ood_flag}
            for pred in result.predictions
        ]
        fig_ood = px.bar(
            pd.DataFrame(ood_records),
            x="sample_id",
            y="aitchison_distance",
            color="ood",
            title="Nearest-Neighbor Aitchison Distance vs OOD Threshold",
        )
        fig_ood.add_hline(
            y=float(result.model_info["ood_threshold_90"]),
            line_dash="dash",
            line_color="red",
            annotation_text=f"90th-pct OOD Threshold ({result.model_info['ood_threshold_90']:.2f})",
        )
        fig_ood.update_layout(height=360)
        st.plotly_chart(fig_ood, width="stretch")

    for pred in result.predictions:
        if pred.ood_flag:
            st.error(
                f"⚠ Sample `{pred.sample_id}` is OUT OF DISTRIBUTION: Aitchison distance "
                f"{pred.ood_distance:.2f} > 90th-pct threshold {pred.ood_threshold:.2f}."
            )

    for w in result.warnings:
        st.warning(w)

    # Highlight Top-20 SHAP biomarker genera present in the uploaded sample(s)
    shap_top = read_shap_top20()
    top_genera = [g for g in shap_top["genus"].tolist() if g in df_counts.columns]
    if top_genera:
        with st.expander("Top SHAP Biomarker Genera Observed in Sample(s)", expanded=False):
            rel = df_counts[top_genera].div(df_counts.sum(axis=1), axis=0) * 100.0
            rel_long = rel.T.reset_index().rename(columns={"index": "genus"})
            merged = shap_top[["genus", "direction", "top20_fold_stability"]].merge(rel_long, on="genus", how="inner")
            st.dataframe(merged, width="stretch")

    st.download_button(
        "Download predictions as CSV",
        data=pred_df.to_csv(index=False).encode("utf-8"),
        file_name="ph_class_predictions.csv",
        mime="text/csv",
    )


def tab2_microbiome_predict() -> None:
    st.header("Tab 2: Microbiome → Soil pH Class Prediction")
    mmeta = read_model_meta()
    ph_c = read_ph_cutoffs()
    ood_thr = float(mmeta["ood_threshold_90"])
    low_max = float(ph_c["low_max"])
    high_min = float(ph_c["high_min"])

    st.write(
        "Upload a genus-count CSV file (rows = samples, columns = bacterial genera, "
        "values = raw non-negative read counts, first column = sample ID). "
        "Minimum 5,000 reads/sample and ≥30% overlap with the model's training genera."
    )

    in_dist_df, ood_demo_df = build_demo_dataframes()

    d1, d2, d3 = st.columns(3)
    with d1:
        st.download_button(
            "Download valid 288-genera CSV template",
            data=in_dist_df.iloc[:1].to_csv().encode("utf-8"),
            file_name="valid_genus_counts_template.csv",
            mime="text/csv",
            key="download_template",
        )
    with d2:
        run_sanity_demo = st.button("Load Cohort Sanity Demo (2 samples)", key="btn_sanity_demo")
    with d3:
        run_ood_demo = st.button("Load OOD Extreme Demo (tests red alert)", key="btn_ood_demo")

    if run_sanity_demo:
        st.session_state["tab2_demo_mode"] = "sanity"
    elif run_ood_demo:
        st.session_state["tab2_demo_mode"] = "ood"

    uploaded_file = st.file_uploader("Upload genus-count CSV", type="csv")
    if uploaded_file is not None:
        try:
            df_counts = pd.read_csv(uploaded_file, index_col=0)
            _render_prediction_output(df_counts, f"Uploaded file: {uploaded_file.name}")
        except ValueError as e:
            st.error(f"Input validation error: {e}")
        except Exception as e:
            st.error(f"Unexpected error: {e}")
    elif st.session_state.get("tab2_demo_mode") == "sanity":
        st.info("Showing training-cohort sanity demo samples (NOT held-out validation performance).")
        _render_prediction_output(in_dist_df, "Cohort Sanity Demo")
    elif st.session_state.get("tab2_demo_mode") == "ood":
        st.info("Showing synthetic extreme-dominance sample to demonstrate Out-of-Distribution detection.")
        _render_prediction_output(ood_demo_df, "Synthetic OOD Demo")

    st.markdown("---")
    st.subheader("How to interpret predictions & limitations")
    st.markdown(
        f"- **Relative tertile classes:** `Low` (≤ {low_max:.4f}), `Medium` ({low_max:.4f} < pH ≤ {high_min:.4f}), "
        f"`High` (> {high_min:.4f}) derived across pooled training samples.\n"
        f"- **Out-of-Distribution (OOD) flag:** Nearest-training-sample Aitchison distance > **{ood_thr:.2f}** triggers a red warning.\n"
        f"- **How to obtain a genus CSV:** Soil sample → DNA extraction → 16S rRNA amplicon sequencing → "
        f"`cutadapt` primer removal + `DADA2` ASV denoising + `SILVA 138.1` taxonomy → genus table.\n"
        f"- **Primer & region caution:** Trained exclusively on 16S V3 / V3–V4 data across {mmeta['n_studies']} studies; "
        f"LOSO balanced accuracy = {mmeta['loso_balanced_accuracy_mean']:.3f} (permutation p = {mmeta['permutation_p_value']:.4f})."
    )
    st.error(
        "⚠ Do NOT use this output to represent broad soil health or to make fertilizer, irrigation, or crop decisions. "
        "Confirm soil pH directly in a laboratory."
    )


# ---------------------------------------------------------------------------
# Tab 3: Soil profile & crop suitability
# ---------------------------------------------------------------------------
def _init_soil_state() -> None:
    defaults = {
        "soil_ph": 7.2,
        "soil_ec": 0.5,
        "soil_oc": 0.6,
        "soil_n": 320.0,
        "soil_p": 18.0,
        "soil_k": 210.0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _render_crop_suitability_matrix(crop_result, title_prefix: str = "") -> None:
    """Render 7-crop x parameter suitability heatmap and seasonal summary table."""
    score_map = {
        "within optimal": 2,
        "within tolerable": 1,
        "outside range": -1,
        "unknown (no range)": 0,
        "unknown (no tolerable range)": 0,
    }
    label_map = {
        "within optimal": "Optimal",
        "within tolerable": "Tolerable",
        "outside range": "Limiting",
        "unknown (no range)": "Unknown",
        "unknown (no tolerable range)": "Unknown",
    }

    crops_y = [f"{cv.crop.title()} ({cv.season})" if cv.season else cv.crop.title() for cv in crop_result.crop_verdicts]
    params_x = [a.parameter for a in crop_result.crop_verdicts[0].assessments]
    z_vals = []
    text_vals = []
    for cv in crop_result.crop_verdicts:
        z_row = []
        t_row = []
        for a in cv.assessments:
            z_row.append(score_map.get(a.assessment, 0))
            val_str = f" ({a.value})" if a.value is not None and not a.assessment.startswith("unknown") else ""
            t_row.append(label_map.get(a.assessment, "Unknown") + val_str)
        z_vals.append(z_row)
        text_vals.append(t_row)

    fig_hm = go.Figure(
        data=go.Heatmap(
            z=z_vals,
            x=params_x,
            y=crops_y,
            text=text_vals,
            texttemplate="%{text}",
            colorscale=[
                [0.0, "#dc2626"],   # -1: Limiting
                [0.33, "#cbd5e1"],  #  0: Unknown
                [0.66, "#f59e0b"],  #  1: Tolerable
                [1.0, "#2e7d32"],   #  2: Optimal
            ],
            zmin=-1,
            zmax=2,
            showscale=False,
        )
    )
    fig_hm.update_layout(
        title=f"{title_prefix}7-Crop × Soil & Climate Suitability Heatmap (Green=Optimal, Amber=Tolerable, Red=Limiting, Gray=Unknown)",
        height=370,
        margin=dict(t=50, b=30, l=20, r=20),
    )
    st.plotly_chart(fig_hm, width="stretch")

    summary_rows = [
        {
            "Season": cv.season or "—",
            "Crop": cv.crop.title(),
            "Verdict": cv.verdict,
            "Verified Fit Score": f"{cv.suitability_score:.1f}%" if cv.suitability_score is not None else "—",
            "Limiting Parameters": ", ".join(cv.limiting_parameters) if cv.limiting_parameters else "—",
            "Management / Gap Notes": "; ".join(cv.management_notes) if cv.management_notes else "All verified checks within optimal",
        }
        for cv in sorted(crop_result.crop_verdicts, key=lambda x: (x.suitability_score or -1), reverse=True)
    ]
    st.dataframe(pd.DataFrame(summary_rows), width="stretch")


def tab3_soil_crops() -> None:
    st.header("Tab 3: Rule-Based Soil Profile & Crop Suitability")
    st.info(
        "Rule-based lookup from verified official guidelines (Soil Health Card / ICAR-IISS & FAO EcoCrop / FAO Annex 1) "
        "— NOT a machine-learning prediction."
    )
    _init_soil_state()

    with st.expander("Quick Import: Paste Soil Health Card Text or CSV Snippet", expanded=False):
        shc_sample = "pH: 7.4\nEC: 0.48\nOC: 0.64%\nN: 315\nP: 19\nK: 225"
        pasted = st.text_area("Paste soil-test text or 2-line CSV", value=shc_sample, height=100)
        if st.button("Parse & Fill Form Fields", key="btn_parse_shc"):
            from src_ext.shc_parser import parse_shc_text

            parsed = parse_shc_text(pasted)
            if not parsed:
                st.warning("No recognizable soil parameters found in pasted text.")
            else:
                key_map = {
                    "ph": "soil_ph",
                    "ec": "soil_ec",
                    "organic_carbon": "soil_oc",
                    "nitrogen": "soil_n",
                    "phosphorus": "soil_p",
                    "potassium": "soil_k",
                }
                for src_k, val in parsed.items():
                    st.session_state[key_map[src_k]] = float(val)
                st.success(f"Imported fields: {', '.join(f'{k}={v}' for k, v in parsed.items())}")

    col1, col2 = st.columns(2)
    with col1:
        ph_in = st.number_input("Soil pH (1:2 extract)", min_value=3.0, max_value=11.0, step=0.1, key="soil_ph")
        ec_in = st.number_input("Electrical Conductivity (dS/m)", min_value=0.0, max_value=50.0, step=0.1, key="soil_ec")
        org_c = st.number_input("Organic Carbon (%)", min_value=0.0, max_value=10.0, step=0.05, key="soil_oc")
    with col2:
        n_in = st.number_input("Available Nitrogen (kg/ha)", min_value=0.0, max_value=2000.0, step=10.0, key="soil_n")
        p_in = st.number_input("Available Phosphorus (kg/ha)", min_value=0.0, max_value=500.0, step=1.0, key="soil_p")
        k_in = st.number_input("Available Potassium (kg/ha)", min_value=0.0, max_value=1500.0, step=5.0, key="soil_k")

    st.markdown("**Climate (NASA POWER 1981–2020 climatological average or manual fallback)**")
    ccol1, ccol2, ccol3, ccol4 = st.columns(4)
    with ccol1:
        lat = st.number_input("Latitude", value=30.9, min_value=-90.0, max_value=90.0, step=0.1)
    with ccol2:
        lon = st.number_input("Longitude", value=75.8, min_value=-180.0, max_value=180.0, step=0.1)
    with ccol3:
        manual_rain = st.number_input("Manual Rainfall (mm/yr, 0 = use NASA if fetched)", value=750.0, min_value=0.0, max_value=5000.0, step=25.0)
    with ccol4:
        manual_temp = st.number_input("Manual Mean Temp (°C, 0 = use NASA if fetched)", value=23.5, min_value=0.0, max_value=50.0, step=0.5)

    use_nasa = st.checkbox("Fetch NASA POWER climatology when assessing", value=False)
    ph_class_input = st.selectbox(
        "Optional microbiome-predicted pH class (measured pH takes priority if provided)",
        options=["None", "Low", "Medium", "High"],
    )

    if st.button("Assess soil profile and crop suitability", key="btn_assess_soil"):
        from src_ext.climate import fetch_climate
        from src_ext.crops import assess_crops
        from src_ext.soil_profile import assess_soil_profile

        rain_val = manual_rain if manual_rain > 0 else None
        temp_val = manual_temp if manual_temp > 0 else None

        if use_nasa:
            clim = fetch_climate(lat, lon)
            if "error" in clim:
                st.warning(f"NASA POWER lookup unavailable ({clim['error']}). Using manual climate values if supplied.")
            else:
                rain_val = clim.get("annual_rainfall_mm") or rain_val
                temp_val = clim.get("mean_temperature_c") or temp_val
                st.info(
                    f"Climate ({clim['period']}, {clim['source']}): "
                    f"Rainfall ≈ {clim.get('annual_rainfall_mm')} mm/yr, "
                    f"Mean Temp ≈ {clim.get('mean_temperature_c')} °C. {clim['disclaimer']}"
                )

        soil_result = assess_soil_profile(
            ph=ph_in,
            ec=ec_in,
            organic_carbon=org_c,
            nitrogen=n_in,
            phosphorus=p_in,
            potassium=k_in,
        )
        predicted_ph_class = ph_class_input if ph_class_input != "None" else None
        crop_result = assess_crops(
            ph=ph_in,
            ec=ec_in,
            organic_carbon=org_c,
            nitrogen=n_in,
            phosphorus=p_in,
            potassium=k_in,
            annual_rainfall=rain_val,
            temperature=temp_val,
            predicted_ph_class=predicted_ph_class,
            ph_cutoffs=read_ph_cutoffs(),
        )

        st.subheader("Soil Quality Assessment")
        rating_rows = [
            {
                "Parameter": pname,
                "Value": rating.value,
                "Unit": rating.unit,
                "Rating": rating.rating_class or "no rating available",
                "Score (0-100)": rating.score,
                "Source Status": rating.status,
                "Guidance": rating.guidance or "—",
            }
            for pname, rating in soil_result.ratings.items()
        ]
        st.dataframe(pd.DataFrame(rating_rows), width="stretch")

        if soil_result.sqi_score is not None:
            fig_sqi = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=soil_result.sqi_score,
                    title={"text": f"Rule-Based SQI ({soil_result.sqi_category})"},
                    gauge={"axis": {"range": [0, 100]}},
                )
            )
            fig_sqi.update_layout(height=280)
            st.plotly_chart(fig_sqi, width="stretch")
        else:
            st.warning(f"SQI omitted: fewer than 3 verified parameters rated ({len(soil_result.parameters_used)} rated).")
        st.caption(soil_result.banner)

        if soil_result.unverified_parameters:
            st.warning(
                "Parameters lacking verified thresholds ('TO VERIFY'): "
                f"{', '.join(soil_result.unverified_parameters.keys())}."
            )

        st.subheader("Crop Suitability & Seasonal Rotation (FAO EcoCrop + FAO Annex 1)")
        if crop_result.ph_note:
            st.info(crop_result.ph_note)
        st.write(f"**Crop thresholds source status:** {crop_result.source_status}")
        _render_crop_suitability_matrix(crop_result)

        for cv in crop_result.crop_verdicts:
            with st.expander(f"{cv.crop.title()} ({cv.season}): {cv.verdict} ({cv.n_assessed} verified params)"):
                for a in cv.assessments:
                    if a.assessment.startswith("unknown"):
                        st.write(f"- `{a.parameter}` ({a.unit}): **{a.assessment}**")
                    else:
                        st.write(
                            f"- `{a.parameter}` ({a.unit}): **{a.assessment}** "
                            f"(value={a.value}, optimal={a.optimal}, tolerable=[{a.tolerable_lo}, {a.tolerable_hi}])"
                        )

        st.caption(crop_result.banner)

    st.markdown("---")
    with st.expander("What-If Soil Reclamation Simulator (Live pH & Salinity Sensitivity)", expanded=False):
        from src_ext.crops import assess_crops

        w1, w2 = st.columns(2)
        with w1:
            sim_ph = st.slider("Simulated Soil pH", min_value=4.0, max_value=10.0, value=float(ph_in), step=0.1, key="sim_ph")
        with w2:
            sim_ec = st.slider("Simulated EC Salinity (dS/m)", min_value=0.0, max_value=10.0, value=min(float(ec_in), 10.0), step=0.2, key="sim_ec")
        sim_res = assess_crops(
            ph=sim_ph,
            ec=sim_ec,
            annual_rainfall=manual_rain if manual_rain > 0 else None,
            temperature=manual_temp if manual_temp > 0 else None,
        )
        _render_crop_suitability_matrix(sim_res, title_prefix="What-If Simulation: ")


def main() -> None:
    render_banner()
    tab1, tab2, tab3 = st.tabs(["Results & Visuals", "Microbiome → pH class", "Soil profile & crop suitability"])
    with tab1:
        tab1_results()
    with tab2:
        tab2_microbiome_predict()
    with tab3:
        tab3_soil_crops()


if __name__ == "__main__":
    main()
