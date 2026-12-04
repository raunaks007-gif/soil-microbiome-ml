"""Tab 3: Punjab Soil ML Mapping — Streamlit UI Module.

Workflow:
UPLOAD DATA -> PREVIEW -> VALIDATE -> CONFIGURE -> RUN MODEL -> RESULTS -> DOWNLOAD -> SCIENTIFIC EXPLANATION
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src_ext.data_validation import validate_dataframe
from src_ext.geospatial_pipeline import (
    SPATIAL_MODELS,
    detect_geo_columns,
    load_geospatial_input,
    load_punjab_shc_dataset,
    train_and_evaluate_spatial,
)
from src_ext.model_evaluation import save_prediction_artifacts
from src_ext.model_registry import upsert_registry_entry
from src_ext.punjab_spatial import get_punjab_meta
from src_ext.visualization import (
    plot_actual_vs_predicted,
    plot_residuals,
    plot_spatial_soil_map,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_MAP_PATH = PROJECT_ROOT / "data_ext" / "sample" / "sample_punjab_mapping.csv"


def render_punjab_mapping_tab() -> None:
    st.header("Tab 3 · Punjab Soil ML Mapping")
    st.caption(
        "Map soil test values across Punjab locations and honestly test how well the map predicts "
        "soil properties at brand-new farms without cheating from duplicate GPS points."
    )
    o1, o2 = st.columns(2)
    with o1:
        st.info(
            "**Objective:** Map spatial soil fertility patterns across all 10 Punjab Soil Health Card properties "
            "(`pH`, `EC`, `OC`, `P`, `K`, `S`, `Zn`, `Fe`, `Mn`, `Cu`) in Ajnala block (`1,410` cards / `740` unique GPS locations) "
            "and highlight sparse gaps needing targeted wet-lab sampling."
        )
    with o2:
        st.info(
            "**Research Gap:** Random cross-validation splits duplicate village GPS pins across train and test, creating false inflation. "
            "Using strict coordinate-grouped and spatial-block splits, multi-angle paleochannel features, and Kriging distance shrinkage, "
            "this module benchmarks true spatial accuracy honestly against each property's `<300 m` variogram nugget ceiling."
        )

    # ── 1. UPLOAD DATA ────────────────────────────────────────────────────
    st.subheader("1. Upload Data")
    src = st.radio(
        "Choose a Map Dataset",
        [
            "Built-in Punjab Ajnala Soil Cards (1,410 cards / 750 GPS spots)",
            "Upload My Own Map File (CSV, GeoJSON, or Zipped Shapefile)",
            "Ready-Made Sample Map File",
        ],
        horizontal=True,
        key="map_source",
    )

    df: pd.DataFrame | None = None
    dataset_name = ""
    if src == "Built-in Punjab Ajnala Soil Cards (1,410 cards / 750 GPS spots)":
        df = load_punjab_shc_dataset()
        dataset_name = "Punjab Ajnala Soil Cards (1,410)"
    elif src == "Upload My Own Map File (CSV, GeoJSON, or Zipped Shapefile)":
        up = st.file_uploader(
            "Upload your map file (.csv, .geojson, .json, or Shapefile .zip)",
            type=["csv", "geojson", "json", "zip"],
            key="map_upload",
        )
        if up is not None:
            try:
                df = load_geospatial_input(up, filename=up.name)
                dataset_name = up.name
            except Exception as exc:
                st.error(f"Could not read that map file: {exc}")
                df = None
    else:
        if SAMPLE_MAP_PATH.exists():
            df = pd.read_csv(SAMPLE_MAP_PATH)
            dataset_name = SAMPLE_MAP_PATH.name

    if df is None:
        st.info("Please choose the built-in Punjab dataset or upload a map file above.")
        _render_scientific_explanation()
        return

    # Optional District / Block / Village filtering
    filter_cols = [c for c in ("district", "block", "village") if c in df.columns]
    if filter_cols:
        with st.expander("Filter by Region (District / Block / Village)", expanded=False):
            f_cols = st.columns(len(filter_cols))
            for idx, col in enumerate(filter_cols):
                opts = sorted(df[col].dropna().astype(str).unique().tolist())
                picked = f_cols[idx].multiselect(f"Filter {col}", opts, key=f"map_flt_{col}")
                if picked:
                    df = df[df[col].astype(str).isin(picked)]

    # ── 2. PREVIEW ────────────────────────────────────────────────────────
    st.subheader("2. Preview")
    st.dataframe(df.head(10), width="stretch")

    # ── 3. VALIDATE ───────────────────────────────────────────────────────
    st.subheader("3. Check Map Data & GPS Coordinates")
    lat_auto, lon_auto = detect_geo_columns(df)
    val = validate_dataframe(
        df,
        check_coordinates=True,
        check_punjab_bounds=True,
        coord_cols=(lat_auto or "latitude", lon_auto or "longitude"),
        unit_checks=True,
    )
    v1, v2, v3, v4 = st.columns(4)
    v1.metric("Rows", val.n_rows)
    v2.metric("Missing Cells", sum(val.missing_summary.values()))
    v3.metric("Duplicate Rows", val.duplicate_rows)
    v4.metric("Data Check Passed", "Yes" if val.valid else "No")
    for err in val.errors:
        st.error(err)
    for warn in val.warnings:
        st.warning(warn)
    for msg in val.info:
        st.info(msg)
    if not val.valid:
        _render_scientific_explanation()
        return

    # ── 4. CONFIGURE ──────────────────────────────────────────────────────
    st.subheader("4. Choose What to Map & Settings")
    all_cols = list(df.columns)
    num_cols = [c for c in df.select_dtypes(include="number").columns if c not in {lat_auto, lon_auto}]
    if not num_cols:
        st.error("No numeric soil measurements found to map.")
        _render_scientific_explanation()
        return

    def_t_idx = next((i for i, c in enumerate(num_cols) if c in ("pH", "Mn", "P", "K", "OC", "EC")), 0)
    c1, c2, c3 = st.columns(3)
    with c1:
        target_col = st.selectbox("Soil Property to Map", num_cols, index=def_t_idx, key="map_target")
    with c2:
        model_name = st.selectbox("Mapping Model", SPATIAL_MODELS, index=0, key="map_model")
    with c3:
        val_mode = st.selectbox(
            "How to Split Train vs Test Locations",
            ["coordinate_grouped", "spatial_block"],
            format_func=lambda x: "Keep Duplicate GPS Spots Together (Safe)" if x == "coordinate_grouped" else "Test on Whole Separate Zones (Hardest Test)",
            key="map_val_mode",
        )

    with st.expander("Advanced Settings (Optional: Extra Columns, Map Grid & Distance Limit)"):
        a1, a2, a3 = st.columns(3)
        with a1:
            lat_col = st.selectbox("Latitude Column", all_cols, index=all_cols.index(lat_auto) if lat_auto in all_cols else 0, key="map_lat")
            lon_col = st.selectbox("Longitude Column", all_cols, index=all_cols.index(lon_auto) if lon_auto in all_cols else 1, key="map_lon")
        with a2:
            cov_candidates = [c for c in num_cols if c != target_col]
            covs = st.multiselect("Optional Helper Columns (Co-Kriging)", cov_candidates, default=[], key="map_covs")
            n_blocks = st.slider("Number of Geographic Zones", 3, 12, 8, key="map_blocks")
        with a3:
            grid_res = st.slider("Map Grid Detail (N x N points)", 12, 36, 22, key="map_grid_res")
            max_km = st.slider("Safe Distance from Known Samples (km)", 1.0, 20.0, 3.0, 0.5, key="map_radius")
            test_size = st.slider("Holdout Test Share (Kept Untouched)", 0.15, 0.40, 0.20, 0.05, key="map_test")
        log_y = st.checkbox(
            "Log-Scale Skewed Soil Property (EC, P, K, S, Zn, Fe, Mn, Cu)",
            value=(target_col in ("EC", "P", "K", "S", "Zn", "Fe", "Mn", "Cu")),
            key="map_logy",
        )
        save_to_reg = st.checkbox("Save score to Tab 5 Comparison Table", value=True, key="map_save_reg")

    # ── 5. RUN MODEL ──────────────────────────────────────────────────────
    st.subheader("5. Run Model")
    if st.button("Build Spatial Map & Test Accuracy", type="primary", key="map_run_btn"):
        with st.spinner("Grouping GPS points, training map model, and checking unseen locations..."):
            try:
                res = train_and_evaluate_spatial(
                    df=df,
                    target_col=target_col,
                    lat_col=lat_col,
                    lon_col=lon_col,
                    covariate_cols=covs,
                    model_name=model_name,
                    validation_mode=val_mode,
                    n_blocks=n_blocks,
                    grid_resolution=grid_res,
                    max_reliable_km=max_km,
                    test_size=test_size,
                    cv_folds=5,
                    log1p_target=log_y,
                    random_state=42,
                )
                st.session_state["map_result"] = res
                if save_to_reg:
                    safe_m = model_name.lower().replace(" ", "_").replace("(", "").replace(")", "")
                    run_id = f"interactive_map_{safe_m}_{target_col}"
                    pfile = save_prediction_artifacts(
                        run_id,
                        res.predicted_test_df["y_true"],
                        res.predicted_test_df["y_pred"],
                        split_label="test",
                        task_type="regression",
                    )
                    upsert_registry_entry(
                        {
                            "run_id": run_id,
                            "module": "punjab_mapping",
                            "stage": "Interactive",
                            "model_name": res.model_name,
                            "target": res.target_col,
                            "task_type": "regression",
                            "validation_method": res.validation_method,
                            "dataset_name": dataset_name,
                            "n_train": res.n_train,
                            "n_test": res.n_test,
                            "n_features": 2 + len(covs),
                            "preprocessing": "Metric Projected Coordinates (x_km, y_km) + StandardScaler",
                            "hyperparameters": {"validation_mode": val_mode, "max_reliable_km": max_km},
                            "cv_metrics": res.cv_metrics,
                            "test_metrics": res.test_metrics,
                            "baseline_metrics": res.baseline_test_metrics,
                            "prediction_file": pfile,
                            "is_leakage_free": True,
                            "notes": "Interactive user spatial run from Tab 3.",
                        }
                    )
            except Exception as exc:
                st.error(f"Spatial modeling failed: {exc}")

    # ── 6. RESULTS ────────────────────────────────────────────────────────
    res = st.session_state.get("map_result")
    if res is not None:
        st.subheader("6. Results & Interactive Spatial Map")
        for w in res.warnings:
            st.warning(w)
        st.caption(
            f"Validation: **{res.validation_method}** | Total={res.n_total} rows across {res.n_unique_coords} unique GPS coordinates | "
            f"Train={res.n_train}, Untouched Test={res.n_test}"
        )

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("CV R² (Train Groups)", f"{res.cv_metrics.get('r2')}")
        m2.metric("Untouched Test R²", f"{res.test_metrics.get('r2')}")
        m3.metric("Test RMSE", f"{res.test_metrics.get('rmse')}")
        m4.metric("Test MAE", f"{res.test_metrics.get('mae')}")
        m5.metric("Mean Baseline RMSE", f"{res.baseline_test_metrics.get('rmse')}")

        if (res.test_metrics.get("r2") or 0.0) <= 0.05:
            st.info(
                "Note: Near-zero or negative R² using spatial coordinates alone indicates **weak pure-GPS spatial autocorrelation** "
                "(short-range plot-to-plot management variability dominates over smooth regional gradients)."
            )

        l1, l2, l3, l4 = st.columns(4)
        show_interp = l1.checkbox("Show Estimated Zones", value=True, key="map_show_interp")
        show_miss = l2.checkbox("Show Missing Data Zones", value=True, key="map_show_miss")
        show_pred = l3.checkbox("Show Test Points", value=True, key="map_show_pred")
        show_next = l4.checkbox("Show Where to Sample Next", value=True, key="map_show_next")

        map_fig = plot_spatial_soil_map(
            res.observed_df,
            res.predicted_test_df,
            res.interpolation_grid_df,
            target_label=res.target_col,
            show_interpolated=show_interp,
            show_missing_regions=show_miss,
            show_predicted_test=show_pred,
            recommended_samples_df=res.recommended_samples_df if show_next else None,
        )
        st.plotly_chart(map_fig, width="stretch")

        # District / Village Summary Table
        grp_sum_col = next((c for c in ("district", "block", "village") if c in res.observed_df.columns), None)
        if grp_sum_col:
            with st.expander(f"Regional Summary by {grp_sum_col.title()} ({res.target_col})"):
                dist_sum = (
                    res.observed_df.groupby(grp_sum_col)["value"]
                    .agg(Samples="count", Mean="mean", Median="median", Min="min", Max="max")
                    .round(3)
                    .reset_index()
                    .sort_values("Samples", ascending=False)
                )
                st.dataframe(dist_sum, width="stretch")

        if show_next and not res.recommended_samples_df.empty:
            st.markdown("**Where Should We Sample Next? (Top Priority Wet-Lab Spots)**")
            st.caption("Red pins mark spots where the map is most unsure or lacks nearby Soil Health Cards—testing just these spots cuts lab costs.")
            st.dataframe(res.recommended_samples_df, width="stretch")

        c_sc, c_re = st.columns(2)
        c_sc.plotly_chart(
            plot_actual_vs_predicted(res.predicted_test_df["y_true"], res.predicted_test_df["y_pred"], title=f"{res.target_col}: Spatial Test Actual vs Predicted"),
            width="stretch",
        )
        c_re.plotly_chart(
            plot_residuals(res.predicted_test_df["y_true"], res.predicted_test_df["y_pred"], title="Spatial Test Residuals"),
            width="stretch",
        )

        with st.expander("Inspect Untouched Spatial Test Predictions & Grid Table"):
            st.dataframe(res.predicted_test_df.head(50), width="stretch")
            st.dataframe(res.interpolation_grid_df.head(50), width="stretch")

        # ── 7. DOWNLOAD ───────────────────────────────────────────────────
        st.subheader("7. Download")
        d1, d2, d3, d4 = st.columns(4)
        d1.download_button(
            "Download Test Results CSV",
            data=res.predicted_test_df.to_csv(index=False).encode("utf-8"),
            file_name=f"punjab_test_predictions_{res.target_col}.csv",
            mime="text/csv",
            key="map_dl_test",
        )
        d2.download_button(
            "Download Map Grid CSV",
            data=res.interpolation_grid_df.to_csv(index=False).encode("utf-8"),
            file_name=f"punjab_interpolation_grid_{res.target_col}.csv",
            mime="text/csv",
            key="map_dl_grid",
        )
        if not res.recommended_samples_df.empty:
            d3.download_button(
                "Download Next-Sample GPS CSV",
                data=res.recommended_samples_df.to_csv(index=False).encode("utf-8"),
                file_name=f"punjab_recommended_sampling_{res.target_col}.csv",
                mime="text/csv",
                key="map_dl_rec",
            )
        d4.download_button(
            "Download Interactive Map (.html)",
            data=map_fig.to_html(include_plotlyjs="cdn").encode("utf-8"),
            file_name=f"punjab_soil_map_{res.target_col}.html",
            mime="text/html",
            key="map_dl_html",
        )

    _render_scientific_explanation()


def _render_scientific_explanation() -> None:
    st.divider()
    st.subheader("8. Validated Punjab v3 Spatial Accuracy & Geostatistical Limits")
    try:
        pmeta = get_punjab_meta()
        rows = []
        for tname, info in pmeta.get("targets", {}).items():
            rows.append(
                {
                    "Property": tname,
                    "10-Fold Coord CV R2": info.get("within_block_10fold_r2"),
                    "5-Seed Mean Test R2": info.get("multi_seed5_mean_test_r2"),
                    "Holdout Test R2": info.get("test_r2"),
                    "Test RMSE": info.get("test_rmse"),
                    "Dummy RMSE": info.get("dummy_test_rmse"),
                    "<300m Variogram Ceiling R2": info.get("variogram_nugget_ceiling_r2"),
                }
            )
        if rows:
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        bench_img = PROJECT_ROOT / "outputs" / "plots" / "punjab_v3_benchmark.png"
        if bench_img.exists():
            st.image(str(bench_img), caption="Punjab SHC v3 vs v2 Accuracy Relative to Empirical <300m Variogram Ceiling", width="stretch")
    except Exception:
        pass

    st.markdown("### Scientific Explanation, Methodology & Limitations")
    st.markdown(
        """
- **What it does & why it matters**: Interpolates soil nutrients across unsampled farm coordinates inside a surveyed region and identifies high-uncertainty coverage gaps (`Where Should We Sample Next?`) to prioritize costly wet-lab testing.
- **Inputs & outputs**: Takes GPS coordinates (`latitude`, `longitude`) and optional helper covariates (`Co-Kriging`), and outputs spatial test predictions, a masked interpolation heatmap (`Interpolated region` vs. `Missing data region`), uncertainty estimates, and priority sampling coordinates.
- **Methodology (Spatial Machine Learning)**: Projects `(lat, lon)` around median block coordinates into local metric `km` and multi-angle paleochannel axes (`30°, 60°, 120°, 150°`), applies `log1p` target normalization for skewed nutrients, and combines **Anisotropic Gaussian/IDW Spatial Kernels (with Kriging prior-mean distance shrinkage)**, `ExtraTrees`, and `RBF SVR` under coordinate-grouped or spatial-block validation.
- **Practical applications & limitations**: Useful inside surveyed village footprints (`<= 3–5 km` from known cards). Replicate village GPS coordinates are always grouped together (`coordinate_grouped` / `spatial_block`), short-range plot management causes an empirical `<300 m` nugget ceiling (especially `OC R²_ceil ~ 0.10` without satellite imagery), and extrapolation outside Ajnala block (Amritsar) is flagged as unreliable.
"""
    )
