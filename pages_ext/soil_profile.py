"""Tab 4: Compute Soil Profile — Streamlit UI Module.

Workflow:
UPLOAD / ENTER DATA -> PREVIEW -> VALIDATE -> CONFIGURE -> RUN MODEL -> RESULTS -> DOWNLOAD -> SCIENTIFIC EXPLANATION
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src_ext.data_validation import validate_dataframe
from src_ext.fertilizer import CROP_BASE_NPK_KG_HA, calculate_fertilizer_dose
from src_ext.shc_parser import parse_shc_text
from src_ext.soil_profile_engine import (
    build_soil_profile_report_markdown,
    evaluate_full_soil_profile,
    profile_dataframe,
)
from src_ext.visualization import plot_crop_suitability_bars, plot_distribution_histogram, plot_soil_radar


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PROFILE_PATH = PROJECT_ROOT / "data_ext" / "sample" / "sample_soil_profile.csv"


def _default_manual_inputs() -> dict[str, float]:
    return {
        "pH": 7.45,
        "EC": 0.32,
        "OC": 0.58,
        "N": 240.0,
        "P": 18.5,
        "K": 210.0,
        "moisture": 18.0,
        "sand": 42.0,
        "silt": 34.0,
        "clay": 24.0,
        "bulk_density": 1.38,
        "latitude": 31.73,
        "longitude": 74.82,
    }


def render_soil_profile_tab() -> None:
    st.header("Tab 4 · Compute Soil Profile")
    st.caption(
        "Enter your soil test numbers or upload a CSV to check soil fertility, soil texture type "
        "(Sand / Loam / Clay), and which crops fit best—with clear warnings if any numbers look off."
    )
    o1, o2 = st.columns(2)
    with o1:
        st.info(
            "**Objective:** Convert raw Soil Health Card chemical and physical measurements (`pH`, `EC`, `OC`, `N`, `P`, `K`, "
            "texture, bulk density, moisture) into standardized fertility ratings, USDA texture class, crop suitability scores, "
            "and practical Urea/DAP/MOP fertilizer doses."
        )
    with o2:
        st.info(
            "**Research Gap:** Many soil calculators blend opaque heuristics with ML predictions or silently invent missing nutrient limits. "
            "This module separates **deterministic published formulas and thresholds** (`ICAR-IISS`, `USDA-NRCS`, `FAO EcoCrop / Annex 1`) "
            "from machine learning and flags any unverified crop thresholds transparently."
        )

    # ── 1. UPLOAD OR ENTER DATA ───────────────────────────────────────────
    st.subheader("1. Enter or Upload Your Soil Numbers")
    input_mode = st.radio(
        "How do you want to enter soil values?",
        ["Type Numbers Myself", "Upload Soil CSV (One or Many Samples)", "Try Sample Soil CSV"],
        horizontal=True,
        key="prof_input_mode",
    )

    if input_mode in ("Upload Soil CSV (One or Many Samples)", "Try Sample Soil CSV"):
        df: pd.DataFrame | None = None
        if input_mode == "Upload Soil CSV (One or Many Samples)":
            up = st.file_uploader("Upload Soil CSV (pH, EC, OC, N, P, K, moisture, sand, silt, clay, bulk_density)", type=["csv"], key="prof_csv")
            if up is not None:
                df = pd.read_csv(up)
        else:
            if SAMPLE_PROFILE_PATH.exists():
                df = pd.read_csv(SAMPLE_PROFILE_PATH)

        if df is None:
            st.info("Please upload a soil CSV or pick the ready-made sample file above.")
            _render_scientific_explanation()
            return

        # 2. PREVIEW
        st.subheader("2. Preview")
        st.dataframe(df.head(15), width="stretch")

        # 3. VALIDATE
        st.subheader("3. Validate")
        val = validate_dataframe(df, check_texture_sum=True, unit_checks=True)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rows", val.n_rows)
        c2.metric("Columns", val.n_cols)
        c3.metric("Missing Cells", sum(val.missing_summary.values()))
        c4.metric("Duplicates", val.duplicate_rows)
        for e in val.errors:
            st.error(e)
        for w in val.warnings:
            st.warning(w)
        if not val.valid:
            _render_scientific_explanation()
            return

        # 4 & 5. CONFIGURE & RUN
        st.subheader("4. Configure & 5. Compute Soil Profiles")
        if st.button("Compute Batch Soil Profiles", type="primary", key="prof_batch_btn"):
            try:
                out_df, warns = profile_dataframe(df)
                st.session_state["prof_batch_df"] = out_df
                st.session_state["prof_batch_warns"] = warns
            except Exception as exc:
                st.error(f"Could not profile CSV: {exc}")

        out_df = st.session_state.get("prof_batch_df")
        if out_df is not None:
            st.subheader("6. Results")
            for w in st.session_state.get("prof_batch_warns", []):
                st.warning(w)
            st.dataframe(out_df, width="stretch")
            if "sqi_heuristic" in out_df.columns and out_df["sqi_heuristic"].notna().any():
                c_l, c_r = st.columns(2)
                c_l.plotly_chart(
                    plot_distribution_histogram(out_df["sqi_heuristic"], title="Heuristic SQI Distribution", x_label="SQI (0-100)"),
                    width="stretch",
                )
                if "pH" in out_df.columns and out_df["pH"].notna().any():
                    c_r.plotly_chart(
                        plot_distribution_histogram(out_df["pH"], title="Soil pH Distribution", x_label="pH"),
                        width="stretch",
                    )

            st.subheader("7. Download")
            st.download_button(
                "Download Computed Soil Profiles CSV",
                data=out_df.to_csv(index=False).encode("utf-8"),
                file_name="computed_soil_profiles.csv",
                mime="text/csv",
                key="prof_batch_dl",
            )
        _render_scientific_explanation()
        return

    # ── Manual Entry Path ─────────────────────────────────────────────────
    if "prof_vals" not in st.session_state:
        st.session_state["prof_vals"] = _default_manual_inputs()

    with st.expander("Quick Import: Paste Punjab SHC Report Text (Optional)"):
        shc_txt = st.text_area("Paste raw Soil Health Card text", height=90, key="prof_shc_text")
        if st.button("Parse SHC Values", key="prof_parse_btn"):
            parsed = parse_shc_text(shc_txt)
            if parsed:
                st.session_state["prof_vals"].update(parsed)
                st.success(f"Parsed parameters: {', '.join(parsed.keys())}")
            else:
                st.warning("No standard SHC numeric fields matched in pasted text.")

    vals = st.session_state["prof_vals"]
    c1, c2, c3, c4 = st.columns(4)
    ph = c1.number_input("Soil pH", 0.0, 14.0, float(vals["pH"]), 0.05, key="in_ph")
    ec = c2.number_input("EC (dS/m)", 0.0, 50.0, float(vals["EC"]), 0.05, key="in_ec")
    oc = c3.number_input("Organic Carbon (%)", 0.0, 30.0, float(vals["OC"]), 0.02, key="in_oc")
    bd = c4.number_input("Bulk Density (g/cm³)", 0.2, 2.8, float(vals["bulk_density"]), 0.02, key="in_bd")

    n1, n2, n3, n4 = st.columns(4)
    n_val = n1.number_input("Available N (kg/ha)", 0.0, 5000.0, float(vals["N"]), 5.0, key="in_n")
    p_val = n2.number_input("Available P (kg/ha)", 0.0, 1000.0, float(vals["P"]), 1.0, key="in_p")
    k_val = n3.number_input("Available K (kg/ha)", 0.0, 5000.0, float(vals["K"]), 5.0, key="in_k")
    moist = n4.number_input("Moisture (%)", 0.0, 100.0, float(vals["moisture"]), 0.5, key="in_moist")

    t1, t2, t3 = st.columns(3)
    sand = t1.number_input("Sand (%)", 0.0, 100.0, float(vals["sand"]), 1.0, key="in_sand")
    silt = t2.number_input("Silt (%)", 0.0, 100.0, float(vals["silt"]), 1.0, key="in_silt")
    clay = t3.number_input("Clay (%)", 0.0, 100.0, float(vals["clay"]), 1.0, key="in_clay")

    entry_dict = {
        "pH": ph,
        "EC": ec,
        "OC": oc,
        "N": n_val,
        "P": p_val,
        "K": k_val,
        "moisture": moist,
        "sand": sand,
        "silt": silt,
        "clay": clay,
        "bulk_density": bd,
    }
    entry_df = pd.DataFrame([entry_dict])

    # 2. PREVIEW
    st.subheader("2. Preview")
    st.dataframe(entry_df, width="stretch")

    # 3. VALIDATE
    st.subheader("3. Validate")
    val = validate_dataframe(entry_df, check_texture_sum=True, unit_checks=True)
    for e in val.errors:
        st.error(e)
    for w in val.warnings:
        st.warning(w)
    if not val.warnings and val.valid:
        st.success("All entered physical & chemical units and sand+silt+clay sum (~100%) look valid.")

    # 4. CONFIGURE
    st.subheader("4. Configure Crop Dose & Climate Options")
    sel_fert_crop = st.selectbox(
        "Choose Your Crop for Fertilizer Dose Calculation (Urea / DAP / MOP)",
        list(CROP_BASE_NPK_KG_HA.keys()),
        index=0,
        key="prof_fert_crop",
    )
    with st.expander("Advanced Settings (Optional GPS Climate Lookup)"):
        use_climate = st.checkbox("Fetch NASA POWER 20-year climate climatology (requires internet)", value=False, key="prof_clim")
        cl1, cl2 = st.columns(2)
        lat = cl1.number_input("Latitude", -90.0, 90.0, float(vals["latitude"]), 0.01, key="in_lat")
        lon = cl2.number_input("Longitude", -180.0, 180.0, float(vals["longitude"]), 0.01, key="in_lon")

    # 5. RUN
    st.subheader("5. Compute Profile")
    if st.button("Compute Soil Profile & Crop Suitability", type="primary", key="prof_run_btn"):
        try:
            res = evaluate_full_soil_profile(
                entry_dict,
                latitude=lat if use_climate else None,
                longitude=lon if use_climate else None,
                use_live_climate=use_climate,
            )
            st.session_state["prof_single_res"] = (entry_dict, res)
        except Exception as exc:
            st.error(f"Soil profiling failed: {exc}")

    # 6. RESULTS
    stored = st.session_state.get("prof_single_res")
    if stored is not None:
        used_params, res = stored
        st.subheader("6. Results")
        for w in res.warnings:
            st.warning(w)
        st.info(res.methodology_disclaimer)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Chemical Soil Status", res.chemical_profile.sqi_category or "Insufficient Chem Data")
        m2.metric("Heuristic SQI", f"{res.chemical_profile.sqi_score:.1f}/100" if res.chemical_profile.sqi_score is not None else "N/A")
        m3.metric("USDA Texture Class", res.texture_class or "N/A")
        m4.metric(
            "Top Crop Match",
            res.crop_suitability.crop_verdicts[0].crop if res.crop_suitability.crop_verdicts else "N/A",
        )

        if res.climate_info and not res.climate_info.get("error"):
            st.caption(
                f"NASA POWER Climate ({res.climate_info.get('source')}): "
                f"Mean Temp = {res.climate_info.get('mean_temp_c')} °C | "
                f"Annual Rainfall = {res.climate_info.get('annual_rainfall_mm')} mm/yr"
            )

        left_p, right_p = st.columns([1.2, 1])
        with left_p:
            if res.chemical_profile.ratings:
                chem_df = pd.DataFrame(
                    [
                        {
                            "Parameter": pname,
                            "Value": f"{r.value} {r.unit}" if r.value is not None else "Missing",
                            "Rating": r.rating_class or "N/A",
                            "Score": r.score,
                            "Agronomic Guidance": r.guidance or "",
                        }
                        for pname, r in res.chemical_profile.ratings.items()
                        if r.value is not None
                    ]
                )
                if not chem_df.empty:
                    st.dataframe(chem_df, width="stretch")
            if res.physical_interpretations:
                st.dataframe(pd.DataFrame(res.physical_interpretations), width="stretch")
        with right_p:
            st.plotly_chart(plot_soil_radar(res.radar_df), width="stretch")

        if res.crop_suitability.crop_verdicts:
            st.markdown("**Crop Suitability Ranking (FAO EcoCrop / Salinity Thresholds)**")
            crop_df = pd.DataFrame(
                [
                    {
                        "Crop": c.crop,
                        "Season": c.season,
                        "Suitability": c.verdict,
                        "Match Score (%)": round(c.suitability_score, 1) if c.suitability_score is not None else None,
                        "Limiting Factors": "; ".join(c.limiting_parameters) if c.limiting_parameters else "None",
                    }
                    for c in res.crop_suitability.crop_verdicts[:12]
                ]
            )
            st.dataframe(crop_df, width="stretch")
            st.plotly_chart(
                plot_crop_suitability_bars(crop_df, title="Interactive FAO Crop Suitability Match (%)"),
                width="stretch",
            )

        # ── Fertilizer Dose Guide (Urea, DAP, MOP) ────────────────────────
        fert = calculate_fertilizer_dose(
            crop=sel_fert_crop,
            ph=used_params.get("pH"),
            ec=used_params.get("EC"),
            oc_pct=used_params.get("OC"),
            n_kg_ha=used_params.get("N"),
            p_kg_ha=used_params.get("P"),
            k_kg_ha=used_params.get("K"),
        )
        st.markdown(f"**Fertilizer Dose Guide for {fert.crop} (Based on Your Soil Numbers)**")
        st.caption(fert.disclaimer)
        fc1, fc2, fc3 = st.columns(3)
        fc1.metric("Urea (46% N)", f"{fert.urea_kg_acre} kg/acre", f"{fert.urea_bags_acre} bags/acre")
        fc2.metric("DAP (18-46-0)", f"{fert.dap_kg_acre} kg/acre", f"{fert.dap_bags_acre} bags/acre")
        fc3.metric("MOP (60% K2O)", f"{fert.mop_kg_acre} kg/acre", f"{fert.mop_bags_acre} bags/acre")
        fert_tbl = pd.DataFrame(
            [
                {"Fertilizer": "Urea (46% N)", "kg / acre": fert.urea_kg_acre, "kg / hectare": fert.urea_kg_ha, "50-kg Bags / acre": fert.urea_bags_acre},
                {"Fertilizer": "DAP (18% N, 46% P2O5)", "kg / acre": fert.dap_kg_acre, "kg / hectare": fert.dap_kg_ha, "50-kg Bags / acre": fert.dap_bags_acre},
                {"Fertilizer": "MOP (60% K2O)", "kg / acre": fert.mop_kg_acre, "kg / hectare": fert.mop_kg_ha, "50-kg Bags / acre": fert.mop_bags_acre},
            ]
        )
        st.dataframe(fert_tbl, width="stretch")
        for note in fert.soil_amendment_notes:
            st.warning(note)

        # ── 7. DOWNLOAD ───────────────────────────────────────────────────
        st.subheader("7. Download")
        md_report = build_soil_profile_report_markdown(used_params, res)
        json_payload = json.dumps(
            {
                "inputs": used_params,
                "overall_status": res.chemical_profile.sqi_category,
                "sqi_heuristic": round(res.chemical_profile.sqi_score, 2) if res.chemical_profile.sqi_score is not None else None,
                "usda_texture_class": res.texture_class,
                "physical_interpretations": res.physical_interpretations,
                "top_crops": [
                    {"crop": c.crop, "score": c.suitability_score, "verdict": c.verdict}
                    for c in res.crop_suitability.crop_verdicts[:10]
                ],
                "disclaimer": res.methodology_disclaimer,
            },
            indent=2,
        )
        d1, d2 = st.columns(2)
        d1.download_button(
            "Download Diagnostic Report (.md)",
            data=md_report.encode("utf-8"),
            file_name="soil_profile_report.md",
            mime="text/markdown",
            key="prof_dl_md",
        )
        d2.download_button(
            "Download Profile Summary (.json)",
            data=json_payload.encode("utf-8"),
            file_name="soil_profile_summary.json",
            mime="application/json",
            key="prof_dl_json",
        )

    _render_scientific_explanation()


def _render_scientific_explanation() -> None:
    st.divider()
    st.subheader("Scientific Explanation, Rule-Based Formulas & Limitations")
    st.markdown(
        """
- **Important Methodological Distinction — Deterministic Rules & Formulas (NOT Machine Learning)**:
  Every rating, texture class, SQI score, crop match, and fertilizer dose on this tab is computed using **exact published thresholds and deterministic equations**—no ML model is trained or invoked here.
- **What it does & why it matters**: Consolidates chemical (`pH`, `EC`, `OC`, `N`, `P`, `K`) and physical (`sand`, `silt`, `clay`, `bulk_density`, `moisture`) lab values into farmer-interpretable fertility status, structural diagnoses (compaction/salinity/lockup), and fertilizer bags/acre.
- **Inputs, Outputs & Exact Reference Rules Used**:
  1. **ICAR-IISS Soil Health Card Rating Thresholds** (`config_ext/soil_ratings.yaml`): `pH` (`<6.5` Acidic=50, `6.5–7.0` Neutral=100, `>7.0` Alkaline=50), `EC` (`<4.0 dS/m` Normal=100, `>=4.0` Saline=0), `OC` (`<0.50 / 0.50–0.75 / >0.75%`), `N` (`<280 / 280–560 / >560 kg/ha`), `P` (`<10 / 10–25 / >25 kg/ha`), and `K` (`<120 / 120–280 / >280 kg/ha`) mapped to Low=`30`, Medium=`60`, High=`100`.
  2. **Heuristic SQI Formula** (`src_ext/soil_profile.py`): Equal-weighted mean of available verified scores (requires `>= 3` rated parameters): `>=80` Good, `60–79` Moderate, `40–59` Poor, `<40` Very Poor. Unverified micronutrients (`S, Zn, Fe, Cu, Mn, B`) are explicitly excluded (`TO VERIFY`).
  3. **USDA-NRCS 12-Class Soil Texture Triangle** (`src_ext/soil_profile_engine.py`): Proportions normalized to `sand + silt + clay = 100%` and classified via standard NRCS silt/clay boundary equations (e.g., `Sand` if `silt + 1.5·clay < 15`).
  4. **Bulk Density & Moisture Heuristics**: Surface porosity classes (`<1.0` Porous, `1.0–1.55` Optimal, `1.55–1.75` Moderately Compacted, `>1.75 g/cm³` Severely Compacted).
  5. **FAO EcoCrop & Annex 1 Crop Suitability** (`config_ext/crop_requirements.yaml`): Compares soil `pH`, salinity `EC`, and optional NASA POWER 20-year climatology (`PRECTOTCORR`, `T2M`) against verified bounds (`unknown (no range)` displayed where unverified).
  6. **ICAR / PAU Fertilizer Dose Equations** (`src_ext/fertilizer.py`): Multiplies crop baseline `NPK` by fertility adjustment factors (`Low=1.25`, `Medium=1.00`, `High=0.75`; `0.0` potash when `K > 335 kg/ha`), then solves `DAP (kg/ha) = Target_P2O5 / 0.46`, `Urea (kg/ha) = max(0, Target_N - 0.18·DAP) / 0.46`, `MOP (kg/ha) = Target_K2O / 0.60`, converted via `1 ha = 2.47105 acres`.
- **Practical applications & limitations**: Provides reproducible first-pass agronomic decision support; however, rule-based indices are **not yield predictions**—actual crop yield depends on cultivar, planting date, irrigation water quality, subsoil hardpans, and regional lab calibration.
"""
    )
