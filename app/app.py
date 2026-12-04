"""Soil Intelligence — Multi-Model Scientific ML Platform (5-Tab Dashboard)."""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pages_ext.microbiome import render_microbiome_tab
from pages_ext.model_performance import render_model_performance_tab
from pages_ext.punjab_mapping import render_punjab_mapping_tab
from pages_ext.references import render_references_tab
from pages_ext.soil_profile import render_soil_profile_tab
from pages_ext.spectroscopy import render_spectroscopy_tab
from src_ext.model_registry import load_registry


RESULTS_TABLES = PROJECT_ROOT / "results" / "tables"


@st.cache_data(show_spinner=False)
def _load_research_anchors() -> dict[str, str]:
    """Read frozen v1 research verification artifacts dynamically (never hardcoded)."""
    anchors: dict[str, str] = {}
    mc_path = RESULTS_TABLES / "model_comparison.csv"
    perm_path = RESULTS_TABLES / "permutation_test.csv"
    pv_path = RESULTS_TABLES / "permanova_results.csv"
    verd_path = RESULTS_TABLES / "verdict.txt"

    if mc_path.exists():
        mc = pd.read_csv(mc_path)
        anchors["n_mc_rows"] = str(len(mc))
    if perm_path.exists():
        perm = pd.read_csv(perm_path)
        anchors["perm_p"] = f"{float(perm['p_value'].iloc[0]):.4f}"
    if pv_path.exists():
        pv = pd.read_csv(pv_path)
        anchors["permanova_rows"] = str(len(pv))
    if verd_path.exists():
        anchors["verdict_first_line"] = verd_path.read_text(encoding="utf-8").splitlines()[0]
    return anchors


def main() -> None:
    st.set_page_config(
        page_title="Soil Intelligence — Multi-Model ML Platform",
        page_icon="🌱",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.5rem; padding-bottom: 2.5rem; }
        div[data-testid="stMetricValue"] { font-size: 1.35rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("Soil Intelligence — Smart Soil & Crop ML App")
    st.caption(
        "Simple tools to analyze soil microbes, scan soil light spectra, map Punjab farmlands, "
        "check full soil health reports, and compare honest model accuracy."
    )

    with st.sidebar:
        st.header("Quick Guide")
        anchors = _load_research_anchors()
        reg = load_registry()
        st.metric("Saved Model Tests", len(reg))
        if "perm_p" in anchors:
            st.metric("Microbiome p-value", anchors["perm_p"])
        st.info(
            "How every tab works:\n"
            "1. Upload Data -> 2. Preview -> 3. Check Data -> 4. Pick Settings -> "
            "5. Run Model -> 6. View Results -> 7. Download -> 8. Learn Why"
        )

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
        [
            "Tab 1: Soil Microbiome Model",
            "Tab 2: Soil Spectroscopy Model",
            "Tab 3: Punjab Soil ML Mapping",
            "Tab 4: Compute Soil Profile",
            "Tab 5: Model Performance & Comparison",
            "Tab 6: References & Data Sources",
        ]
    )

    with tab1:
        render_microbiome_tab()
    with tab2:
        render_spectroscopy_tab()
    with tab3:
        render_punjab_mapping_tab()
    with tab4:
        render_soil_profile_tab()
    with tab5:
        render_model_performance_tab()
    with tab6:
        render_references_tab()


if __name__ == "__main__":
    main()
