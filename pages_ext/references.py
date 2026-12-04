"""Tab 6: References & Data Sources — Verified Datasets, Papers, Reviews & Equations."""

from __future__ import annotations

import pandas as pd
import streamlit as st


DATASETS: list[dict[str, str]] = [
    {
        "Module": "Tab 1 · Soil Microbiome",
        "Dataset / Study": "Upper IGP Wheat Rhizosphere 16S (PRJNA887236, India, n=20)",
        "Link": "https://www.ncbi.nlm.nih.gov/bioproject/PRJNA887236",
        "Notes": "Paired 16S amplicon + lab soil pH (Kumar et al., 2023, PMC10226189).",
    },
    {
        "Module": "Tab 1 · Soil Microbiome",
        "Dataset / Study": "Eastern IGP Rice-Wheat-Greengram 16S (PRJNA914075, India, n=35)",
        "Link": "https://www.ncbi.nlm.nih.gov/bioproject/PRJNA914075",
        "Notes": "16S amplicon + scenario soil chemistry (Kumar et al., 2023, PMC10356824).",
    },
    {
        "Module": "Tab 1 · Soil Microbiome",
        "Dataset / Study": "Gujarat Peanut Rhizosphere/Bulk 16S (PRJNA665712, India, n=90)",
        "Link": "https://www.ncbi.nlm.nih.gov/bioproject/PRJNA665712",
        "Notes": "Amplicon runs with BioSample pH (Hinsu et al., 2021, PMC8408145).",
    },
    {
        "Module": "Tab 1 · Soil Microbiome",
        "Dataset / Study": "Gujarat Peanut Rhizosphere 16S (PRJNA851912, India, n=75)",
        "Link": "https://www.ncbi.nlm.nih.gov/bioproject/PRJNA851912",
        "Notes": "Culture-independent amplicon runs with BioSample pH (PMC11079051).",
    },
    {
        "Module": "Tab 1 · Soil Microbiome",
        "Dataset / Study": "Central Indian Black Soil 16S (PRJNA1126111, ICAR-IISS Bhopal, n=48)",
        "Link": "https://www.ncbi.nlm.nih.gov/bioproject/PRJNA1126111",
        "Notes": "Chickpea/agricultural soil amplicon cohort with BioSample soil pH.",
    },
    {
        "Module": "Tab 1 · Soil Microbiome",
        "Dataset / Study": "Continental 88-Soils pH Gradient (QIITA_103_88SOILS)",
        "Link": "https://github.com/biocore/gneiss",
        "Notes": "Classic cross-ecosystem 16S + pH reference cohort (Lauber et al., 2009).",
    },
    {
        "Module": "Tab 1 · Soil Microbiome",
        "Dataset / Study": "Alaska Soil 16S Bacterial Community (ZENODO_4994442_ALASKA)",
        "Link": "https://zenodo.org/records/4994442",
        "Notes": "Open-access RDP/SILVA harmonized soil 16S & pH table (DOI: 10.5281/zenodo.4994442).",
    },
    {
        "Module": "Tab 1 · Soil Microbiome",
        "Dataset / Study": "ECM / Forest Soil 16S Dataset (ZENODO_15163981_ECM)",
        "Link": "https://zenodo.org/records/15163981",
        "Notes": "Open-access 16S ASV table + soil chemistry metadata (DOI: 10.5281/zenodo.15163981).",
    },
    {
        "Module": "Tab 2 · Soil Spectroscopy",
        "Dataset / Study": "Open Soil Spectral Library (OSSL ICRAF_ISRIC v1.3, CC-BY-4.0)",
        "Link": "https://zenodo.org/records/23815431",
        "Notes": "4,071 aligned Vis-NIR (350-2500 nm) & MIR (600-4000 cm-1) scans with USDA lab targets across 56 countries.",
    },
    {
        "Module": "Tab 3 · Punjab Mapping",
        "Dataset / Study": "Punjab Soil Health Card GPS Archive (Ajnala Block, Amritsar, n=1,410)",
        "Link": "https://github.com/deepanshu-yadav/soil_data_analysis",
        "Notes": "Origin: Government of India Soil Health Card portal (https://soilhealth.dac.gov.in); PII stripped.",
    },
    {
        "Module": "Tab 4 · Compute Soil Profile",
        "Dataset / Study": "FAO EcoCrop Environmental & Soil Range Table (EcoCrop_DB.csv)",
        "Link": "https://raw.githubusercontent.com/OpenCLIM/ecocrop/main/EcoCrop_DB.csv",
        "Notes": "Verified optimal & tolerable pH, rainfall, and temperature bounds for crop matching.",
    },
    {
        "Module": "Tab 4 · Compute Soil Profile",
        "Dataset / Study": "NASA POWER 20-Year Climatology API (MERRA2)",
        "Link": "https://power.larc.nasa.gov/",
        "Notes": "Long-term mean temperature (T2M) and precipitation (PRECTOTCORR) lookup.",
    },
]

PAPERS: list[dict[str, str]] = [
    {
        "Type": "Research Paper",
        "Module": "Tab 1 · Soil Microbiome",
        "Authors & Year": "Lauber, C. L., Hamady, M., Knight, R., & Fierer, N. (2009)",
        "Title": "Pyrosequencing-Based Assessment of Soil pH as a Predictor of Soil Bacterial Community Structure at the Continental Scale",
        "Journal": "Applied and Environmental Microbiology, 75(15)",
        "DOI Link": "https://doi.org/10.1128/AEM.00335-09",
        "Relevance": "Foundational demonstration that soil pH structures bacterial community composition across biomes.",
    },
    {
        "Type": "Research Paper",
        "Module": "Tab 1 · Soil Microbiome",
        "Authors & Year": "Wilhelm, R. C., van Es, H. M., & Buckley, D. H. (2022)",
        "Title": "Predicting measures of soil health using the microbiome and supervised machine learning",
        "Journal": "Soil Biology and Biochemistry, 164, 108472",
        "DOI Link": "https://doi.org/10.1016/j.soilbio.2021.108472",
        "Relevance": "Benchmarks supervised ML prediction of soil health properties from 16S microbiome profiles.",
    },
    {
        "Type": "Research Paper",
        "Module": "Tab 1 · Soil Microbiome",
        "Authors & Year": "Aouabed et al. (2026)",
        "Title": "Soil microbiome prediction using traditional machine learning and deep learning models",
        "Journal": "Scientific Reports",
        "DOI Link": "https://doi.org/10.1038/s41598-026-39537-w",
        "Relevance": "Compares classical regularized/tree ML vs deep models for microbiome prediction tasks.",
    },
    {
        "Type": "Review Paper",
        "Module": "Tab 2 · Soil Spectroscopy",
        "Authors & Year": "Soriano-Disla, J. M., Janik, L. J., Viscarra Rossel, R. A., Macdonald, L. M., & McLaughlin, M. J. (2014)",
        "Title": "The Performance of Visible, Near-, and Mid-Infrared Reflectance Spectroscopy for Prediction of Soil Physical, Chemical, and Biological Properties",
        "Journal": "Applied Spectroscopy Reviews, 49(2)",
        "DOI Link": "https://doi.org/10.1080/05704928.2013.811081",
        "Relevance": "Quantitative review contrasting Vis-NIR vs MIR accuracy for OC, clay, sand, CEC, and pH.",
    },
    {
        "Type": "Review Paper",
        "Module": "Tab 2 & Tab 3",
        "Authors & Year": "Padarian, J., Minasny, B., & McBratney, A. B. (2020)",
        "Title": "Machine learning and soil sciences: a review aided by machine learning tools",
        "Journal": "SOIL, 6, 35–52",
        "DOI Link": "https://doi.org/10.5194/soil-6-35-2020",
        "Relevance": "Comprehensive review of ML in digital soil mapping, spatial modeling, and soil spectroscopy.",
    },
    {
        "Type": "Review / Methods",
        "Module": "Tab 2 · Soil Spectroscopy",
        "Authors & Year": "Roberts, C. A., et al. (2016)",
        "Title": "Wet or dry? The effect of sample characteristics on the determination of soil properties by near infrared spectroscopy",
        "Journal": "TrAC Trends in Analytical Chemistry",
        "DOI Link": "https://doi.org/10.1016/j.trac.2016.08.002",
        "Relevance": "Explains moisture, drying, particle scatter, and pretreatment sensitivity in soil spectra.",
    },
    {
        "Type": "Research Paper",
        "Module": "Tab 2 · Soil Spectroscopy",
        "Authors & Year": "Srivastava, R., Sethi, M., Yadav, R. K., Bundela, D. S., & Singh, M. (2015)",
        "Title": "Development of hyperspectral model for rapid monitoring of soil organic carbon under precision farming in the Indo-Gangetic Plains",
        "Journal": "Journal of the Indian Society of Remote Sensing",
        "DOI Link": "https://doi.org/10.1007/s12524-015-0458-0",
        "Relevance": "Demonstrates rapid IGP spectral organic carbon estimation replacing routine wet-lab digestion.",
    },
    {
        "Type": "Research Paper",
        "Module": "Tab 3 & Tab 4 · Punjab",
        "Authors & Year": "Vashisht, B. B., Maharjan, B., Sharma, S., & Kaur, S. (2020)",
        "Title": "Soil Quality and Its Potential Indicators under Different Land Use Systems in the Shivaliks of Indian Punjab",
        "Journal": "Sustainability, 12(8), 3490",
        "DOI Link": "https://doi.org/10.3390/su12083490",
        "Relevance": "Identifies core SQI indicators (pH, OC, P, K, physical metrics) in Punjab soils.",
    },
    {
        "Type": "Research Paper",
        "Module": "Tab 3 · Punjab Mapping",
        "Authors & Year": "Setia, R., Verma, V. K., & Sharma, P. K. (2012)",
        "Title": "Soil Informatics for Evaluating and Mapping Soil Productivity Index in an Intensively Cultivated Area of Punjab, India",
        "Journal": "Journal of Geographic Information System, 4(1)",
        "DOI Link": "https://doi.org/10.4236/jgis.2012.41010",
        "Relevance": "Regional GIS and soil productivity mapping framework across Punjab agricultural zones.",
    },
    {
        "Type": "Research Paper",
        "Module": "Tab 3 & Tab 4 · Punjab",
        "Authors & Year": "Singh, G., Jalota, S. K., & Sidhu, B. S. (2007)",
        "Title": "Manuring and residue management effects on physical properties of a soil under the rice–wheat system in Punjab, India",
        "Journal": "Soil and Tillage Research",
        "DOI Link": "https://doi.org/10.1016/j.still.2006.07.020",
        "Relevance": "Quantifies organic amendment and residue effects on bulk density and rice-wheat soil structure.",
    },
    {
        "Type": "Research Paper",
        "Module": "Tab 3 & Tab 4 · Punjab",
        "Authors & Year": "Ghosh, S., Wilson, B., Ghoshal, S., Senapati, N., & Mandal, B. (2012)",
        "Title": "Organic amendments influence soil quality and carbon sequestration in the Indo-Gangetic plains of India",
        "Journal": "Agriculture, Ecosystems & Environment",
        "DOI Link": "https://doi.org/10.1016/j.agee.2012.05.009",
        "Relevance": "Evaluates SOC dynamics and SQI changes across Indo-Gangetic cropping systems.",
    },
    {
        "Type": "Research Paper",
        "Module": "Tab 4 · Compute Soil Profile",
        "Authors & Year": "Baite et al. (2024)",
        "Title": "Agricultural land suitability analysis in Manipur, India using GIS and AHP",
        "Journal": "AUC Geographica",
        "DOI Link": "https://doi.org/10.14712/23361980.2024.6",
        "Relevance": "Multi-criteria crop and land suitability weighting methodology for Indian cropping systems.",
    },
    {
        "Type": "Research Paper",
        "Module": "Tab 1 · SHAP Indicator Taxa",
        "Authors & Year": "Takeuchi & Hatano (2001) | Vieira et al. (2017) | Han et al. (2018)",
        "Title": "Agromyces (10.1099/00207713-51-4-1529), Luteitalea (10.1099/ijsem.0.001827), & Nitrospira (10.1016/j.soilbio.2018.05.033)",
        "Journal": "IJSEM / Soil Biology and Biochemistry",
        "DOI Link": "https://doi.org/10.1016/j.soilbio.2018.05.033",
        "Relevance": "CrossRef-verified peer-reviewed ecological evidence for top SHAP soil-pH bacterial indicator genera.",
    },
]

STANDARDS_AND_RULES: list[dict[str, str]] = [
    {
        "Module": "Tab 4 · Compute Soil Profile",
        "Standard / Equation": "ICAR-IISS Soil Health Card Thresholds",
        "Rule / Formula": "pH (<6.5 Acidic=50, 6.5–7.0 Neutral=100, >7.0 Alkaline=50); EC (<4.0 Normal=100, >=4.0 Saline=0); Low/Med/High (30/60/100) for OC (<0.50 / >0.75%), N (<280 / >560 kg/ha), P (<10 / >25 kg/ha), K (<120 / >280 kg/ha).",
        "Source URL": "https://www.gujaratbio.com/guides/soil-health-card-how-to-read",
    },
    {
        "Module": "Tab 4 · Compute Soil Profile",
        "Standard / Equation": "Heuristic Soil Quality Index (SQI)",
        "Rule / Formula": "Equal-weighted mean of verified parameter scores (requires >=3 rated inputs): Good (>=80), Moderate (60–79), Poor (40–59), Very Poor (<40). Unverified micronutrients excluded.",
        "Source URL": "https://www.gujaratbio.com/guides/soil-health-card-how-to-read",
    },
    {
        "Module": "Tab 4 · Compute Soil Profile",
        "Standard / Equation": "USDA-NRCS 12-Class Soil Texture Triangle",
        "Rule / Formula": "Proportions normalized to sand + silt + clay = 100%, then classified deterministically via standard USDA silt/clay inequalities (e.g., Sand if silt + 1.5*clay < 15).",
        "Source URL": "https://www.nrcs.usda.gov/resources/education-and-teaching-materials/soil-texture-calculator",
    },
    {
        "Module": "Tab 4 · Compute Soil Profile",
        "Standard / Equation": "FAO Annex 1 Crop Salinity Tolerance (ECe)",
        "Rule / Formula": "Crop-specific ECe thresholds with 0% relative yield decline (Wheat <=6.0, Rice <=3.0, Maize <=1.7, Cotton <=7.7 dS/m) paired with FAO EcoCrop pH/Temp/Rain ranges.",
        "Source URL": "https://www.fao.org/4/y4263e/y4263e0e.htm",
    },
    {
        "Module": "Tab 4 · Compute Soil Profile",
        "Standard / Equation": "ICAR / PAU Fertilizer Conversion (Urea, DAP, MOP)",
        "Rule / Formula": "Base NPK x factor (Low=1.25, Med=1.00, High=0.75; 0 for K >335 kg/ha); DAP = Target_P2O5 / 0.46; Urea = max(0, Target_N - 0.18*DAP) / 0.46; MOP = Target_K2O / 0.60; 1 ha = 2.47105 acres.",
        "Source URL": "https://soilhealth.dac.gov.in",
    },
    {
        "Module": "Tab 4 · Compute Soil Profile",
        "Standard / Equation": "NASA POWER Climatology Lookup",
        "Rule / Formula": "Annual Rainfall = sum(monthly PRECTOTCORR * days_in_month); Mean Temp = ANN T2M (20-year MERRA2 climatology, not a seasonal forecast).",
        "Source URL": "https://power.larc.nasa.gov/",
    },
]


def render_references_tab() -> None:
    st.header("Tab 6 · References & Data Sources")
    st.caption(
        "Complete directory of verified public datasets, peer-reviewed research and review papers, "
        "and deterministic agronomic standards/equations used across this Soil Intelligence platform."
    )

    o1, o2 = st.columns(2)
    with o1:
        st.info(
            "**Objective:** Provide full scientific provenance for every dataset, ML algorithm, biological indicator, "
            "and rule-based calculation displayed across Tabs 1–5."
        )
    with o2:
        st.info(
            "**Verification Policy:** Every BioProject accession, Zenodo archive, DOI link, and official agronomic formula "
            "listed here is directly linked to actual project data or verified external standards—with zero invented citations."
        )

    mod_filter = st.selectbox(
        "Filter References by Soil Intelligence Module",
        [
            "All Modules",
            "Tab 1 · Soil Microbiome",
            "Tab 2 · Soil Spectroscopy",
            "Tab 3 · Punjab",
            "Tab 4 · Compute Soil Profile",
        ],
        key="ref_mod_filter",
    )

    def _matches(val: str) -> bool:
        if mod_filter == "All Modules":
            return True
        key = mod_filter.split("·")[0].strip()
        return key in val or mod_filter in val

    st.subheader("1. Datasets & Direct Download Sources")
    ds_rows = [r for r in DATASETS if _matches(r["Module"])]
    st.dataframe(
        pd.DataFrame(ds_rows),
        width="stretch",
        hide_index=True,
        column_config={"Link": st.column_config.LinkColumn("Dataset URL")},
    )

    st.subheader("2. Peer-Reviewed Research & Review Papers")
    paper_rows = [r for r in PAPERS if _matches(r["Module"])]
    st.dataframe(
        pd.DataFrame(paper_rows),
        width="stretch",
        hide_index=True,
        column_config={"DOI Link": st.column_config.LinkColumn("DOI Reference")},
    )

    st.subheader("3. Official Equations, Thresholds & Computational Rules (Rule-Based Calculations)")
    std_rows = [r for r in STANDARDS_AND_RULES if _matches(r["Module"])]
    st.dataframe(
        pd.DataFrame(std_rows),
        width="stretch",
        hide_index=True,
        column_config={"Source URL": st.column_config.LinkColumn("Official Source")},
    )

    with st.expander("Detailed Citation Notes (Including All 8 SHAP Microbial Taxa References)"):
        st.markdown(
            """
- **Continental Soil pH Microbiome Basis**: Lauber et al. (2009), *Applied and Environmental Microbiology*, `https://doi.org/10.1128/AEM.00335-09`
- ***Agromyces***: Takeuchi & Hatano (2001), *Int. J. Syst. Evol. Microbiol.*, `https://doi.org/10.1099/00207713-51-4-1529`
- ***Luteitalea***: Vieira et al. (2017), *Int. J. Syst. Evol. Microbiol.*, `https://doi.org/10.1099/ijsem.0.001827`
- ***Novosphingobium***: Kämpfer et al. (2015), *Int. J. Syst. Evol. Microbiol.*, `https://doi.org/10.1099/ijs.0.070375-0`
- ***Pseudarthrobacter***: Kamaruzaman et al. (2025), *AIP Conference Proceedings*, `https://doi.org/10.1063/5.0259299`
- ***Nitrospira***: Han et al. (2018), *Soil Biology and Biochemistry*, `https://doi.org/10.1016/j.soilbio.2018.05.033`; Zhao et al. (2025), *iMeta*, `https://doi.org/10.1002/imt2.271`
- ***Geodermatophilus***: Jin et al. (2013), *Int. J. Syst. Evol. Microbiol.*, `https://doi.org/10.1099/ijs.0.048892-0`
- ***Solirubrobacter***: An et al. (2011), *Int. J. Syst. Evol. Microbiol.*, `https://doi.org/10.1099/ijs.0.028431-0`
- ***Ensifer***: Pourbabaee et al. (2021), *Rhizosphere*, `https://doi.org/10.1016/j.rhisph.2021.100305`
"""
        )
