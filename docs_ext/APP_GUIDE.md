# Dashboard & Extension User Guide (`app/app.py`)

## Running Locally
```bash
./.mamba/env/bin/python -m streamlit run app/app.py --server.port 8501
```
Then open `http://localhost:8501` in your browser.

## Tab-by-Tab Guide
1. **Tab 1 — Results & Visuals:**
   - Dynamically reads all benchmark tables (`model_comparison.csv`, `per_study_performance.csv`, `permanova_results.csv`, `permutation_test.csv`, `shap_top20_genera.csv`, `pooled_regression_metrics.csv`, `sensitivity_centered_clr_setC.csv`, `verdict.txt`) and displays interactive Plotly charts alongside all 7 saved publication PNGs in `results/figures/` and the Model Card.
2. **Tab 2 — Microbiome → pH Class (`src_ext/microbiome_predict.py`):**
   - Upload a genus-count `.csv` (rows = samples, columns = bacterial genera, first column = `sample_id`, raw read counts `>= 5,000` reads/sample and `>= 30%` overlap with the 288 training genera).
   - Includes **1-click demo buttons**:
     - *Load Cohort Sanity Demo*: demonstrates predictions on 2 cohort samples (explicitly labeled as non-held-out sanity check) and inspects Top-20 SHAP biomarker genera abundance.
     - *Load OOD Extreme Demo*: demonstrates the red Out-of-Distribution alert (`Aitchison distance > 34.36`).
3. **Tab 3 — Soil Profile & Crop Suitability (`src_ext/soil_profile.py`, `src_ext/climate.py`, `src_ext/crops.py`, `src_ext/shc_parser.py`):**
   - Optional **Soil Health Card Quick Import** parses pasted `pH`, `EC`, `OC`, `N`, `P`, `K` text or 2-line CSV snippets into the form.
   - Computes rule-based **Soil Quality Index (SQI, 0–100)** from verified ICAR-IISS Soil Health Card limits (`config_ext/soil_ratings.yaml`). Unverified micronutrients (`S`, `Zn`, `Fe`, `Cu`) show `"no rating available"`.
   - Fetches optional **NASA POWER (1981–2020)** climatology (cached in `results_ext/climate_cache/`) with manual fallback.
   - Evaluates 7 crops (`wheat`, `rice`, `maize`, `cotton`, `sugarcane`, `mustard`, `potato`) against verified **FAO EcoCrop** (`pH`, `annual_rainfall`, `temperature`) and **FAO Annex 1** (`ECe`) thresholds (`config_ext/crop_requirements.yaml`), keeping unverified `OC`/`N`/`P`/`K` parameters explicitly labeled `"unknown (no range)"`.

## Deploying on Streamlit Community Cloud
1. Ensure root `requirements.txt` and `models/`, `results/`, `data/processed/`, `config_ext/`, `src/`, `src_ext/`, `app/` are pushed to GitHub.
2. On https://share.streamlit.io/, select repository `raunaks007-gif/soil-microbiome-ml`, branch `main`, main file `app/app.py`, and **Python `3.11`** in Advanced settings.

4. **Tab 4 — Vis-NIR Spectroscopy ML (`src_ext/visnir_predict.py`):**
   - Uses OSSL `ICRAF_ISRIC v1.3` (`4,073` profiles, `50` Indian soil samples held out for evaluation) trained in `scripts_ext/train_visnir_model.py`.
   - Upload a `350–2500 nm` Vis-NIR reflectance CSV or click **Load Real Indian Soil Vis-NIR Demo (3 samples)** to predict `pH`, `OC %`, `Sand %`, and `Clay %` with SNV OOD alerts and a **Send Sample 1 → Tab 3** button.
5. **Tab 5 — Punjab Spatial Soil Map (`src_ext/punjab_spatial.py`):**
   - Uses `1,410` anonymized `soilhealth.dac.gov.in` Soil Health Cards across `10` villages in Ajnala block (Amritsar, Punjab), with a `5.0 km` spatial OOD guardrail, interactive village map, and **Send Spatial Soil Profile → Tab 3**.
