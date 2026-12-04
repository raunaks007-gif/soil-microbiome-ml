# Soil Intelligence — Simple Guide & Project README

An easy-to-use Soil & Crop Machine Learning app built with Streamlit. It checks data quality first, keeps test locations strictly separate from training locations so accuracy scores stay honest, and explains every result in plain English.

## The 5 Tabs Inside the App

1. **Tab 1: Soil Microbiome Model (`pages_ext/microbiome.py`)**
   - Uses the verified 8-study, `510`-sample SILVA 138.1 multi-rank harmonized cohort (`pH 3.56–10.00`) or your own uploaded CSV (`data_ext/harmonized/verified_soil_microbiome_pH_510.csv` & `data_ext/sample/sample_microbiome.csv`).
   - Strictly excludes non-microbial columns (`pH`, `SOC`, `N`, `P`, `K`, GPS, `study_id`, `sample_id`), compares `log1p`, `CLR`, `relative_abundance`, and raw transforms, evaluates both Reference Holdout (`ExtraTrees`, `Test R² = 0.9618`) and 8-Study Unseen-Lab LOSO (`PLSR`, `LOSO R² = 0.7698`), flags out-of-distribution inputs, and reports Top-20 SHAP microbial features cleanly.
2. **Tab 2: Soil Spectroscopy Model (`pages_ext/spectroscopy.py`)**
   - Upload dried soil light-scan CSVs (Vis-NIR / MIR wavelengths) or try the built-in global soil scan library (`OSSL`).
   - Cleans noisy curves (`Absorbance`, smoothing, `SNV`, `MSC`, slopes) and predicts **pH, organic carbon, sand, and clay** much faster than wet-lab chemical testing.
3. **Tab 3: Punjab Soil ML Mapping (`pages_ext/punjab_mapping.py`)**
   - Upload CSV, GeoJSON, or Zipped Shapefiles (`.zip`) or explore `1,410` Punjab Ajnala Soil Health Cards (`750` GPS spots).
   - Prevents the same GPS coordinate from appearing in both training and test sets, draws an interactive OpenStreetMap showing **Observed**, **Predicted**, **Interpolated**, and **Missing data** zones clearly.
4. **Tab 4: Compute Soil Profile (`pages_ext/soil_profile.py`)**
   - Type soil test numbers, paste a Punjab Soil Health Card report, or upload a CSV (`pH, EC, OC, N, P, K, moisture, sand, silt, clay, bulk_density`).
   - Checks that sand + silt + clay add up cleanly, identifies soil texture (`Loam`, `Sandy Loam`, etc.), ranks suitable crops, and builds downloadable Markdown / JSON / CSV reports.
5. **Tab 5: Model Performance & Comparison (`pages_ext/model_performance.py`)**
   - Compares every Original vs. Improved model directly from saved real test files (`outputs/reports/model_registry.json`, `outputs/predictions/*.csv`, and `results/tables/*.csv`) with zero made-up scores.

## Ready-Made Sample Files

Look inside `data_ext/sample/` for ready-to-upload examples:
- `sample_microbiome.csv`
- `sample_spectroscopy.csv`
- `sample_punjab_mapping.csv` and `sample_punjab_mapping.geojson`
- `sample_soil_profile.csv`

## How to Run Locally

```bash
# 1. Install packages (Python 3.11)
pip install -r requirements.txt

# 2. (Optional) Re-build harmonized 8-study dataset & retrain Microbiome pH v3.0 models
MPLCONFIGDIR=/tmp/mpl python scripts_ext/train_microbiome_ph_v3.py

# 3. Predict soil pH from any genus or multi-rank CSV with the saved v3.0 pipeline
MPLCONFIGDIR=/tmp/mpl python -c "import pandas as pd; from src_ext.microbiome_ph_predict import predict_soil_ph_from_microbiome; res = predict_soil_ph_from_microbiome(pd.read_csv('data_ext/sample/sample_microbiome.csv')); print(res.predictions[:3])"

# 4. Run all automated checks (including frozen integrity checks)
MPLCONFIGDIR=/tmp/mpl python -m pytest tests/ tests_ext/ -v

# 5. Start the web app
streamlit run app/app.py --server.port 8501
```

## Uploading New Datasets (Schema Guidelines)

1. **Tab 1 — Microbiome CSV (`sample_microbiome.csv`)**
   - Required microbial predictors: Genus/species/family abundance counts or relative abundances (non-negative numbers).
   - Recommended grouping column for unbiased validation: `study_id` (or `batch` / `site_id`).
   - Target column for training: `pH` (or any soil target). Non-microbial chemistry/GPS columns (`SOC, N, P, K, EC, latitude, longitude`) are **automatically excluded** from microbiome predictors to prevent leakage.
2. **Tab 2 — Spectroscopy CSV (`sample_spectroscopy.csv`)**
   - Wavelength columns (`scan_visnir.350_ref..`, `scan_mir.600_abs..`, or numeric `400..2500`) + reference lab target (`pH`, `OC_pct`, `clay_pct`, `sand_pct`).
3. **Tab 3 — Geospatial CSV / GeoJSON / Shapefile `.zip` (`sample_punjab_mapping.csv`)**
   - Valid `latitude`, `longitude`, optional `district`/`block`/`village`, and mapped soil values (`pH`, `EC`, `OC`, `P`, `K`).
4. **Tab 4 — Soil Profile CSV (`sample_soil_profile.csv`)**
   - Any subset of `pH, EC, OC, N, P, K, moisture, sand, silt, clay, bulk_density` (validated for unit bounds and `sand + silt + clay ≈ 100%`).
