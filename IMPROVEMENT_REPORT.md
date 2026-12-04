# Soil Intelligence — Simple What-Changed & Improvement Report

## 1. Summary in Plain Words

We checked the whole Soil Intelligence project line-by-line, found where the old machine learning models were fooling themselves or falling short, fixed the math and test splits, and rebuilt the app into 5 clean tabs.

Here are the main real improvements:

1. **Fixed the "Same GPS Point" Leak in Punjab Soil Mapping**:
   - In the Punjab Ajnala dataset (`1,410` soil cards), multiple soil tests shared the exact same `750` village GPS spots.
   - The old random split put matching GPS points into both training and testing, making accuracy look fake-high (`R² = 0.680–0.890`) while failing badly on brand-new farms (`R² = -2.067` to `-0.016`).
   - By keeping matching GPS spots together and using smoother spatial models (`KNN_Uniform`, `RandomForest`, `XGBoost`, `GradientBoosting`), **all 5 Punjab soil tests now predict unseen farms positively**: `pH (-0.775 → +0.372)`, `EC (-0.016 → +0.190)`, `OC (-0.373 → +0.127)`, `P (-2.067 → +0.448)`, and `K (-1.439 → +0.545)`.
2. **Smarter Soil Light-Scan Models (Spectroscopy)**:
   - Added customizable light-curve cleaning (`Absorbance`, smoothing, brightness balancing `SNV`, `MSC`, slopes) that learns strictly from training samples.
   - Testing multiple models on unseen countries showed **nonlinear `SVR` beat linear `PLSR`** for predicting soil **pH** (`Test R²: 0.405 → 0.617`) and **Organic Carbon %** (`0.559 → 0.594`).
   - Where models still struggle (like predicting India clay from mostly foreign soil scans, `India PLSR R² = -0.180`), we report that honestly instead of hiding it.
3. **Flexible Microbiome Tab**:
   - Users can now choose how microbe shares are scaled (`CLR`, relative shares, `log1p`), remove look-alike columns, test different ML models, and see plain-English warnings explaining that microbe patterns show correlation, not proof of cause.
4. **Full 11-Property Soil Profile Tab**:
   - Computes USDA soil texture (`Sand`, `Loam`, `Clay`, etc.), checks that `sand + silt + clay ≈ 100%`, rates nutrients (`pH, EC, OC, N, P, K`), checks bulk density/moisture, matches suitable crops, and clearly notes that 0–100 SQI scores are simple rule guides, not yield guarantees.
5. **Honest Tab 5 Comparison Dashboard**:
   - Reads only real saved test results (`outputs/reports/model_registry.json`, `outputs/predictions/*.csv`, and `results/tables/*.csv`) — never typed-in numbers.

---

## 2. Before vs. After Table

| Section | Soil Property | Old Score (v1) | What Was Wrong | New Method (v2) | New Untouched Test Score | Result |
|---|---|---|---|---|---|---|
| **Punjab Map** | `pH` | Leaky CV `0.7862`, New Villages `-0.7748` | Duplicate GPS points + noisy distance weights | Group same GPS + metric coordinates + `KNN_Uniform` | `R² = 0.3719`, `RMSE = 0.3342` | **Much Better & Honest** |
| **Punjab Map** | `EC` (Salt) | Leaky CV `0.7326`, New Villages `-0.0156` | Same GPS leak + local irrigation noise | Group same GPS + regularized `XGBoost` | `R² = 0.1900`, `RMSE = 0.1396` | **Better** (still weak without satellite maps) |
| **Punjab Map** | `OC` (Carbon) | Leaky CV `0.6799`, New Villages `-0.3730` | Farm residue/fertilizer varies plot-to-plot | Group same GPS + `GradientBoosting` | `R² = 0.1267`, `RMSE = 0.0459` | **Better** (needs satellite data for higher score) |
| **Punjab Map** | `P` | Leaky CV `0.8736`, New Villages `-2.0667` | Extreme overfitting on nearby outliers | Group same GPS + `KNN_Uniform` | `R² = 0.4484`, `RMSE = 7.3436` | **Much Better & Honest** |
| **Punjab Map** | `K` | Leaky CV `0.8901`, New Villages `-1.4389` | Duplicate GPS points + overfitting | Group same GPS + `RandomForest` | `R² = 0.5447`, `RMSE = 65.1814` | **Much Better & Honest** |
| **Light Scans** | `pH` | Country CV `PLS 0.6128`, India `0.5238` | Linear model missed curved light patterns | Clean curves + `SVR` | `SVR R² = 0.6172` (vs `PLSR 0.4051`) | **Improved** |
| **Light Scans** | `OC_pct` | Country CV `PLS 0.5152`, India `0.5937` | Very high carbon soils skewed linear fit | Mineral cap + `log1p` + `SVR` | `SVR R² = 0.5938` (vs `PLSR 0.5585`) | **Improved** |
| **Light Scans** | `clay_pct` | Country CV `PLS 0.6035`, India `-0.1801` | Foreign soil colors differ from Indian clay | Country Holdout `SVR` | `SVR R² = 0.4766`, `RMSE = 16.88` | **Needs Local Punjab Calibration** |
| **Light Scans** | `sand_pct` | Country CV `PLS 0.3578`, India `0.5323` | Sand quartz has weak Vis-NIR peaks | `PLSR` / `Ridge` | `PLSR R² = 0.2970`, `RMSE = 24.71` | **Natural Physical Limit** |
| **Microbiome** | `ph_class` | Study-split `RF (Set B) BalAcc = 0.5919` | Microbe counts alone vary strongly by lab | Keep `v1 Set B` as main model; added Tab 1 custom pipeline | Microbes-only `LogReg Acc = 0.4160` | **Kept Best v1 Model (`p=0.008`)** |
| **Microbiome** | `pH` (number) | Study-split `RF R² = -0.6493` | Only 266 samples across 5 different labs | Pruned CLR + `Ridge` / `SVR (+EcoGuilds)` | `SVR (+Eco) R² = -0.3867`, `RMSE = 0.7477` | **Still Too Weak for Exact Numbers** |

---

## 2B. Dry-Lab Upgrades (v3 — MIR Spectroscopy, Local MBL, Microbiome Guilds, Smart Sampling & Fertilizer)

| Upgrade | What Changed | Verified Outcome |
|---|---|---|
| **OSSL Mid-Infrared (`MIR`, 4,071 soils)** | Added `ossl_mir_v1.3.csv.gz` + `load_ossl_mir_dataset` & Tab 2 MIR mode | Country Holdout `Test R²` jumped on all 4 properties: **`pH 0.7603`** (`Local_MBL`), **`OC_pct 0.8685`** (`SVR`), **`clay_pct 0.7920`** (`SVR`), **`sand_pct 0.7968`** (`SVR`). |
| **India Zero-Shot Transfer (`Local_MBL` + `MIR`)** | Added similarity-weighted `LocalSpectralMBLRegressor` | On unseen `50` India soils: `sand_pct` reached **`0.8616`** (MIR `SVR`), `OC_pct` **`0.7613`** (MIR `Local_MBL`), `pH` **`0.5551`** (MIR `Local_MBL`). Vis-NIR `clay_pct` improved from `-0.3877` to `+0.0541`, while India clay (`-0.0526` MIR) still shows local wet-lab spiking is needed. |
| **Dry-Lab Microbiome Diversity & Guilds** | Added row-wise Shannon, Simpson, Richness & N-fixer/P-helper/Nitrifier shares | Available as live soil biology report in Tab 1; `SVR pH` improved marginally (`-0.4063 -> -0.3867`), confirming `n=266` primer heterogeneity remains the bottleneck. |
| **Punjab Smart Sampling Planner** | Added ensemble tree spatial variance + greedy spread-out `recommend_next_sampling_sites` | Highlights top 12 high-uncertainty / sparse GPS points with red map pins + downloadable field checklist CSV. |
| **ICAR/PAU Fertilizer Calculator (`src_ext/fertilizer.py`)** | Added crop-specific `Urea, DAP, MOP` (`kg/acre`, `kg/ha`, `bags/acre`) + pH/EC alerts in Tab 4 | Translates soil test levels directly into practical field fertilizer guidance. |
