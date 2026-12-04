# Technical Audit Report: Soil Intelligence ML Platform

**Audit Date:** 2026-12-03  
**Project Root:** `/Users/ankursharma/Desktop/freellmapi/ML Model`  
**Scope Inspected:** All pipeline scripts (`scripts/`, `scripts_ext/`), feature & validation code (`src/`, `src_ext/`), configs (`config/`, `config_ext/`), models (`models/`, `models_ext/`), datasets (`data/processed/`, `data_ext/`), Streamlit app (`app/app.py`), saved results (`results/tables/`), dependencies (`requirements.txt`, `environment.yml`), and tests (`tests/`, `tests_ext/`).

---

## Executive Inventory of Existing System

- **Installed Core Stack:** Python `3.11.18`, `numpy 2.4.6`, `pandas 3.1.2`, `scikit-learn 1.9.1`, `scipy 1.17.1`, `xgboost 3.4.2`, `shap 0.51.0`, `plotly 7.2.0`, `streamlit 1.68.0`, `joblib 1.6.0`. (`lightgbm`, `folium`, `geopandas` are not installed.)
- **Frozen v1 Research Pipeline (`_frozen_v1/`, verified by `72` SHA-256 checks):**
  - 5 Indian 16S rRNA studies (`n = 268` raw, `266` QC-passing `>= 5,000` reads, `1,148` raw genera → `288` prevalent genera).
  - Target = Soil `pH` (`6.82–10.00`) because `SOC` qualified in only `2` studies (`n = 55`).
  - Nested 5-study LOSO: `Set B (Microbiome) + RandomForest` balanced accuracy `0.5919 ± 0.3538`, permutation `p = 0.0647` (not significant at $\alpha = 0.05$), beaten by `Set A (lat, lon, is_rhizosphere) + LogisticRegression` (`0.6735 ± 0.2600`). Pooled continuous `pH` regression yielded negative $R^2$ (`-0.2774` to `-1.1368`). PERMANOVA showed `study_id` batch effect $R^2 = 0.3493$ vs `pH_class` $R^2 = 0.0864$.
- **Extension Models & App (`app/app.py`, `src_ext/`, `scripts_ext/`, `models_ext/`):**
  - Vis-NIR Spectroscopy (`data_ext/ossl_icraf/`, OSSL `ICRAF_ISRIC v1.3`, `4,073` soil profiles, `1,076` bands `350–2500 nm`, `50` Indian held-out samples).
  - Punjab Spatial SHC (`data_ext/punjab_shc/punjab_amritsar_shc.csv`, `1,410` unique `sample_no` records across `10` Ajnala villages, Amritsar, `750` unique `(lat, lon)` points).
  - Rule-based Soil Health Card + FAO EcoCrop / Annex 1 calculator (`src_ext/soil_profile.py`, `src_ext/crops.py`, `src_ext/climate.py`).

---

## Six Major Problems Identified in the Existing Implementation

### Problem 1: Spatial Coordinate-Replicate Data Leakage in Punjab Spatial CV
1. **Problem identification:** The `Within-Block 5-Fold CV` metrics (`R² = 0.680–0.890`) in the Punjab spatial model suffer from coordinate-replicate leakage caused by random `KFold` splitting over repeated GPS locations.
2. **Evidence from existing code & data:**
   - Inspection of `data_ext/punjab_shc/punjab_amritsar_shc.csv` reveals `1,410` unique Soil Health Card IDs distributed across only **`750` unique `(latitude, longitude)` coordinates** (e.g., `5` samples at `31.740207, 74.814912` in Adliwala; multiple `3–4`-sample clusters across villages).
   - `scripts_ext/train_punjab_spatial.py` (lines 40–47) runs `KFold(n_splits=5, shuffle=True, random_state=42)` with `KNeighborsRegressor(n_neighbors=15, weights="distance")`.
3. **Why it affects model performance:** When two Soil Health Cards share exact GPS coordinates and one falls into training while its replicate falls into validation, distance equals `0.0`, so `weights="distance"` copies the neighbor label nearly verbatim—severely overstating real generalization to unsampled fields (`Unseen-Village R²` drops to `-0.016` to `-2.067`).
4. **Root cause:** Row-wise random splitting (`KFold`) on geospatial survey replicates without grouping by coordinate or spatial block, combined with using inverse-distance weighting (`1/d`) where `d = 0` occurs across replicates.
5. **Proposed technical solution:**
   - Group all samples sharing identical `(latitude, longitude)` into a canonical `coord_group_id` (and also construct spatial grid blocks `lat_bin × lon_bin`).
   - Reserve an untouched final spatial test split (`20%` grouped by `coord_group_id` / spatial block) and run `GroupKFold` across coordinate groups and spatial blocks for tuning/model selection.
   - Benchmark `DummyRegressor`, `KNeighborsRegressor(weights="uniform")` & `distance`, `RandomForestRegressor`, `ExtraTreesRegressor`, `GradientBoostingRegressor`, `XGBRegressor`, and Ordinary/Gaussian-Process spatial interpolation (`GaussianProcessRegressor` with Matern/RBF kernel).
6. **Implementation strategy:** Build `src_ext/geospatial_pipeline.py` and retrain via `scripts_ext/train_punjab_spatial.py`, preserving original leaky metrics alongside corrected spatial-grouped and unseen-village metrics for honest comparison in Tab 5.
7. **Verification method:** Automated unit test (`tests_ext/test_mapping.py` / `test_evaluation.py`) verifying zero `(latitude, longitude)` overlap between train, CV validation, and untouched test sets, plus deterministic comparison showing corrected $R^2$/RMSE vs original leaky CV.

---

### Problem 2: Absence of Untouched Final Test Sets, Standardized Pipelines, and Prediction/Residual Persistence
1. **Problem identification:** The extension models (`models/final_rf_model.joblib`, `models_ext/visnir_models.joblib`, `models_ext/punjab_spatial.joblib`) lack standardized Scikit-learn `Pipeline` encapsulation, untouched holdout test prediction logs, residual diagnostics, and centralized evaluation history.
2. **Evidence from existing code:**
   - `scripts_ext/train_punjab_spatial.py` fits on 100% of rows (`est.fit(coords_rad, y)` line 56) without reserving an untouched holdout test set or persisting `y_true` vs `y_pred` arrays.
   - `scripts_ext/train_visnir_model.py` prints `CountryCV` and `India` summary scalars into `visnir_meta.json`, but drops per-sample `y_true`, `y_pred`, residuals, feature importances, and training duration—making actual-vs-predicted plots, residual distributions, and version-over-version comparisons impossible in the UI.
   - `scripts_ext/train_final_model.py` builds features manually outside an end-to-end `sklearn.pipeline.Pipeline` and omits uncertainty intervals.
3. **Why it affects model performance & scientific credibility:** Without untouched test predictions saved per run, users cannot inspect residual bias, heteroscedasticity, or outliers, and improvements across model versions cannot be audited quantitatively.
4. **Root cause:** Ad-hoc per-script persistence saving only summary scalars instead of a unified training, validation, and model-registry evaluation contract.
5. **Proposed technical solution:** Implement `src_ext/model_evaluation.py` and `src_ext/model_registry.py` storing structured run records (model version, dataset ID, features, preprocessing, hyperparameters, CV method, CV metrics, untouched test metrics, `y_true`/`y_pred` samples, residuals, training time) under `outputs/reports/model_registry.json` and `outputs/plots/` / `outputs/predictions/`.
6. **Implementation strategy:** Refactor all model training routines to wrap preprocessing + estimators inside Scikit-learn `Pipeline` objects (`fit` strictly on training folds), evaluate on untouched holdout splits, and log both original baseline and improved model runs into the registry.
7. **Verification method:** Run `tests_ext/test_evaluation.py` asserting that every analytical module writes valid schema-compliant evaluation records, actual vs predicted lengths match untouched test sets, and `R²`/`Adjusted R²`/`MAE`/`MSE`/`RMSE` match `sklearn.metrics`.

---

### Problem 3: Rigid Spectral Preprocessing and Under-Explored Estimators in Vis-NIR Modeling (`Clay` India Failure)
1. **Problem identification:** The Vis-NIR spectroscopy model (`scripts_ext/train_visnir_model.py`) uses only two fixed spectral modes (`abs+sg1` and `snv_refl`) and only two linear estimators (`PLSRegression`, `Ridge`), failing on Indian `clay_pct` (`India R² = -0.1801, RMSE = 12.02%`) and providing no user-configurable preprocessing or uncertainty estimation.
2. **Evidence from existing code:**
   - `scripts_ext/train_visnir_model.py` lines 96–101 hardcode candidate lists of `PLS_20`, `PLS_25`, `PLS_30`, and `Ridge_10`; Multiplicative Scatter Correction (`MSC`), second derivatives, polynomial detrending, `SVR`, `RandomForest`, `ExtraTrees`, `GradientBoosting`, and `XGBoost` are absent.
   - `src_ext/visnir_predict.py` ignores uploaded spectral configuration and returns point predictions without uncertainty intervals or wavelength importance.
3. **Why it affects model performance:** Light scattering differences between scanners and mineralogy (e.g., Indian alluvial/Vertisol vs African/Latin American profiles in `ICRAF_ISRIC`) require testing `MSC`, `detrend`, derivative orders, and non-linear/kernel models (`SVR`, tree ensembles) under strict country-grouped CV, plus exposing bootstrap/residual uncertainty when transfer degrades.
4. **Root cause:** Single-pass scripting with non-modular spectral transformations outside `sklearn.base.BaseEstimator` / `TransformerMixin`.
5. **Proposed technical solution:** Build `src_ext/spectroscopy_pipeline.py` with configurable `SpectralPreprocessor` (`Savitzky-Golay`, `SNV`, `MSC`, `1st/2nd derivative`, `detrend`, `StandardScaler`), systematic grouped-CV benchmarking across `PLSR`, `Ridge`, `ElasticNet`, `SVR`, `RandomForest`, `ExtraTrees`, `GradientBoosting`, `XGBoost`, and quantile/residual prediction intervals + PLS regression-coefficient / permutation wavelength importance.
6. **Implementation strategy:** Integrate configurable preprocessing + training/inference into Tab 2 (`Soil Spectroscopy Model`) while updating the default OSSL models only where `CountryCV` and independent test performance genuinely improve (retaining honest failures if `Clay` remains hard to transfer).
7. **Verification method:** `tests_ext/test_preprocessing.py` and `tests_ext/test_models.py` confirming zero cross-sample leakage in `MSC` (reference spectrum fitted on training fold only!), valid `PLSR`/`SVR`/`ET` CV improvements, and accurate wavelength detection.

---

### Problem 4: Inflexible Microbiome Pipeline Tied Exclusively to 288 `pH`-Class Features
1. **Problem identification:** Tab 2 (`src_ext/microbiome_predict.py`) can only score a frozen 3-class `RandomForest` expecting `>= 30%` of the 288 `SILVA` training genera (`pH` tertiles only), offering no dynamic preprocessing, regression/target choice, PCA/correlation filtering, or comparison of improved leakage-free feature selectors on the real 266-sample cohort.
2. **Evidence from existing code:**
   - `src_ext/microbiome_predict.py` lines 69–72 hardcode `_training_genera` and `_model` at module import time; `_meta["feature_set"] == "B"` uses all `288` correlated genera (`p = 288 > n = 266`) without variance/correlation pruning or dimensionality reduction.
   - `scripts/phase5_models.py` evaluated `LogisticRegression`, `RandomForest`, `XGBoost`, `Ridge`, but omitted `ExtraTrees`, `ElasticNet`, `SVR`, `PLS`, and nested `SelectKBest` / `PCA` compression in the `p > n` regime.
3. **Why it affects model performance:** With `p = 288` noisy sparse taxa and `n = 266` samples across 5 studies (`study_id R² = 0.3493`), unpruned `RandomForest` trees overfit study-specific taxa (`balanced accuracy = 0.5919 ± 0.3538`, continuous pooled `pH R² = -0.6493`).
4. **Root cause:** Lack of a generalized, leakage-safe `MicrobiomePipeline` supporting dynamic dataset upload, configurable compositional normalizations (relative abundance, `log1p`, `CLR`), correlation pruning, optional `PCA`, and target-driven regression/classification.
5. **Proposed technical solution:** Keep frozen `v1` artifacts untouched (`tests_ext/test_frozen_artifacts.py`), build `src_ext/microbiome_pipeline.py` supporting both (a) benchmarking genuinely improved leakage-safe pipelines (e.g., ElasticNet/ExtraTrees/top-K/PCA under 5-study LOSO + untouched fold verification) and (b) interactive upload → validate → configure → train/predict → SHAP/permutation explanation → download on any user microbiome CSV.
6. **Implementation strategy:** Power redesigned **Tab 1: Soil Microbiome Model** with `microbiome_pipeline.py`, comparing original `v1` LOSO vs newly evaluated models honestly in Tab 5.
7. **Verification method:** `tests_ext/test_preprocessing.py` and `tests_ext/test_models.py` testing CLR/relative abundance/log1p transforms, zero target leakage, duplicate/NaN handling, and dynamic regression/classification runs.

---

### Problem 5: Inadequate Input Validation, Unit Safety, and Soil Texture / Composite Score Integrity
1. **Problem identification:** Soil validation across `src_ext/soil_profile.py` and `src_ext/shc_parser.py` lacks unit-scale mismatch checks, soil texture (`Sand + Silt + Clay = 100%`) validation, `Moisture` and `Bulk density` support, USDA textural classification, and proper scientific caveats on custom composite scores.
2. **Evidence from existing code:**
   - `src_ext/soil_profile.py` lines 163–173 compute an equal-weighted mean (`weighted_sum / weight_sum`) across whichever subset of `{pH, EC, OC, N, P, K}` is entered and displays `"Soil Quality Index"` without checking `Sand + Silt + Clay` consistency, bulk density (`0.6–2.0 g/cm³`), moisture, or unit scales (`OC g/kg` vs `%`, `EC µS/cm` vs `dS/m`).
   - `app/app.py` Tab 3 has no fields for `Sand`, `Silt`, `Clay`, `Moisture`, or `Bulk density`, and lacks radar/distribution visuals.
3. **Why it affects model performance & interpretability:** Entering `OC = 5.2` when lab reported `5.2 g/kg` (`0.52%`) or `EC = 320 µS/cm` (`0.32 dS/m`) flips Soil Health Card ratings from Low/Normal to High/Saline; unequal parameter subsets distort custom composite scores.
4. **Root cause:** Minimal rule prototype built around only 6 SHC inputs without a centralized `data_validation.py` layer or texture triangle classifier.
5. **Proposed technical solution:** Create `src_ext/data_validation.py` (unit anomaly warnings, `Sand+Silt+Clay` tolerance check `95–105%`, missingness/duplicate/IQR outlier detection, coordinate validation) and `src_ext/soil_profile_engine.py` (USDA 12-class texture classification, full 11+ parameter profile, radar & bar charts, explicit labeling distinguishing documented ICAR/FAO ratings from custom unweighted indicator summaries).
6. **Implementation strategy:** Wire `soil_profile_engine.py` and `data_validation.py` into **Tab 4: Compute Soil Profile** and all CSV upload pipelines across Tabs 1–3.
7. **Verification method:** `tests_ext/test_data_validation.py` testing unit-scale detection, invalid texture sums (`e.g. 60+60+10`), out-of-bounds coordinates, duplicates, empty CSVs, and missing-parameter preservation (`no silent imputation with fake values`).

---

### Problem 6: Fragmented Dashboard Architecture, Cross-Tab Coupling Bugs, and Missing Performance Comparison Hub
1. **Problem identification:** The current `app/app.py` (over 1,000 lines in one file) mixes UI layout with ad-hoc evaluation metadata, uses a tab ordering inconsistent with the requested 5-tab platform, omits GeoJSON/Shapefile upload in Punjab mapping, lacks standardized workflow steps & scientific explanation sections on all analytical tabs, and has no centralized **Model Performance & Comparison** tab tracking original vs. improved runs.
2. **Evidence from existing code:**
   - `app/app.py` renders `Results & Visuals` as Tab 1, `Microbiome` as Tab 2, `Soil Profile` as Tab 3, `Vis-NIR` as Tab 4, and `Punjab Spatial` as Tab 5.
   - `app/app.py` lines 520–539 required a `_pending_soil_updates` rerun workaround because Tab 3 appeared before Tabs 4–5 in script order.
   - Only `CSV` upload exists in `tab5_punjab_spatial` (`GeoJSON` and `Shapefile .zip` are unsupported), and there is no model comparison chart, residual plot suite, learning curve selector, or Original-vs-Improved accuracy report reading from a unified registry.
3. **Why it affects reliability & usability:** Monolithic UI code hides model uncertainty, mixes raw vs interpolated regional data without clear visual labels, and makes side-by-side model auditing hard for a reviewer or professor.
4. **Root cause:** Incremental extension of a 3-tab prototype into 5 tabs without decomposing into `pages_ext/` UI modules, `src_ext/` ML pipelines, and a centralized `model_registry.py`.
5. **Proposed technical solution:** Re-architect the UI into clean modular components (`pages_ext/microbiome.py`, `pages_ext/spectroscopy.py`, `pages_ext/punjab_mapping.py`, `pages_ext/soil_profile.py`, `pages_ext/model_performance.py`) invoked by `app/app.py` (and root `app.py` alias), enforcing the 10-step analytical workflow (`UPLOAD → PREVIEW → VALIDATE → CONFIGURE → RUN → RESULTS → DOWNLOAD → WHY WE USE IT + LIMITATIONS`) and populating **Tab 5: Model Performance & Comparison** strictly from `outputs/reports/model_registry.json`.
6. **Implementation strategy:** Complete Phase 3–5 ML pipeline & evaluation upgrades first so Tab 5 renders genuine evaluated baselines, improved runs, residuals, feature importances, and model history.
7. **Verification method:** End-to-end `AppTest` integration suite (`tests_ext/test_app_smoke.py`) + live `http://localhost:8501` verification covering all 5 tabs, uploads, invalid inputs, downloads, map rendering, and non-hardcoded metrics check.

---

## Section 7 · Phase 2A Microbiome Underprediction Investigation (`Train=55, Test=5, R²=-54.6165`)

During Phase 2 inspection of the `sample_microbiome.csv` run reporting `Train=55, Test=5, Raw=40, Used=49, CV R²=-3.1195, Test R²=-54.6165, RMSE=1.8733, MAE=1.8583` (observed test `pH 8.37–9.05`, predicted `6.7–7.2`), exact code & dataset tracing confirmed five root causes:

1. **Study-Skewed 60-Row Sample Split**: `sample_microbiome.csv` originally took `.head(60)` of the merged cohort (`35` rows of `PRJNA914075` with `pH 7.13–7.49`, `20` rows of `PRJNA887236` with `pH 6.82–7.83`, and only `5` rows of alkaline `PRJNA665712` with `pH 8.37–9.05`). `GroupShuffleSplit(groups=study_id)` placed all 5 alkaline rows in the untouched test set and only 2 neutral studies (`n=55`) in training. Because bounded regressors cannot extrapolate 1.5 pH units outside training support (`6.82–7.83`) with zero alkaline reference samples, predictions compressed around `~7.0–7.3`, inflating error against low test variance (`Test R² = -54.62`).
2. **Non-Microbial Chemistry Leakage into `CompositionalNormalizer`**: `infer_microbiome_features` originally retained `[SOC, N, P, K, EC]` alongside `35` microbial genera (`40` raw features). `PRJNA914075` and `PRJNA887236` had complete `SOC/N/P/K/EC` values whereas `PRJNA665712`, `PRJNA851912`, and `PRJNA1126111` were `100% NaN` for those columns—causing median imputation across missing studies and invalid CLR transforms on non-sequencing chemical measurements.
3. **40 Raw → 49 Used Features (`+9` Ecological Guilds) + Unclear `Component_*` Naming**: `EcologicalDiversityExtractor` added `9` diversity/functional features (`40 + 9 = 49`), while SHAP previously renamed size-changed arrays generically to `Component_i`, obscuring whether features were mathematical PCA axes or microbial taxa.
4. **Cross-Study Sequencing & Zero-Inflation Sparsity**: Across all `n=268` samples (`5` BioProjects), pseudocount `CLR` shifts sample baselines depending on sequencing sparsity, whereas `log1p(relative_abundance * 10000)` + fit-on-train `PrevalenceFilter(min_prevalence=0.10)` improved full 5-study LOSO `RandomForest(max_depth=5)` (`LOSO R² = -0.3848, RMSE = 0.7592`) over both `DummyMean` (`-0.4926, RMSE = 0.7882`) and `CLR RF` (`-0.6789, RMSE = 0.8360`), though between-study baseline pH offsets (`7.27` vs `8.61`) still prevent reliable unseen-study continuous pH regression.
5. **Corrections Applied & Verified**:
   - Excluded physicochemical metadata columns (`NON_MICROBIAL_METADATA_COLS`) from default microbiome predictors (`src_ext/microbiome_pipeline.py`).
   - Added fit-on-train `PrevalenceFilter`, `DummyMean` baseline, `RandomizedSearchCV` inner tuning, distribution-shift range guards, and explicit `PCA_Component_i` vs retained taxon name tracking (`src_ext/model_interpretation.py`).
   - Replaced `.head(60)` `sample_microbiome.csv` with a 5-study balanced sample (`116` rows spanning all 5 BioProjects; `RandomForest RMSE = 0.6627` vs `DummyMean RMSE = 0.8706`, flagged transparently as `"Distribution shift detected"`).
   - Diagnostic figure saved to [`outputs/plots/microbiome_underprediction_diagnosis.png`](file:///Users/ankursharma/Desktop/freellmapi/ML%20Model/outputs/plots/microbiome_underprediction_diagnosis.png).
