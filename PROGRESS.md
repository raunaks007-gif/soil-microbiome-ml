# Project Progress Log

## Phase 0 - Setup (DONE)
- Created repository layout, `config/config.yaml`, `environment.yml`, `environment_bioinfo.yml`, `Makefile`, and `tests/test_smoke.py`.
- Built `.mamba/env` (Python 3.11) and `.mamba/bioinfo` (cutadapt 5.2, sra-tools 3.4.1, R dada2 1.38.0).
- Recorded system resources (`logs/system_resources.json`: 8 ARM64 cores, 16.0 GB RAM, ~34 GB free disk) and package versions (`logs/package_versions.txt`).

## Phase 1 - Data Discovery and Audit (DONE)
- Audited 19 candidate studies/BioProjects across NCBI, ENA, EuropePMC, Zenodo, and Figshare (`DATA_AUDIT.md`, `results/tables/data_audit.csv`).
- Included 5 Indian agricultural 16S studies (`n=268` raw samples): `PRJNA887236` (20), `PRJNA914075` (35), `PRJNA665712` (90), `PRJNA851912` (75), `PRJNA1126111` (48).
- Selected **Tier 1** and primary target **`pH`** per Section 5 rules (`DECISIONS.md` D002). Built `data/processed/metadata.csv`.
- Downloaded SILVA 138.1 training set and all 268 raw FASTQ pairs (9.46 GB, 0 failures).

## Phase 2 - Sequence Processing to Genus Table (DONE)
- Subsampled paired FASTQs in lockstep to 30,000 pairs/sample (`DECISIONS.md` D003), trimmed primers with `cutadapt`, ran per-study `DADA2` (`DECISIONS.md` D004), assigned taxonomy with SILVA 138.1, and harmonized 1,148 genera (`data/processed/genus_counts.csv`).
- Flagged 2 low-read samples (`< 5,000` reads) in `logs/low_read_samples.csv`, leaving `n = 266` QC-passing samples.
- Saved `results/tables/sequence_qc.csv` and `results/figures/rarefaction_curves.png`.

## Phase 3 - Exploratory Analysis & Batch-Effect Check (DONE)
- Computed alpha diversity and Aitchison PCoA (`results/figures/alpha_diversity_by_study.png`, `results/figures/pcoa_aitchison_batch_check.png`).
- PERMANOVA (999 permutations): `study_id R² = 0.3493` (`p = 0.001`) vs `pH_class R² = 0.0864` (`p = 0.001`), confirming dominant batch effects (`results/tables/permanova_results.csv`).

## Phase 4 - Feature Construction (DONE)
- Built `src/compositional.py` and `src/features.py` (strict training-fold prevalence filter, CLR, median imputation, scaling, and R5 label-leakage guard).
- Generated `results/tables/missingness_report.csv` and `data/processed/data_dictionary.csv` (291 features: 3 env + 288 prevalent genera).

## Phase 5 - Modelling and Evaluation (DONE)
- Ran 5-fold outer LOSO + 4-fold inner GroupKFold nested CV across feature sets A, B, C and Dummy/Linear/RF/XGBoost (`results/tables/model_comparison.csv`, `results/tables/per_study_performance.csv`).
- Fixed index alignment in `src/features.py` and `scripts/phase5_models.py` (position-based `.iloc` via `np.flatnonzero`), added step-skipping and `pooled_regression_metrics.csv`.
- Completed 200-shuffle within-study permutation test (`p = 0.0647`), learning curve (`results/tables/learning_curve.csv`), `results/tables/verdict.txt`, and `results/figures/performance_*.png`.

## Phase 6 - Interpretation & Sensitivity Analysis (DONE)
- Computed held-out SHAP values for `Set C + Ridge` (`results/tables/shap_top20_genera.csv`, `results/figures/shap_summary_top20.png`).
- Ran per-study centered-CLR sensitivity analysis (`results/tables/sensitivity_centered_clr_setC.csv`): centering degraded performance (`Set C RF` balanced acc `0.572 -> 0.439`), confirming between-study microbial shifts carry genuine regional pH signal alongside batch effects.

## Phase 7 - Packaging, Tests, and Documentation (DONE)
- Wrote `README.md`, `results/REPORT.md`, `VIVA_NOTES.md`, and `tests/test_leakage_and_clr.py`.
- Verified `make all` and `pytest tests/ -v` end-to-end.

## Phase 0 (App Extension) - Freeze and inspect (DONE)
- Created `_frozen_v1/` read-only backup of all research artifacts (74 files).
- Created `FROZEN_MANIFEST.json` with SHA-256 hashes.
- Created `tests_ext/test_frozen_artifacts.py` — all 70 hash checks pass.
- Original test suite: 9/9 pass. Combined: 79/79 pass.

## Phase 1 (App Extension) - Environment check (DONE)
- streamlit 1.68.0 and plotly 7.2.0 installed into .mamba/env via pip.
- Protected package versions UNCHANGED: numpy 2.4.6, pandas 3.1.2, sklearn 1.9.1, scipy 1.17.1, xgboost 3.4.2, shap 0.51.0, joblib 1.6.0, requests 2.34.2.
- Wrote requirements_app.txt with streamlit==1.68.0 and plotly==7.2.0; scientific stack documented as coming from existing .mamba/env.
- Frozen hash test re-run: still passes.

## Phase 2 (App Extension) - Final microbiome model for deployment (DONE)
- Trained Set B + RandomForest on all 266 samples / 5 studies (P4: only new training allowed).
- RF params: n_estimators=600, max_depth=None, min_samples_leaf=3 (most frequent across 5 LOSO folds).
- Pooled pH tertile cut-offs: low_max=7.6933, high_min=8.4800 (deployment uses pooled; research used per-fold).
- Saved to models/: final_rf_model.joblib, final_preprocessor.joblib, model_meta.json, ph_cutoffs.json, training_clr_matrix.npy, training_sample_metadata.csv.
- LOSO balanced accuracy: 0.5919 +/- 0.3538 (read from model_comparison.csv, not hard-coded).
- Permutation p-value: 0.0647 (read from permutation_test.csv).
- OOD threshold (90th pct cross-study NN distance): 34.3569; median: 31.1230.
- Training balanced accuracy 1.0000 (sanity check only, not a performance estimate).
- Frozen hash test: 72/72 pass.

## Phase 4 (App Extension) - Soil profile module (DONE)
- Created config_ext/soil_ratings.yaml with verified rating tables from Gujarat Bio Organics (citing ICAR-IISS critical limits), accessed 30 Nov 2026.
- Parameters: pH (acidic/neutral/alkaline), EC (normal/saline), organic carbon/N/P/K (low/medium/high).
- Sources: pH<6.5 acidic, 6.5-7.0 neutral, >7.0 alkaline; EC<4.0 normal, >=4.0 saline; OC<0.50 low, 0.50-0.75 medium, >0.75 high; N<280 low, 280-560 medium, >560 high; P<10 low, 10-25 medium, >25 high; K<120 low, 120-280 medium, >280 high.
- Created src_ext/soil_profile.py with assess_soil_profile(), SQI computation, unverified parameters excluded.
- SQI categories: >=80 Good, >=60 Moderate, >=40 Poor, <40 Very Poor. Fewer than 3 rated params → no SQI.
- Banner: "Rule-based index, not a machine-learning prediction."

## Phase 3 (App Extension) - Prediction module (DONE)
- Created src_ext/microbiome_predict.py with predict_ph_class(df_counts).
- Input validation: empty, duplicate IDs, negative values, NaN/inf, < 5,000 reads, < 30% training genera columns present.
- Column alignment: missing training genera = 0, extra genera ignored with reads_not_used_frac reported.
- Returns per sample: predicted class, probabilities, pH range from cut-offs, reads used, OOD distance and flag (vs 90th percentile threshold), cross-study accuracy and permutation p-value read from saved files.
- Primer warning always included (model trained on V3/V3-V4 data).
- All accuracy numbers read from model_comparison.csv and permutation_test.csv (P9).
- Verified: rejection rules work, OOD flag on random data, deterministic predictions.


## Phase 7–9 (App Extension Upgrade) - Verified Crops, Demos, SHC Parser, Docs, PPTX & Full Tests (DONE)
- Fixed `src_ext/climate.py` parameter string (`PRECTOTCORR,T2M`), built `src_ext/shc_parser.py` (text/CSV Soil Health Card importer), and upgraded `config_ext/crop_requirements.yaml` + `src_ext/crops.py` with opened FAO EcoCrop + FAO Annex 1 verified bounds (keeping unverified `OC/N/P/K` and mustard `EC` as `TO VERIFY`).
- Upgraded `app/app.py` with interactive Plotly visuals, all 7 saved publication PNGs, 1-click Tab 2 Sanity & OOD demo buttons, SHAP biomarker table on uploaded samples, SHC Quick Import in Tab 3, and clean `width="stretch"` (zero deprecation warnings).
- Added unit and Streamlit `AppTest` coverage in `tests_ext/test_microbiome_predict.py`, `tests_ext/test_soil_profile.py`, `tests_ext/test_crops_climate.py`, and `tests_ext/test_app_smoke.py`.
- Added `docs_ext/MODEL_CARD.md`, `docs_ext/APP_GUIDE.md`, `docs_ext/SHAP_LITERATURE_NOTES.md`, `docs_ext/VIVA_NOTES_EXT.md`, and updated `docs_ext/Soil_Microbiome_ML_Presentation.pptx` via `scripts_ext/build_presentation.py`.
- Updated `Makefile` (`test-ext`, `run-app`, `pptx`), `README.md` (`Using the App`), and `DECISIONS.md` (`D010`, `D011`).
- **Remaining `TO VERIFY / TO FILL BY STUDENT`**:
  1. Per-crop quantitative `organic_carbon`, `nitrogen`, `phosphorus`, `potassium` and mustard `EC` bounds in `config_ext/crop_requirements.yaml` (`TO VERIFY`).
  2. Soil micronutrients (`sulphur`, `zinc`, `iron`, `copper`) critical limits in `config_ext/soil_ratings.yaml` (`TO VERIFY`).
  3. Student literature references in frozen `results/tables/shap_top20_genera.csv` (`TO FILL BY STUDENT`; CrossRef-verified starter citations provided separately in `docs_ext/SHAP_LITERATURE_NOTES.md`).

## Crop & Soil Profile Visual Upgrades (DONE)
- Added `src_ext/crop_microbiome.py` and Tab 1 Crop Microbiome Comparison Explorer (`mean relative abundance` of top 12 genera across `wheat`, `rice-wheat-greengram`, `peanut`, and `chickpea` cohorts, noting PERMANOVA `crop R² = 0.2955` confounding with `study_id R² = 0.3493`).
- Added seasonal crop tags (`Rabi`/`Kharif`/`Annual`), verified fit scores, actionable irrigation/salinity/pH gap notes, 7-Crop × Parameter Plotly Heatmap, and a live What-If Soil pH & EC Reclamation Simulator in Tab 3.
- Added unit tests for crop microbiome summary, seasonal labels, and gap notes in `tests_ext/test_crops_climate.py`.
- Added CrossRef/EuropePMC-verified Punjab soil health, GIS crop suitability, Vis-NIR/hyperspectral wet-lab reduction, and microbiome ML review references in `docs_ext/LITERATURE_REFERENCES.md` (surfaced inside Tab 1 → `Verified References`) and fixed live NASA POWER GeoJSON parsing in `src_ext/climate.py`.

## Tab 4 & Tab 5 Addition (OSSL Vis-NIR ML + Punjab Spatial SHC Map) (DONE)
- Downloaded `OSSL ICRAF_ISRIC v1.3` (`4,073` profiles, `50` India held out) and parsed `1,410` anonymized Ajnala (Amritsar, Punjab) Soil Health Cards from `Punjab(1).tar.gz`.
- Added `scripts_ext/train_visnir_model.py`, `src_ext/visnir_predict.py`, `scripts_ext/train_punjab_spatial.py`, and `src_ext/punjab_spatial.py` saving models into `models_ext/`.
- Integrated **Tab 4 (`Vis-NIR Spectroscopy ML`)** and **Tab 5 (`Punjab Spatial Soil Map`)** into `app/app.py`, both wired with 1-click **"Send to Tab 3"** buttons into Soil Profile & Crop Suitability.
- Added `tests_ext/test_visnir_and_punjab.py` and expanded `tests_ext/test_app_smoke.py` across all 5 tabs.
