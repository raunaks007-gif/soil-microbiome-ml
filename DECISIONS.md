# Decision Log

Every methodological, data-selection, and tool choice is recorded here with its rationale.

## D001 - Phase 0: Machine Resources & Environment Manager
- **Date**: 2026-12-01
- **Decision**: Record system specs (8 ARM64 CPU cores, 16.0 GB RAM, ~34-36 GB free disk). Use `micromamba` (conda-compatible) to create the Python 3.11 analysis environment (`environment.yml`) and a separate bioinformatics environment (`environment_bioinfo.yml`) for Tier 1 processing.
- **Reason**: System Python is 3.14.6, which lacks prebuilt wheels for several scientific/ML packages (`scikit-bio`, `shap`, `xgboost`). A dedicated Python 3.11 environment ensures reproducibility. RAM is 16.0 GB and cores = 8, so raw downloads remain strictly capped at 30 GB per R10.

## D002 - Phase 1: Data Tier, Study Selection, and Primary Target
- **Date**: 2026-12-02
- **Decision**:
  1. **Data Tier**: Use **Tier 1** (raw FASTQ from SRA -> `cutadapt` primer trimming -> `dada2` denoising -> SILVA 138.1 taxonomy -> genus table). `environment_bioinfo.yml` (`cutadapt`, `sra-tools`, `bioconductor-dada2`) resolved cleanly on macOS ARM64.
  2. **Included Studies (5 Indian agricultural studies, 268 samples total)**:
     - `PRJNA887236` (`PMC10226189`, Upper IGP, UP, wheat rhizosphere, n=20)
     - `PRJNA914075` (`PMC10356824`, Eastern IGP, Bihar, rice-wheat-greengram, n=35; scenario-level chemistry mapped via `Data_Sheet_1` Fig S1)
     - `PRJNA665712` (`PMC8408145`, Gujarat, peanut rhizosphere/bulk, n=90 AMPLICON runs with BioSample `pH`; 11 WGS and 16 unlabelled runs excluded)
     - `PRJNA851912` (`PMC11079051`, Gujarat, peanut rhizosphere, n=75 culture-independent runs with BioSample `pH`; 13 cultured-isolate runs excluded)
     - `PRJNA1126111` (ICAR-IISS Bhopal, MP, chickpea/agricultural soil, n=48 with BioSample `pH`)
  3. **Primary Target**: **`pH`** (268 labelled samples across 5 studies).
  4. **Classification Thresholds**: Per Section 5 Rule 3, since the primary target is `pH` (not `SOC`), Low/Medium/High classes are defined using **tertiles computed on the pooled training data inside each CV fold** (never on test data).
  5. **Chemistry-Only Baseline (Feature Set A)**: Only `pH` is consistently measured across all 5 studies (no other chemistry or climate variable is shared across all 5 studies without missingness/imputation, and `latitude`/`longitude` are available for all 5 studies). Per Phase 4 rules, we will check whether any environmental/location covariates exist without target leakage; if no non-target chemistry columns are shared, we will state clearly that the chemistry-only baseline is unavailable (or use non-target geographic/climate covariates if present) and always include the Dummy baseline.
- **Reason**:
  - Under Section 5 Decision Rules, `SOC` is present in only 2 qualifying studies (`PRJNA887236` + `PRJNA914075`, 55 samples total), failing the `>= 3 studies` minimum (`PRJNA563825` has n=6 < 10; `PRJNA719998` has n=9 < 10; `PRJNA544498` has n=4 < 10; `PRJNA544901` lacks a published sample-to-treatment key for `B01..R18`).
  - `pH` is present in 5 qualifying Indian agricultural studies (268 samples), exceeding both `>= 40 samples` and `>= 3 studies`.
  - Seed BioProject `PRJEB24037` has 0 deposited runs/BioSamples; `PRJNA574892` is in Pakistan with mixed leaf/soil and no per-sample chemistry.

## D003 - Phase 2: Read Subsampling (30,000 pairs/sample) & DADA2 Threading on 16 GB RAM
- **Date**: 2026-12-02
- **Decision**: Subsample raw paired-end FASTQs in lockstep (seed=42) to at most 30,000 read pairs per sample before DADA2 denoising, use `multithread = 4` (instead of all 8 threads), and `nbases = 2e7` in `learnErrors`. Retain all 268 samples across all 5 studies.
- **Reason**: Full-depth soil libraries (128k–285k reads/sample) caused `learnErrors` (`nbases=1e8`, `multithread=TRUE`) to stall/exceed 20+ min per sample on 16.0 GB RAM. Subsampling to 30,000 read pairs/sample (6x above the 5,000-read QC floor; consistent with Section 4's 16 GB resource guidance) keeps denoising fast and memory-safe across all 268 samples without dropping any study or sample.

## D005 - Phase 0 (App Extension): Frozen Artifact Protection
- **Date**: 2026-12-03
- **Decision**: Created `_frozen_v1/` read-only backup of all research pipeline artifacts (scripts/, config/, tests/, results/tables/, results/figures/, data/processed/, documentation). Created `FROZEN_MANIFEST.json` with SHA-256 hashes of all 74 frozen files plus original result/data files. Created `tests_ext/test_frozen_artifacts.py` to recompute and assert hashes on every run.
- **Reason**: P1 requires freezing the finished model before any new code is added. The guard test must pass at the end of every phase.

## D006 - Phase 1 (App Extension): App Environment Strategy
- **Date**: 2026-12-03
- **Decision**: streamlit and plotly are not installed in `.mamba/env`. Will attempt `pip install streamlit plotly` into the existing environment. Protected packages (numpy 2.4.6, pandas 3.1.2, sklearn 1.9.1, scipy 1.17.1, xgboost 3.4.2, shap 0.51.0) must not change version. If installation changes any protected package, create a separate app environment instead and document it in README.md.
- **Reason**: P8/P10: do not modify protected package versions; create separate environment if needed.

## D004 - Phase 2: Study-Specific Primers, Adaptive Truncation, and Ultra-Rare ASV Filter (`< 5` reads)
- **Date**: 2026-12-02
- **Decision**:
  1. Inspect 5' read prefixes per study: trim V3 (`341F`/`518R`) in `PRJNA1126111` (2x150 bp, `min_length=100`), V3-V4 (`341F`/`805R`) in `PRJNA665712` and `PRJNA851912`, and bidirectional V3-V4 (`341F`/`805R` on both R1 and R2, `-e 0.2`) in `PRJNA887236` (`PRJNA914075` has primers already removed).
  2. In `dada2_study.R`, set `truncF = max(100, min(medF - 5, 260))` and `truncR = max(100, min(medR - 15, 230))`.
  3. Filter out ultra-rare ASVs with total study count `< 5` reads before `removeBimeraDenovo` and `assignTaxonomy` for the remaining 4 studies.
- **Reason**: Filtering `< 5`-read singletons/doubletons before chimera checking and SILVA classification eliminates >80% of spurious non-overlapping concatenated ASVs while retaining >95% of reads and all genera capable of passing Phase 4's `>= 10%` sample prevalence filter, reducing per-study runtime from ~90 min to a few minutes.

## D007 - Phase 2 (App Extension): Final Deployment Model Hyperparameters & Tertile Cut-offs
- **Date**: 2026-12-03
- **Decision**: Final deployment model = Set B + RandomForest fit on ALL 266 samples. Hyperparameters from most frequent values across 5 LOSO folds in best_hyperparameters.json: n_estimators=600, max_depth=None, min_samples_leaf=3. Pooled pH tertile cut-offs (low_max=7.6933, high_min=8.4800) computed on all 266 samples — DIFFERS from research LOSO which used per-fold tertiles. Training accuracy 1.0000 is a sanity check only, not a performance estimate.
- **Reason**: P4 allows only this one new training. Using most frequent hyperparameters preserves the research configuration. Pooled tertiles are needed for deployment (no training/test split at inference time). The difference from research must be disclosed in the model card.

## D009 - Phase 6 (App Extension): Optional Crop Recommendation Model — SKIPPED
- **Date**: 2026-12-03
- **Decision**: The optional crop recommendation model (Phase 6 of the master prompt) is SKIPPED. Conditions for proceeding were not met: no public crop dataset could be opened and verified with numerical pH, EC, organic carbon, N, P, K ranges, temperature, and rainfall ranges with a valid source and licence. All crop_requirements.yaml entries have status "TO VERIFY" with source_status "TO VERIFY". Attempted sources: PAU Package of Practices PDFs (unreadable as text), FAO crop info pages (returned homepage, not data).
- **Reason**: P8 — no fabricated data. Crop ranges must come from opened documents. Since no source could be verified, the app will show "unknown (no range)" for all crop parameters, and the optional model was not trained or included.


## D010 - Project Upgrade (App Extension): Verified FAO Crop Thresholds & CrossRef SHAP Literature
- **Date**: 2026-12-03
- **Decision**: Updated `config_ext/crop_requirements.yaml` and `src_ext/crops.py` using verified numerical ranges from two opened official sources: FAO EcoCrop (`EcoCrop_DB.csv`, covering `pH`, `annual_rainfall`, `temperature` optimal & tolerable bounds for all 7 crops) and FAO Irrigation & Drainage Annex 1 (`https://www.fao.org/4/y4263e/y4263e0e.htm`, covering `ECe` thresholds for 6 crops). Kept `organic_carbon`, `nitrogen`, `phosphorus`, `potassium`, and mustard `EC` explicitly marked `TO VERIFY`. Recorded CrossRef-verified peer-reviewed DOIs for top SHAP genera in `docs_ext/SHAP_LITERATURE_NOTES.md` without modifying frozen `results/tables/shap_top20_genera.csv`.
- **Reason**: Replaces blank crop placeholders with verified scientific bounds while preserving P8 honesty (`unknown (no range)` wherever official ranges were not opened) and frozen SHA-256 artifact integrity.

## D011 - Project Upgrade (App Extension): 1-Click Tab 2 Demos, SHC Text/CSV Importer & Full Test Suite
- **Date**: 2026-12-03
- **Decision**: Added `src_ext/shc_parser.py` (deterministic regex/CSV Soil Health Card value parser), added 1-click Cohort Sanity and OOD Extreme demo buttons + SHAP biomarker breakdown to `app/app.py`, replaced deprecated `use_container_width` calls with `width="stretch"`, added `tests_ext/` unit and `AppTest` smoke tests, and added `docs_ext/` Model Card, App Guide, Extended Viva Notes, and PowerPoint presentation (`scripts_ext/build_presentation.py`).
- **Reason**: Eliminates the live demo friction of needing a >=30%-overlap 288-genus CSV, streamlines lab SHC entry without fabricating missing numbers, and verifies app/module correctness alongside frozen artifact checks.

## D012 - Crop Heatmap, Seasonal Rotation, What-If Simulator & Crop Microbiome Explorer
- **Date**: 2026-12-03
- **Decision**: Added `src_ext/crop_microbiome.py` (read-only summary across 266 post-QC cohort samples) and expanded `config_ext/crop_requirements.yaml` + `src_ext/crops.py` + `app/app.py` with seasonal labels (`Rabi`, `Kharif`, `Annual`), verified fit score, irrigation/salinity/pH management notes, an interactive 7-crop suitability heatmap, and a live What-If pH/EC simulator.
- **Reason**: Makes the crop-and-soil profile analysis directly actionable without altering any frozen v1 research outputs or fabricating unsupported ML crop yield claims.

## D013 - Vis-NIR Spectroscopy ML (OSSL ICRAF_ISRIC v1.3, CC-BY-4.0)
- **Date**: 2026-12-03
- **Decision**: Downloaded OSSL `ICRAF_ISRIC v1.3` (`4,073` matched soil profiles with `1,076` Vis-NIR bands `350–2500 nm`, including `50` real Indian soil samples) from Zenodo record `23815431` / GCS mirror into `data_ext/ossl_icraf/`. Tuned spectral preprocessing (`abs+sg1` vs `snv_refl`) and `PLSRegression`/`Ridge` strictly via non-India 5-fold `Country GroupKFold`, evaluated strictly on held-out India (`pH R²=0.524`, `OC log1p R²=0.594`, `sand R²=0.532`, `clay R²=-0.180` disclosed honestly), and deployed `models_ext/visnir_models.joblib` into Tab 4 with SNV OOD detection (`threshold=4.41`).
- **Reason**: Provides a verified, rapid spectroscopy ML tab aligned with Soriano-Disla et al. (2014) to estimate `pH`, `OC %`, and texture without wet-lab digestion while keeping frozen 16S microbiome artifacts untouched.

## D014 - Free Punjab Soil Health Card Spatial Model (Ajnala Block, Amritsar)
- **Date**: 2026-12-03
- **Decision**: Because `dataful.in/datasets/24083/` was gated behind a paid "Exclusive" login, used the free open `soilhealth.dac.gov.in` XML archive `Punjab(1).tar.gz` (`deepanshu-yadav/soil_data_analysis`), stripping farmer PII and extracting `1,410` unique GPS-tagged Soil Health Cards across `10` villages in Ajnala block, Amritsar (`data_ext/punjab_shc/punjab_amritsar_shc.csv`). Fitted `KNeighborsRegressor(n_neighbors=15, weights='distance', metric='haversine')` for `pH`, `EC`, `OC`, `P`, `K` with `BallTree` distance OOD check (`> 5.0 km` warns `OUTSIDE MAPPED AJNALA FOOTPRINT`).
- **Reason**: Delivers high within-block spatial interpolation accuracy (`R² = 0.680–0.890`) while honestly disclosing negative unseen-village extrapolation (`R² < 0`) and scoping claims strictly to the mapped Ajnala block.
