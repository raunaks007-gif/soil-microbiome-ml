# Model Card — Soil Microbiome → Soil pH Class (`Set B + RandomForest`)

## Model Details
- **Artifact paths:** `models/final_rf_model.joblib`, `models/final_preprocessor.joblib`, `models/model_meta.json`, `models/ph_cutoffs.json`
- **Model type:** `RandomForestClassifier` (`n_estimators=600`, `max_depth=None`, `min_samples_leaf=3`, `random_state=42`)
- **Feature set:** Feature Set **B** (microbiome only — **288 prevalent bacterial genera**, CLR-transformed with `pseudocount=0.5` and `StandardScaler` via `src.features.MicrobiomeEnvPreprocessor`)
- **Environment pinned versions:** `numpy==2.4.6`, `pandas==3.1.2`, `scikit-learn==1.9.1`, `scipy==1.17.1`

## Training Data & Target Definition
- **Cohort:** `266` post-QC samples (`>= 5,000` reads/sample out of `268` raw) from **5 Indian agricultural 16S studies** (`PRJNA887236` UP wheat rhizosphere, `PRJNA914075` Bihar rice–wheat–greengram, `PRJNA665712` Gujarat peanut, `PRJNA851912` Gujarat peanut rhizosphere, `PRJNA1126111` MP chickpea/agricultural bulk).
- **Target:** Relative **soil pH tertile class** (`Low`, `Medium`, `High`) across pooled pH range `6.82–10.00`:
  - `Low`: `pH <= 7.6933`
  - `Medium`: `7.6933 < pH <= 8.4800`
  - `High`: `pH > 8.4800`
- **Important Methodological Disclosure:** The deployed model uses **pooled pH tertiles across all 266 samples**, whereas the research LOSO evaluation computed **per-outer-fold training tertiles**. Training balanced accuracy (`1.0000`) is a sanity check only and **must never** be reported as expected generalization performance.

## Unseen-Study Evaluation Metrics (`results/tables/`)
- **5-Study Nested LOSO Balanced Accuracy:** **`0.5919 ± 0.3538`** (`Macro-F1 = 0.3871 ± 0.4171`, `ROC-AUC OvR = 0.6551 ± 0.2003`)
- **Comparisons:** Outperforms `Dummy` (`0.1667 ± 0.2357`) by `+0.4252`, but **does NOT beat** the simple spatial/compartment baseline `Set A + LogisticRegression` (`0.6735 ± 0.2600`).
- **200-Shuffle Within-Study Permutation Test:** `p = 0.0647` (**not significant at $\alpha = 0.05$**).
- **PERMANOVA Batch Effect:** `study_id` explains **`R² = 0.3493`** (`p = 0.001`) of Aitchison distance variance vs **`R² = 0.0864`** (`p = 0.001`) for `pH_class`.
- **Out-of-Distribution (OOD) Guardrail:** 90th percentile of nearest-different-study Aitchison distance = **`34.36`** (`median = 31.12`).

## Intended Use & Out-of-Scope Warnings
- **Intended use:** B.Tech Biotechnology research prototype demonstrating compositional microbiome ML, cross-study generalization limits, and OOD screening.
- **NOT intended for:** Replacing laboratory soil testing, calling output "soil health", fertilizer/irrigation recommendations, crop selection, or Punjab field deployment (zero Punjab training samples).
