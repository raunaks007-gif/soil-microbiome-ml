# Extended Viva Preparation Notes (Dashboard, OOD & Agronomic Lookup)

## Key Questions Professors Ask About the Combined System

1. **Why didn't you modify the finished research results when building the app?**
   - Under artifact-freeze rules, all research scripts, processed data, result tables, and figures (`72` files) are mirrored read-only in `_frozen_v1/` with SHA-256 digests in `FROZEN_MANIFEST.json`, checked automatically by `tests_ext/test_frozen_artifacts.py`. All new code lives cleanly in `app/`, `src_ext/`, `scripts_ext/`, `config_ext/`, `tests_ext/`, and `docs_ext/`.

2. **How do you prevent feature drift between research evaluation and app deployment?**
   - `scripts_ext/train_final_model.py` and `src_ext/microbiome_predict.py` import and reuse the exact `src.features.MicrobiomeEnvPreprocessor` and `src.compositional.clr_transform` modules from the frozen pipeline, and `tests_ext/test_microbiome_predict.py` asserts exact numerical equality (`atol=1e-6`).

3. **How does the Out-of-Distribution (OOD) check work in Tab 2?**
   - Using the 266 CLR-transformed training samples, we computed each sample's nearest Euclidean (Aitchison) distance to samples from a *different* study (`median = 31.12`, `90th percentile = 34.36`). Any uploaded sample whose distance exceeds `34.36` triggers a red OOD warning rather than giving false confidence.

4. **Why are Tab 2 and Tab 3 kept strictly separate?**
   - Microbiome predictions (Tab 2) achieved `0.5919 ± 0.3538` LOSO balanced accuracy (`p = 0.0647`) and only reflect relative soil pH tertiles, whereas Tab 3 applies verified **ICAR-IISS** Soil Health Card chemistry limits and **FAO EcoCrop / FAO Annex 1** crop tolerances directly to laboratory measurements. Measured lab `pH` always overrides optional microbiome-estimated pH.

5. **Why are crop `N`, `P`, `K`, and `OC` limits still marked `"unknown (no range)"`?**
   - FAO EcoCrop and FAO Paper 29/61 Annex 1 provide verified `pH`, `ECe`, `temperature`, and `annual_rainfall` boundaries (opened and cited in `config_ext/crop_requirements.yaml`), whereas per-crop quantitative `NPK`/`OC` boundaries depend on regional fertilizer-response trials and were not fabricated. Similarly, no optional crop-recommendation ML model was trained (`D009`).
