# Soil Microbiome Data & Feature Audit (`microbiome_data_audit.md`)

## 1. Existing Data Inspection

| Artifact | Rows | Columns | Format & Distribution |
|---|---|---|---|
| `data/processed/genus_counts.csv` | `268` | `1,148` genera + `sample_id` | Integer 16S counts (`row sum`: min `3,181`, median `15,182`, max `23,482`; `90.0%` zeros) |
| `data/processed/metadata.csv` | `268` | `23` metadata/target columns | `0` duplicate `sample_id`; `0` duplicate abundance profiles; `5` BioProjects |
| `data_ext/sample/sample_microbiome.csv` | `116` | `60` core genera + `6` metadata/target columns | Stratified across all `5` studies (`20–24` rows/study) |

### Study-Level Target (`pH`) & Chemistry Sparsity

| Study (`study_id`) | Samples (`n`) | `pH` Mean | `pH` Range | Non-Null `SOC / N / P / K` | Core Genera (`>=50%` prev) |
|---|---|---|---|---|---|
| `PRJNA887236` | `20` | `7.27` | `6.82 – 7.83` | `20 / 20` | `75` |
| `PRJNA914075` | `35` | `7.31` | `7.13 – 7.49` | `35 / 35` | `139` |
| `PRJNA851912` | `75` | `7.72` | `7.33 – 8.11` | `0 / 75` (`100% NaN`) | `60` |
| `PRJNA665712` | `90` | `8.60` | `7.70 – 9.15` | `0 / 90` (`100% NaN`) | `114` |
| `PRJNA1126111` | `48` | `8.61` | `7.50 – 10.00` | `0 / 48` (`100% NaN`) | `58` |

## 2. Diagnosis of Previous Model Overfitting (`68 Train / 48 Test`)

Before optimization, the 68/48 split reported `Train R² = 0.8621`, `CV R² = -0.5615`, `Test R² = -0.3948`, `Test RMSE = 0.7913` (worse than `DummyMean` `RMSE = 0.6707`):
1. **Dimensionality Collapse (`p = 66 ≈ n = 68`)**: Using all 60 genera plus 6 ecological features (`66` features on only `68` training rows across `3` studies) allowed `RandomForest` to memorize training-study noise (`Train R² = 0.8621`).
2. **Sparsity & Pseudocount Shift**: Across heterogeneous studies (`58–139` core genera), rare genera are study-specific and pseudocount `CLR` shifts baseline offsets depending on zero fraction, whereas `log1p(relative_abundance * 10000)` on core soil genera (`>=45–50%` prevalence) aligns zeros consistently at `0.0`.

## 3. Strict Feature Audit (Microbiome-Only Policy)

| Feature Group | Disposition | Reason |
|---|---|---|
| Genus / bacterial / fungal abundance columns (`infer_microbiome_features`) | **INCLUDED** | Legitimate microbial measurements |
| `eco_*` / `guild_*` (when optionally enabled) | **OPTIONAL** | Derived strictly row-wise from microbial counts without using `pH` |
| `pH` | **TARGET ONLY** | Never permitted in `X` |
| `study_id` | **GROUPING KEY ONLY** | Used solely for `GroupShuffleSplit` and `GroupKFold`; excluded from `X` |
| `sample_id`, `id`, `site_id`, `plot_id`, `replicate_id` | **EXCLUDED** | Identifiers causing memorization/leakage |
| `SOC, OC, N, P, K, EC, moisture, sand, silt, clay, bulk_density, rainfall_mm, temp_c, yield, latitude, longitude` | **EXCLUDED (`NON_MICROBIAL_METADATA_COLS`)** | Non-microbial measurements / missing across studies (`100% NaN` in 3 BioProjects) |
