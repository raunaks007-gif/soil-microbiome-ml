# Microbiome Validation, Distribution Shift & Reliability Report (`microbiome_validation_report.md`)

## 1. Original vs. Optimized Comparison (Identical `68 Train / 48 Test` Study-Grouped Split)

| Metric | Original Model (`RF, 66 feat`) | `DummyMean` Baseline | Optimized Parsimonious Model (`SVR, 5 core taxa`) |
|---|---|---|---|
| Training Samples / Studies | `68` (`3` studies) | `68` (`3` studies) | `68` (`3` studies) |
| Untouched Test Samples / Studies | `48` (`2` studies) | `48` (`2` studies) | `48` (`2` studies) |
| Features Used | `66` (incl. unpruned taxa + guilds) | `0` predictors | **`5`** (fit-on-train `Prev>=0.45`, `log1p`, `Corr<0.90`, `SelectKBest`) |
| Training `R²` | `0.8621` | `0.0000` | `0.6545` |
| GroupKFold CV `R²` | `-0.5615` | `-0.8328` | `-0.6580` |
| **Untouched Test `R²`** | **`-0.3948`** | `-0.0020` | **`+0.1531`** |
| **Untouched Test RMSE** | **`0.7913`** | `0.6707` | **`0.6166`** |
| **Untouched Test MAE** | — | `0.6337` | **`0.5366`** |

## 2. Full 5-Study Leave-One-Study-Out Benchmark (`n=268`, Taxa-Only)

On all `268` samples across `5` independent BioProjects (`microbiome_model_comparison.csv`):
- `DummyMean` LOSO: `R² = -0.4926`, `RMSE = 0.7882`, `MAE = 0.7085`
- **`PLSR(2)` (`60` Core Taxa `Prev>=0.50`, `log1p`, `Corr<0.90`)**: **`R² = -0.2823`, `RMSE = 0.7306`, `MAE = 0.6379`** (saved to [`models_ext/microbiome_ph_v2.joblib`](file:///Users/ankursharma/Desktop/freellmapi/ML%20Model/models_ext/microbiome_ph_v2.joblib))
- `SVR`: `R² = -0.3142`, `RMSE = 0.7396`, `MAE = 0.6456`
- `ElasticNet`: `R² = -0.3218`, `RMSE = 0.7418`, `MAE = 0.6473`
- `RandomForest` (`depth=3, k=10`): `R² = -0.5667`, `RMSE = 0.8076`, `MAE = 0.6879`

### Error Analysis by Held-Out Study (`5-Study LOSO PLSR`)

| Held-Out Study | `n` | Observed Mean `pH` | Predicted Mean `pH` | `RMSE` | `MAE` | `Bias (Pred - Obs)` |
|---|---|---|---|---|---|---|
| `PRJNA914075` | `35` | `7.314` | `7.765` | `0.4804` | `0.4505` | `+0.4505` |
| `PRJNA887236` | `20` | `7.273` | `7.749` | `0.5933` | `0.4994` | `+0.4755` |
| `PRJNA851912` | `75` | `7.715` | `8.391` | `0.7193` | `0.6762` | `+0.6762` |
| `PRJNA665712` | `90` | `8.599` | `7.926` | `0.7418` | `0.6734` | `-0.6734` |
| `PRJNA1126111` | `48` | `8.615` | `7.941` | `0.9082` | `0.7061` | `-0.6735` |

## 3. Distribution Shift, Reliability Status & Data Needed

- **Assigned Reliability Status**: **`Limited validation`** (parsimonious `SVR` & `PLSR` beat the `DummyMean` baseline on both untouched study-grouped test and 5-study LOSO, but systematic between-study `pH` mean shifts of `±0.45–0.68` persist).
- **OOD Guard**: [`predict_soil_ph_from_microbiome`](file:///Users/ankursharma/Desktop/freellmapi/ML%20Model/src_ext/microbiome_ph_predict.py) flags samples exceeding the 95th percentile scaled training distance (`ood_threshold_95 = 9.005`) and returns explicit uncertainty warnings rather than extrapolating silently.
- **Additional Data Needed for High Cross-Study Generalization**: At least **15–20 independent soil microbiome studies (`n >= 1,000` soils)** spanning acidic (`pH 4.5–6.5`), neutral (`6.5–7.5`), and alkaline (`7.5–9.5`) soils sequenced with a **harmonized 16S protocol (e.g., Earth Microbiome Project V4 primers)** and standardized `1:2.5` or saturated-paste soil `pH`.
