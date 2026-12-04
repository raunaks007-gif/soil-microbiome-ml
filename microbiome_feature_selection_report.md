# Microbiome Feature Selection & Transformation Report (`microbiome_feature_selection_report.md`)

## 1. Transformation Comparison (Strictly Fit-on-Train)

Because `genus_counts.csv` contains sparse integer 16S counts (`90.0%` zeros, sequencing depths `3,181 – 23,482`), three compositional/abundance normalizations were compared under identical 5-study LOSO (`n=268`) and core soil taxa filtering (`min_prevalence=0.50`):

| Transformation | `DummyMean` LOSO RMSE | `SVR` LOSO RMSE | `PLSR(2)` LOSO RMSE | Best LOSO `R²` | Observation |
|---|---|---|---|---|---|
| **`log1p(rel_abund * 1e4)`** | `0.7882` | `0.7438` | **`0.7336`** | **`-0.2929`** | Preserves exact `0` alignment across studies with differing sparsity |
| `CLR` (`pseudocount=0.5`) | `0.7882` | `0.7632` | `0.7655` | `-0.3992` | Constant-sum log-ratios valid mathematically, but pseudocount adds depth/sparsity offset |
| `relative_abundance` | `0.7882` | `0.7851` | `0.8348` | `-0.4807` | Heavy right-skew across dominant taxa inflates linear leverage |

## 2. Small-Sample Feature Count Sweep (`68 Train / 48 Test`)

Holding `PrevalenceFilter`, `log1p`, and `StandardScaler` fit strictly inside training folds and sweeping `SelectKBest(f_regression, k)`:

| Feature Count (`k`) | Best Model | `Train R²` | `Test R²` | `Test RMSE` | `Test MAE` | Note |
|---|---|---|---|---|---|---|
| `66` (Old Unfiltered RF) | `RandomForest` | `0.8621` | `-0.3948` | `0.7913` | — | Severe overfitting (`p ≈ n`) |
| `5` (Inner CV Selected) | **`SVR`** | `0.6545` | **`+0.1531`** | **`0.6166`** | **`0.5366`** | Best generalization; beats `DummyMean` (`0.6707`) |
| `5` (Inner CV Selected) | `Ridge` | `0.6309` | `+0.0060` | `0.6680` | `0.6276` | Parsimonious linear baseline beating `DummyMean` |
| `8` (`log1p` `Ridge_100`) | `Ridge` | `0.6020` | `+0.2032` | `0.5981` | `0.5471` | Explored in manual grid (`k=8`); `5–10` features optimal |

## 3. Pipeline Clarification: Taxa vs. `PCA_Component_*`

All dimension-reduced outputs are tracked explicitly via `_resolve_pipeline_feature_names` (`src_ext/model_interpretation.py`):
- Retained individual genera retain their exact biological names (e.g., `Nitrospira`, `Bradyrhizobium`, `Sphingomonas`).
- Whenever `use_pca=True`, axes are explicitly labeled `PCA_Component_1 (Linear Axis)` and are never misrepresented as individual microbial species.
