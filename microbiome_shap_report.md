# Microbiome SHAP, Feature Importance & Stability Report (`microbiome_shap_report.md`)

## 1. Feature Stability Across 5-Study LOSO Folds (`outputs/reports/microbiome_feature_stability.csv`)

Measuring how consistently core genera (`Prevalence >= 50%`) rank in the Top 10 absolute regularized coefficients across all 5 Leave-One-Study-Out training folds:

| Rank | Microbial Genus | Folds in Top 10 | Stability (%) | Coefficient Sign Across Folds |
|---|---|---|---|---|
| 1 | **`Nitrospira`** | `5 / 5` | **`100.0%`** | `-----` (consistent negative slope) |
| 2 | **`Allorhizobium-Neorhizobium-Pararhizobium-Rhizobium`** | `4 / 5` | `80.0%` | `----` |
| 3 | **`Bradyrhizobium`** | `4 / 5` | `80.0%` | `----` |
| 4 | **`Luteitalea`** | `4 / 5` | `80.0%` | `++++` |
| 5 | `Acidibacter` | `3 / 5` | `60.0%` | `---` |
| 6 | `Agromyces` | `3 / 5` | `60.0%` | `---` |
| 7 | `Bryobacter` | `3 / 5` | `60.0%` | `---` |
| 8 | `Gemmatimonas` | `3 / 5` | `60.0%` | `+++` |
| 9 | `Geodermatophilus` | `3 / 5` | `60.0%` | `+++` |
| 10 | `Domibacillus` | `2 / 5` | `40.0%` | `++` |

## 2. Top SHAP & Permutation Attributions (`68/48` Regularized `Ridge` Model)

From `outputs/reports/microbiome_shap_top15.csv` & `outputs/reports/microbiome_perm_top15.csv`:

| Taxon | Mean \|SHAP\| Impact | Untouched Test Permutation Importance (std) |
|---|---|---|
| `Sphingomonas` | `0.1444` | `-0.2371 (±0.0258)` |
| `Pseudomonas` | `0.0898` | `-0.0119 (±0.0134)` |
| `Nitrospira` | `0.0813` | `0.1735 (±0.0165)` |
| `Pseudarthrobacter` | `0.0796` | `0.0361 (±0.0150)` |
| `Virgisporangium` | `0.0548` | `0.0414 (±0.0084)` |

## 3. Biological Interpretation & Causal Caveats

- **Co-variation, NOT causation**: Consistent negative weights for `Acidibacter`, `Bryobacter`, and `Bradyrhizobium` and positive weights for alkaliphilic/arid-tolerant `Luteitalea`, `Gemmatimonas`, and `Geodermatophilus` reflect **ecological habitat selection** across neutral vs. alkaline soils—not evidence that adding or removing those taxa changes soil `pH`.
- **Collinearity caveat**: Strongly correlated soil genera (`|r| > 0.90`, pruned via `CorrelationPruner` in training folds) share statistical importance, so individual permutation or SHAP magnitudes swap between co-occurring taxa across splits.
- Diagnostic visualization saved at [`outputs/plots/microbiome_ph_v2_diagnostics.png`](file:///Users/ankursharma/Desktop/freellmapi/ML%20Model/outputs/plots/microbiome_ph_v2_diagnostics.png).
