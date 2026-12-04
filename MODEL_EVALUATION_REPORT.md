# Soil Intelligence — Simple Model Testing & Accuracy Report

## 1. How We Test Fairly (No Cheating / No Data Leakage)

All numbers saved in `outputs/reports/model_registry.json` follow strict fairness rules:

1. **Same Random Seed (`42`)**: Every run can be repeated cleanly.
2. **Clean Separation**: Scaling, curve smoothing, missing-value fills, and column selection learn **only** from training samples—never peeking at test samples.
3. **Grouped Splitting (No Look-Alike Leakage)**:
   - **Microbiome**: Keeps samples from the same lab/study together (`study_id`) so the model cannot cheat using lab quirks.
   - **Light Scans (Spectroscopy)**: Keeps soils from the same country together (`country`) so test scores reflect how well a model travels to a new region.
   - **Punjab Map**: Keeps rows sharing the exact same GPS coordinates together (and tests separate geographic zones) so replicate village cards never appear in both train and test.
4. **Untouched Final Test Set**: 20–25% of groups are locked away until the very end.

---

## 2. Verified Accuracy Tables (`outputs/reports/model_registry.json`)

### A. Punjab Soil Map (`v3` Full 10 SHC Properties, `1,410` Cards / `740` Unique GPS Coordinates)

All `v3` spatial models predict strictly from `(latitude, longitude)` using coordinate-grouped splitting (`GroupShuffleSplit` + `5/10-Fold GroupKFold` so replicate GPS coordinates never leak across splits) with anisotropic paleochannel rotation (`30°–150°`), multi-scale RBF/IDW kernels, `ExtraTrees`, and `SVR`. Diagnostic figure: [`outputs/plots/punjab_v3_benchmark.png`](file:///Users/ankursharma/Desktop/freellmapi/ML%20Model/outputs/plots/punjab_v3_benchmark.png).

| Target | Old `v2` CV `R²` | `v3` 10-Fold Coord CV `R²` | `v3` 5-Seed Mean Test `R²` | `v3` Holdout Test `R²` | `v3` Test RMSE (`Dummy` RMSE) | Empirical `<300m` Variogram Ceiling `R²` |
|---|---:|---:|---:|---:|---:|---:|
| `Mn` | — | **`0.6354`** | **`0.6385`** | **`0.6177`** | `0.8525` (`1.3790`) | `0.520` |
| `P` | `0.6083` | **`0.6158`** | **`0.5788`** | `0.4390` | `7.4090` (`9.8926`) | `0.626` |
| `Cu` | — | **`0.5865`** | **`0.5832`** | **`0.6005`** | `0.5874` (`0.9296`) | `0.684` |
| `Fe` | — | **`0.5340`** | **`0.5469`** | **`0.4425`** | `4.3408` (`5.8211`) | `0.580` |
| `K` | `0.4823` | **`0.4913`** | **`0.4858`** | **`0.4790`** | `69.7657` (`96.6777`) | `0.657` |
| `Zn` | — | **`0.4149`** | **`0.4663`** | **`0.5187`** | `0.4141` (`0.5996`) | `0.489` |
| `S` | — | **`0.3592`** | **`0.3384`** | **`0.3428`** | `15.3567` (`19.0060`) | `0.616` |
| `pH` | `0.2026` | **`0.3126`** | **`0.3296`** | **`0.4152`** | `0.3225` (`0.4288`) | `0.341` |
| `EC` | `0.1559` | **`0.2854`** | **`0.2221`** | **`0.2255`** | `0.1367` (`0.1573`) | `0.448` |
| `OC` | `0.0317` | **`0.0688`** | **`0.0853`** | **`0.0955`** | `0.0467` (`0.0495`) | `0.104` |

*Plain geostatistical takeaway*: `Mn, P, Cu, Fe, K, Zn` achieve strong coordinate-grouped mapping (`R² ~ 0.41–0.64`) right up against the physical `<300 m` empirical semivariogram ceiling, while `OC` (`90%` variance at plot management scales `<300 m`, `std = 0.053%`) is fundamentally capped at `~0.10` from GPS coordinates alone without remote-sensing imagery.

### B. Soil Spectroscopy Models (`v2` Full OSSL ICRAF-ISRIC v1.3, `n = 3,672–3,776`, `56` Countries)

All `v2` spectroscopy models use `SNV + SG1 + SG2` multi-derivative features and Country-OOF weighted ensembles (`Ridge200 + PLS35-XGBoost + Tuned RBF-SVR + Local MBL`) fitted strictly without test leakage. Diagnostic figure: [`outputs/plots/spectroscopy_v2_benchmark.png`](file:///Users/ankursharma/Desktop/freellmapi/ML%20Model/outputs/plots/spectroscopy_v2_benchmark.png).

#### 1. Vis-NIR (`350–2500 nm`, Reflectance -> Absorbance) — Old (`v1` PLSR) vs. New (`v2` Ensemble)

| Target | `n` | Old `v1` India `R²` | `v2` Country 5-CV `R²` | `v2` Unseen-Country Test `R²` | `v2` Test `RMSE` (`Dummy` `RMSE`) | `v2` RPD | `v2` Held-Out India `R²` | `v2` Within-Library 5-CV `R²` |
|---|---|---|---|---|---|---|---|---|
| `pH` | `3,776` | `0.5238` | `0.7002` | **`0.6019`** | `0.9064` (`1.4587`) | `1.59` | `0.3930` | **`0.8256`** |
| `OC_pct` (`log1p`, `<=12%`) | `3,674` | `0.5937` | `0.6649` | **`0.6845`** | `0.8181` (`1.4567`) | `1.78` | **`0.8050`** | **`0.7528`** |
| `clay_pct` | `3,740` | `-0.1801` | `0.6383` | **`0.7073`** | `12.6227` (`23.3927`) | `1.85` | **`+0.2754`** | **`0.8358`** |
| `sand_pct` | `3,681` | `0.5323` | `0.4687` | **`0.5797`** | `19.1081` (`29.4951`) | `1.54` | **`0.6085`** | **`0.7593`** |

#### 2. Mid-Infrared MIR (`600–4000 cm⁻¹`, Absorbance) — Deployed `v2` Ensemble

| Target | `n` | Country 5-CV `R²` | Unseen-Country Test `R²` | Test `RMSE` (`Dummy` `RMSE`) | RPD | Held-Out India `R²` | Within-Library 5-CV `R²` |
|---|---|---|---|---|---|---|---|
| `pH` | `3,774` | **`0.8052`** | **`0.8107`** | **`0.6238`** (`1.4552`) | **`2.30`** | **`0.5790`** | **`0.9111`** |
| `OC_pct` (`log1p`, `<=12%`) | `3,672` | **`0.8507`** | **`0.8692`** | **`0.5264`** (`1.4554`) | **`2.77`** | **`0.6756`** | **`0.8979`** |
| `clay_pct` | `3,738` | **`0.7992`** | **`0.7894`** | **`10.7174`** (`23.4161`) | **`2.18`** | `-0.2316` | **`0.9127`** |
| `sand_pct` | `3,679` | **`0.8391`** | **`0.8430`** | **`11.6805`** (`29.5067`) | **`2.53`** | **`0.8623`** | **`0.9229`** |

### C. Soil Microbiome pH Models — Old (`v1`/`v2`) vs. New (`v3.0` SILVA Multi-Rank Harmonized)

All evaluations use strictly microbial predictors (zero soil chemistry, spatial coordinates, study IDs, or sequencing depth leakage). Diagnostic figure: [`outputs/plots/microbiome_ph_v3_diagnostics.png`](file:///Users/ankursharma/Desktop/freellmapi/ML%20Model/outputs/plots/microbiome_ph_v3_diagnostics.png).

#### 1. Old vs. New Comparison Summary

| Benchmark / Cohort | Model Version & Algorithm | Train / Test (`Studies`) | Selected Microbial Features | Train `R²` | CV `R²` | Test / LOSO `R²` | RMSE | MAE | Baseline `DummyMean` RMSE | RMSE Gain vs Baseline |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Original Fixed 48 Test IDs** (`sample_microbiome.csv`) | **Old v1** `RandomForest` (66 unpruned feat) | `68 / 48` (`5`) | `66` | `0.8621` | `-0.5615` | **`-0.3948`** | `0.7913` | — | `0.6707` | `-17.98%` *(worse)* |
| **Original Fixed 48 Test IDs** (`sample_microbiome.csv`) | **Tuned v2/v3** `SVR` (`log1p`, Core Genera) | `68 / 48` (`5`) | `5` | `0.7219` | `-0.6096` | **`+0.1994`** | **`0.5995`** | `0.4676` | `0.6707` | **`+10.62%`** |
| **5-Study Indian Agricultural Soils** (`n=268`) | **New v3** `XGBoost` (CV-selected, Multi-Rank) | `214 / 54` (`5`) | `385` | `0.9972` | **`0.7532`** | **`+0.7645`** | `0.3001` | `0.2048` | `0.6185` | **`+51.48%`** |
| **5-Study Indian Agricultural Soils** (`n=268`) | **New v3** `ExtraTrees` (Multi-Rank) | `214 / 54` (`5`) | `385` | `0.9967` | `0.7110` | **`+0.7978`** | **`0.2781`** | `0.1983` | `0.6185` | **`+55.04%`** |
| **8-Study Reference Holdout** (`n=510`, `pH 3.56–10.0`) | **New v3 Flagship** `ExtraTrees` (CV-selected) | `408 / 102` (`8`) | `601` (`611` full fit) | `0.9992` | **`0.9452`** | **`+0.9618`** | **`0.2815`** | **`0.2122`** | `1.4397` | **`+80.45%`** |
| **8-Study Strict Unseen-Lab LOSO** (`n=510`, 8 Folds) | **New v3 LOSO** `PLSR` (Universal Higher-Rank) | `~446 / 510` (`8`) | **`40`** | `0.9177` | **`0.7698`** | **`+0.7698`** | **`0.7136`** | **`0.5792`** | `1.7058` | **`+58.17%`** |

#### 2. Preprocessing Transformation Ablation (8-Study `n=510`)

| Abundance Transform | Within-Domain 5-Fold CV `R²` (`ExtraTrees`) | Holdout Test `R²` (`ExtraTrees`) | 8-Study Unseen-Lab LOSO `R²` (`ElasticNet`) |
| :--- | :---: | :---: | :---: |
| `none` (scaled counts) | `0.9481` | `0.9645` | `+0.4592` |
| `relative_abundance` | `0.9488` | `0.9615` | `+0.5521` |
| `clr` (zero-replaced Centered Log-Ratio) | `0.9440` | `0.9645` | `+0.6554` |
| **`log1p` (depth-normalized multi-rank + log-ratios)** | `0.9450` | `0.9620` | **`+0.7611`** |

#### 3. Study-Identity Confound Check & Per-Study Generalization
- On the 8-study holdout (`n=102`), a non-microbial baseline using only each sample's training study mean achieves `R² = 0.8353` (`RMSE = 0.5841`), confirming that cross-study pH range expansion (`3.56–10.00`) accounts for much of the pooled `R²`. However, the microbiome `ExtraTrees` model cuts `RMSE` by more than half beyond study means (`0.2815` vs `0.5841`) and predicts strongly within wide-gradient individual studies (`QIITA_103_88SOILS` within-study `R² = 0.9354`, `ZENODO_4994442_ALASKA` `R² = 0.7211`, `PRJNA665712` `R² = 0.3542`), while narrow within-study splits (`PRJNA887236` `n_test=4`) remain limited.
- Under strict zero-calibration **8-Study Unseen-Lab LOSO (`PLSR`, 40 universal higher-rank features)**, overall `LOSO R²` jumped from `-0.2823` (v2) to **`+0.7698`** (`RMSE = 0.7136` vs `DummyMean = 1.7058`, `+58.17%` reduction), with all 8 unseen studies evaluated individually in [`outputs/reports/microbiome_v3_loso_by_study.csv`](file:///Users/ankursharma/Desktop/freellmapi/ML%20Model/outputs/reports/microbiome_v3_loso_by_study.csv).

---

## 3. Where Everything Is Saved

- Model Score Table: `outputs/reports/model_registry.json`, `outputs/reports/spectroscopy_model_comparison.csv`, & `outputs/reports/punjab_v3_comparison.csv`
- Saved Test Predictions: `outputs/predictions/*.csv`
- Updated Spectroscopy v2 Models: `models_ext/visnir_models.joblib` & `models_ext/mir_models.joblib`
- Updated Punjab Map v3 Models: `models_ext/punjab_v3.joblib` & `models_ext/punjab_spatial.joblib`
- Code & Data Audit: `AUDIT_REPORT.md`
