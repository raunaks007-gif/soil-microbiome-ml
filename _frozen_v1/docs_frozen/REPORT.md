# Soil Microbiome to Soil Health Prediction Across Indian and Indo-Gangetic Plain Agricultural Soils

## Abstract
Soil microbial communities respond sensitively to soil chemistry, crop management, and climate, raising the question of whether 16S rRNA amplicon profiles can predict soil health properties on completely unseen studies. Following a systematic audit of 19 candidate datasets across NCBI BioProject, SRA, BioSample, and EuropePMC, we assembled a 5-study Indian agricultural cohort (**268 raw samples, 266 passing >= 5,000-read QC**) spanning wheat, rice–wheat–greengram, peanut, and chickpea systems using Tier 1 bioinformatics (`cutadapt`, per-study `DADA2`, and `SILVA 138.1` genus harmonization). Because Soil Organic Carbon (`SOC`) was available in only 2 qualifying studies (`n = 55`), automated target selection chose **soil pH** (`n = 266`, 5 studies) as the primary target. Beta-diversity PERMANOVA on Aitchison distances revealed strong study-level batch effects (`study_id R² = 0.3493, p = 0.001` vs `pH_class R² = 0.0864, p = 0.001`). Under strict nested Leave-One-Study-Out (LOSO) cross-validation, microbiome models (`RandomForest` on CLR-transformed genera, balanced accuracy `0.592 ± 0.354`) outperformed the Dummy majority baseline (`0.167`) but **did not beat** the geographic/compartment baseline (`Set A LogisticRegression`, `0.673 ± 0.260`), and a 200-shuffle within-study permutation test was not statistically significant (`p = 0.0647`). Cross-study continuous pH regression yielded negative `R²` across all models (best pooled held-out `R² = -0.277` for `Set A Ridge` vs `-0.446` for `Set C Ridge`, and `-0.495` for `Dummy`) due to large inter-study pH baseline shifts and narrow within-study variance. Thus, current public Indian 16S datasets do not yet support cross-study microbiome generalization over simple location metadata without standardized multi-site sampling and paired Soil Health Card chemistry.

---

## 1. Introduction
Agricultural soils host billions of bacteria and archaea per gram, especially in the **rhizosphere** (the thin zone of soil directly surrounding plant roots). In intensive wheat–rice rotations of Punjab and the wider Indo-Gangetic Plain (IGP), monitoring soil health indicators such as **soil organic carbon (SOC)**, **pH**, **electrical conductivity (EC)**, and available **N, P, K** is vital for sustainable productivity. Because 16S rRNA gene amplicon sequencing profiles microbial communities at scale, machine learning (ML) could potentially infer soil health or identify **plant growth-promoting rhizobacteria (PGPR)** indicators (Pace et al., 2025; Aghdam et al., 2024).

However, combining microbiome datasets from different laboratories introduces severe **batch effects**—technical variation from DNA extraction kits, PCR primers, sequencing platforms, and read lengths—which can cause **data leakage** if models are evaluated using random sample-level splits. This project asks a strict, realistic scientific question:

> *"Does adding microbiome information improve prediction of soil health on completely unseen studies, compared with using environmental/location baselines alone?"*

---

## 2. Data

### 2.1 Study Discovery, Inclusion Criteria, and Audit
Candidate studies were required to: (1) sample soil or rhizosphere; (2) provide 16S rRNA amplicon data (or published genus/ASV tables); (3) include at least 10 samples; (4) report at least one measured soil chemistry variable or soil-health label per sample; and (5) originate in India (primary) or the wider IGP including Pakistan Punjab (secondary, flagged).

| BioProject / ID | Reference / Source | Region & Crop | Samples (Included) | Chemistry Available | Included? | Decision Reason |
|---|---|---|---|---|---|---|
| **PRJNA887236** | Kumar et al. (2023), *Front. Plant Sci.* (`PMC10226189`) | Uttar Pradesh (Upper IGP), Wheat rhizosphere | 20 (20) | Per-sample SOC, pH, EC, N, P, K, S, Fe + GPS | **Yes** | Meets all criteria; IGP wheat rhizosphere |
| **PRJNA914075** | Kumar et al. (2023), *Front. Microbiol.* (`PMC10356824`) | Patna, Bihar (Eastern IGP), Rice–wheat–greengram | 35 (35) | Scenario-level SOC, pH, EC, N, P, K, Fe, Mn, Zn, Cu | **Yes** | Meets all criteria (`A1..G5` mapped via Fig S1) |
| **PRJNA665712** | Hinsu et al. (2021), *Sci. Rep.* (`PMC8408145`) | Gujarat, Peanut rhizosphere & bulk | 117 (90) | Per-sample BioSample pH | **Yes** | 90 16S AMPLICON runs with pH (11 WGS & unlabelled excluded) |
| **PRJNA851912** | *Sci. Rep.* (2024, `PMC11079051`) | Gujarat (13 farms), Peanut rhizosphere | 88 (75 raw, 73 QC) | Per-sample BioSample pH | **Yes** | 75 CI rhizosphere runs (13 cultured excluded; 2 `< 5,000` reads flagged) |
| **PRJNA1126111** | ICAR-IISS Bhopal (NCBI BioProject) | Madhya Pradesh, Chickpea/agricultural bulk | 48 (48) | Per-sample BioSample pH | **Yes** | 48 agricultural soil 16S runs with pH |
| `PRJEB24037` | Seed BioProject | Punjab, Rice PSB | 0 (0) | None | No | 0 runs and 0 BioSamples deposited |
| `PRJNA574892` | `PMC11671494` (2024) | Pakistan, Basmati rice (leaf + soil) | 15 (0) | None per sample | No | Pakistan; mixed leaf/soil; no soil chemistry |
| `PRJNA544498` | Data in Brief (2022, `PMC8956909`) | Kallar Syedan, Pakistan, Maize/wheat | 4 (0) | Bulk depth summary | No | `n = 4 < 10` minimum and Pakistan |
| `PRJNA563825` | `PMC7399647` (2020) | Karnal, Haryana (IGP), Rice–wheat CA | 6 (0) | Scenario SOC, pH, EC, N, P, K | No | Only 6 pooled SRA runs (`< 10`) |
| `PRJNA719998` | `PMC10307972` (2023) | Hyderabad, Pigeonpea–castor | 9 (0) | Treatment SOC, N, P, K | No | Only 9 runs (`< 10`) |
| `PRJNA544901` | `PMC7283456` (2020) | Meghalaya, Pea in rice rotation | 36 (0) | Treatment SOC, pH, N, P, K | No | No published mapping from `B01..R18` to Table 1 |
| `PRJNA730654` | NCBI BioProject | Kashmir, Wild *Leucanthemum* | 32 (0) | pH, SOC, N | No | Fungal ITS amplicon, not 16S |
| `PRJEB88143`, `PRJNA1209648`, `PRJNA1012368`, `PRJNA790010`, `PMC6764247` | Various | Gujarat / Haryana / UP / Kerala | 10–108 (0) | Figures only or missing | No | No numeric sample-level soil chemistry |
| `PRJNA1171966`, `PRJEB103795` | `PMC12016423`, `PMC13525719` | India (nodules) / Kenya (soil) | 156 / >40 (0) | Soil properties | No | Root nodules (`PRJNA1171966`) or non-India (`PRJEB103795`) |

Full audit details are in [DATA_AUDIT.md](../DATA_AUDIT.md) and [data_audit.csv](tables/data_audit.csv).

### 2.2 Primary Target Selection
Under our pre-specified target rules (variable with the most labelled samples present in `>= 3` studies and `>= 40` samples, preferring `SOC`):
- **`SOC`** was available in only **2 qualifying studies** (`PRJNA887236`: 0.143–0.857%, `n = 20`; `PRJNA914075`: 0.862–0.965%, `n = 35`; total `n = 55`), failing the `>= 3` studies threshold.
- **`pH`** was available across all **5 qualifying studies** (`n = 268` raw, `n = 266` post-QC, range `6.82–10.00`): `PRJNA887236` (`7.27 ± 0.32`), `PRJNA914075` (`7.31 ± 0.11`), `PRJNA851912` (`7.71 ± 0.15`), `PRJNA665712` (`8.60 ± 0.31`), and `PRJNA1126111` (`8.61 ± 0.61`). Therefore, **soil pH** was selected as the primary target.

---

## 3. Methods (Plain-Language Overview)

1. **Tier 1 Sequence Processing (`cutadapt` + `DADA2` + `SILVA 138.1`)**: Raw **FASTQ** sequencing files were fetched from NCBI SRA via `prefetch` and `fasterq-dump` (total 9.46 GB, under the 30 GB cap). Following resource rules for 16 GB RAM, paired reads were deterministically subsampled (`seed = 42`) to at most 30,000 read pairs per sample. **Primers** (short PCR adapter sequences) were detected and removed with `cutadapt` where present (`PRJNA1126111` V3 341F/518R; `PRJNA665712` & `PRJNA851912` V3-V4 341F/805R; `PRJNA887236` bidirectional V3-V4; `PRJNA914075` pre-trimmed). Each study was denoised **separately** with **DADA2** to infer exact **Amplicon Sequence Variants (ASVs)** rather than 97% **OTUs**, filtering ultra-rare `< 5`-read ASVs prior to chimera removal and **SILVA 138.1** taxonomic assignment. ASVs were collapsed and harmonized into a cross-study **genus table** (`1,148` genera, ambiguous/uncultured labels unified to `"Unclassified"`). Samples with `< 5,000` non-chimeric reads were excluded from modelling (`n = 2` in `PRJNA851912`).
2. **Exploratory Diversity & Batch-Effect Check**: Within-sample (**alpha**) diversity was measured via Shannon index and observed genera. Between-sample (**beta**) diversity used **Aitchison distance** (Euclidean distance on **CLR-transformed** counts, which handles **compositional** relative-abundance constraints). **PCoA** and **PERMANOVA** (999 permutations) quantified variance (`R²`) explained by `study_id`, `crop`, and `pH_class`.
3. **Leakage-Safe Feature Construction**: All preprocessing parameters—genus prevalence filtering (`>= 10%` of samples in `>= 2` studies), CLR transformation (`pseudocount = 0.5`), training-fold median imputation for missing coordinates (`1` missing `latitude`/`longitude` in `PRJNA887236`), and `StandardScaler`—were fitted **strictly inside each training fold**. Because no non-target soil chemistry column was shared across all 5 studies, three feature sets were compared: **Set A** (environmental/spatial baseline: `latitude`, `longitude`, `is_rhizosphere`), **Set B** (microbiome CLR genera only), and **Set C** (microbiome + Set A). All target columns (`pH`, `SOC`, `soil_health_class`) were barred from features (**label-leakage rule R5**).
4. **Nested LOSO Evaluation & Baselines**: Outer **Leave-One-Study-Out (LOSO)** CV held out each entire study once (`5` folds), with inner **GroupKFold** (`4` folds) tuning **hyperparameters** for **Logistic Regression** (L2, `class_weight="balanced"`), **Ridge** regression, **Random Forest**, and **XGBoost**, alongside **Dummy** baselines. Continuous `pH` was evaluated with `R²`, `RMSE`, and `MAE` (both per-study mean and pooled held-out predictions), and `pH` tertile classes (`Low/Medium/High` computed strictly on each outer training fold) were evaluated with **balanced accuracy**, **macro-F1**, and one-vs-rest **ROC-AUC**. Statistical significance of the top microbiome classifier was tested via a 200-shuffle within-study **permutation test** and a **learning curve** (`1–4` training studies).
5. **Interpretation (`SHAP`)**: **SHAP** values were computed strictly on held-out LOSO test folds to rank the top 20 genera, effect directions, and cross-fold stability, alongside an optional sensitivity analysis using per-study CLR mean-centering.

---

## 4. Results

Across the **5 included Indian agricultural studies (`n = 266` QC-passing samples out of `268`, with `288` prevalent genera in the cross-study feature dictionary)**, raw sequence processing retained a study-median of `9,380` to `20,443` non-chimeric reads per sample (`sequence_qc.csv`, `rarefaction_curves.png`).

### 4.1 Batch Effects Dominate Over Soil pH Biology
PERMANOVA on Aitchison distances confirmed that technical/study identity is the dominant source of microbiome variation (`study_id`: `pseudo-F = 35.03, R² = 0.3493, p = 0.001`; `crop`: `R² = 0.2955, p = 0.001`), exceeding the variance explained by soil pH tertile (`pH_class`: `pseudo-F = 12.44, R² = 0.0864, p = 0.001`) by more than fourfold (`permanova_results.csv`, `pcoa_aitchison_batch_check.png`). Consequently, random sample-level splits would severely overstate generalization, and **only LOSO results are scientifically valid**.

### 4.2 Unseen-Study Model Performance vs. Baselines

**Classification (pH Tertiles on Training Fold, 5-Study LOSO):**

| Feature Set | Model | Balanced Accuracy (Mean ± SD) | Macro-F1 (Mean ± SD) | ROC-AUC OvR (Mean ± SD) |
|---|---|---|---|---|
| Baseline | Dummy (Majority) | 0.167 ± 0.236 | 0.061 ± 0.116 | 0.500 ± 0.000 |
| **A (Env/Location)** | **LogisticRegression** | **0.673 ± 0.260** | **0.459 ± 0.444** | 0.637 ± 0.120 |
| A (Env/Location) | RandomForest / XGBoost | 0.424 ± 0.287 | 0.190 ± 0.232 | 0.634 ± 0.155 |
| B (Microbiome) | LogisticRegression | 0.413 ± 0.208 | 0.226 ± 0.168 | 0.558 ± 0.268 |
| **B (Microbiome)** | **RandomForest** | **0.592 ± 0.354** | **0.387 ± 0.417** | **0.655 ± 0.200** |
| B (Microbiome) | XGBoost | 0.541 ± 0.353 | 0.266 ± 0.201 | 0.510 ± 0.162 |
| C (Combined) | LogisticRegression | 0.418 ± 0.192 | 0.228 ± 0.178 | 0.563 ± 0.255 |
| C (Combined) | RandomForest | 0.572 ± 0.327 | 0.392 ± 0.407 | 0.655 ± 0.185 |
| C (Combined) | XGBoost | 0.567 ± 0.271 | 0.313 ± 0.227 | 0.547 ± 0.146 |

**Regression (Continuous pH, 5-Study LOSO):**

| Feature Set | Model | Per-Study R² (Mean ± SD) | Per-Study RMSE (Mean ± SD) | Pooled Held-Out R² | Pooled Held-Out RMSE |
|---|---|---|---|---|---|
| Baseline | Dummy (Mean) | -18.230 ± 25.376 | 0.818 ± 0.158 | -0.495 | 0.792 |
| **A (Env/Location)** | **Ridge** | -19.270 ± 28.231 | **0.696 ± 0.236** | **-0.277** | **0.732** |
| B (Microbiome) | Ridge | -11.224 ± 11.478 | 0.718 ± 0.220 | -0.465 | 0.784 |
| B (Microbiome) | XGBoost | **-8.274 ± 7.496** | 0.726 ± 0.292 | -0.549 | 0.806 |
| **C (Combined)** | **Ridge** | -11.186 ± 11.689 | **0.708 ± 0.245** | -0.446 | 0.779 |
| C (Combined) | RandomForest | -24.640 ± 31.045 | 0.939 ± 0.215 | -1.137 | 0.947 |

**Plain-Language Verdict (`verdict.txt`)**:
- Neither microbiome-only (`Set B + RandomForest`: `0.592`) nor combined (`Set C + RandomForest`: `0.572`) beat the simple spatial/compartment baseline (`Set A + LogisticRegression`: `0.673`) on held-out classification balanced accuracy (`-0.082` vs Set A), though both beat the Dummy baseline (`+0.425`).
- In the **200-shuffle within-study label permutation test** (`permutation_test.csv`, `performance_permutation_test.png`), `Set B + RandomForest` achieved `p = 0.0647`—**not statistically distinguishable from chance at alpha = 0.05**.
- The **learning curve** (`learning_curve.csv`) improved from `0.379 ± 0.361` (1 training study) to `0.454 ± 0.325` (2 studies), `0.452 ± 0.303` (3 studies), and `0.577 ± 0.308` (4 studies), showing high cross-study variance.
- In regression, **pooled held-out `R²` was negative for every model** (`-0.277` to `-1.137`), and per-study `R²` was even more negative (`-8.27` to `-33.91`) because narrow within-study pH spread (e.g., `PRJNA914075` `std = 0.114`) amplifies cross-study bias errors (`~0.7–0.9` pH units) in the denominator of `R²`.

### 4.3 Held-Out SHAP Interpretation & Sensitivity Analysis
Held-out SHAP analysis on the best microbiome regression model (`Set C + Ridge`, `shap_top20_genera.csv`, `shap_summary_top20.png`) identified consistent bacterial drivers across LOSO folds (`Agromyces` stability `0.80`, negative pH association; `YC-ZSS-LKJ147`, `Mle1-7`, `Novosphingobium`, `Microvirga`, `Pseudarthrobacter`, `Luteitalea` stability `0.60`; plus known soil-cycling taxa `Nitrospira` and `Solirubrobacter`). All supporting literature columns are explicitly marked `TO FILL BY STUDENT` (Rule R7).

| Genus | Mean \|SHAP\| | Effect Direction | Fold Stability | Known Soil / PGPR Role | Supporting Reference |
|---|---|---|---|---|---|
| *Agromyces* | 0.04299 | Higher abundance -> Lower pH | 0.80 | Soil/rhizosphere actinobacterium | TO FILL BY STUDENT |
| *Geodermatophilus* | 0.04028 | Higher abundance -> Higher pH | 0.40 | Soil/rhizosphere actinobacterium | TO FILL BY STUDENT |
| *Candidatus Entotheonella* | 0.03798 | Higher abundance -> Higher pH | 0.40 | Soil/rhizosphere taxon | TO FILL BY STUDENT |
| *Novosphingobium* | 0.03426 | Higher abundance -> Lower pH | 0.60 | Soil/rhizosphere alphaproteobacterium | TO FILL BY STUDENT |
| *Microvirga* | 0.03401 | Higher abundance -> Lower pH | 0.60 | Root-nodule / rhizosphere alphaproteobacterium | TO FILL BY STUDENT |
| *Pseudarthrobacter* | 0.03391 | Higher abundance -> Lower pH | 0.60 | Soil actinobacterium | TO FILL BY STUDENT |
| *Nitrospira* | 0.03287 | Higher abundance -> Lower pH | 0.40 | Nitrite oxidation (nitrification) | TO FILL BY STUDENT |
| *Luteitalea* | 0.03263 | Higher abundance -> Higher pH | 0.60 | Soil acidobacterium | TO FILL BY STUDENT |
| *Solirubrobacter* | 0.03075 | Higher abundance -> Higher pH | 0.20 | Soil organic matter decomposition | TO FILL BY STUDENT |
| *Ensifer* | 0.02954 | Higher abundance -> Lower pH | 0.20 | Rhizobiaceae / nitrogen fixation | TO FILL BY STUDENT |

*(See [shap_top20_genera.csv](tables/shap_top20_genera.csv) for all 20 top genera.)*

**Sensitivity Analysis (Per-Study Centered CLR, `sensitivity_centered_clr_setC.csv`)**: Mean-centering CLR features within each study degraded Set C performance (classification balanced accuracy fell from `0.572` to `0.439` for Random Forest and `0.567` to `0.446` for XGBoost; Ridge regression RMSE worsened from `0.708` to `0.981`), showing that removing study-level CLR means discards real regional soil-pH shifts alongside technical batch offsets.

---

## 5. Discussion
Why did microbiome features fail to outperform simple location/compartment metadata (`Set A`) across unseen Indian studies? First, **geographic confounding** is strong: the two IGP cereal studies (`PRJNA887236` in UP and `PRJNA914075` in Bihar) have near-neutral soils (`pH 7.27–7.31`), whereas the Central/Western Indian peanut and chickpea studies (`PRJNA665712`, `PRJNA1126111`) are alkaline (`pH 8.60–8.61`). Latitude and longitude alone capture this regional shift, whereas 288 genus features suffer from high dimensionality (`p > n`) and technical batch variance (`R² = 34.9%`). Second, `SOC`—our biologically preferred soil-health indicator—was unavailable in 3 of the 5 studies, highlighting a critical metadata gap in public Indian SRA submissions.

---

## 6. Limitations
1. **Small study count (`5` studies, `n = 266`)**: With only 5 outer LOSO folds, performance standard deviations are wide (`±0.26–0.35`).
2. **Dominant batch effects**: Different primer regions (`V3` vs `V3-V4`), sequencing lengths (`150 bp` vs `250–290 bp`), and subsampling (`30,000` reads/sample) create strong inter-study separation (`PERMANOVA R² = 0.3493`).
3. **Label resolution & missing chemistry**: `PRJNA914075` reports scenario-level mean chemistry rather than per-replicate measurements, and `PRJNA665712`, `PRJNA851912`, and `PRJNA1126111` report only `pH` in BioSample without `SOC`, `N`, `P`, `K`, or `EC`.
4. **Region mismatch**: Seed BioProject `PRJEB24037` (Punjab rice) had zero deposited runs, so none of the 5 included studies were sampled inside Indian Punjab itself (the closest IGP studies are UP and Bihar).
5. **Correlation, not causation**: Observational 16S associations reflect microbial responses to soil pH as much as microbial modification of soil health, and 16S taxonomy does not directly measure functional gene activity.

---

## 7. Future Work
1. **Paired Punjab Field Sampling**: Collect wheat–rice rhizosphere and bulk soils across Punjab districts paired directly with **Soil Health Card** laboratory chemistry (`SOC`, `N`, `P`, `K`, `pH`, `EC`) under a single standardized V3-V4 sequencing protocol.
2. **Shotgun Metagenomics & Functional Profiling**: Move beyond 16S genus markers (or predicted `PICRUSt2` pathways) to shotgun metagenomics to directly quantify carbon-cycling, N-fixation, and P-solubilization genes.
3. **Growth-Stage Time Series & qPCR Panels**: Sample across tillering, flowering, and harvest stages, and validate candidate indicator genera (e.g., *Agromyces*, *Nitrospira*, PGPR taxa) with targeted **qPCR**.
4. **Agronomic Integration**: Link validated microbiome indicators with PGPR biofertilizer recommendations and satellite remote-sensing yield models.

---

## 8. References
1. Pace R. et al. (2025). Artificial intelligence in soil microbiome analysis: a potential application in predicting and enhancing soil health - a review. *Discover Applied Sciences*. [Allowed reference — publication details TO VERIFY]
2. Aghdam R., Tang X. et al. (2024). Human limits in machine learning: prediction of potato yield and disease using soil microbiome data. *BMC Bioinformatics* (arXiv:2306.11157). [Allowed reference — volume/pages TO VERIFY]
3. Kumar M., Ansari W.A., Zeyad M.T., et al. (2023). Core microbiota of wheat rhizosphere under Upper Indo-Gangetic plains and their response to soil physicochemical properties. *Frontiers in Plant Science*, 14:1186162 (`PMC10226189`, `PRJNA887236`).
4. Kumar R., Choudhary J.S., Naik S.K., et al. (2023). Influence of conservation agriculture-based production systems on bacterial diversity and soil quality in rice-wheat-greengram cropping system in eastern Indo-Gangetic Plains of India. *Frontiers in Microbiology*, `10.3389/fmicb.2023.1181317` (`PMC10356824`, `PRJNA914075`).
5. Hinsu A.T., Panchal K.J., Pandit R.J., Koringa P.G., Kothari R.K. (2021). Characterizing rhizosphere microbiota of peanut (*Arachis hypogaea* L.) from pre-sowing to post-harvest of crop under field conditions. *Scientific Reports*, `10.1038/s41598-021-97071-3` (`PMC8408145`, `PRJNA665712`).
6. *Scientific Reports* (2024). Metagenomic evaluation of peanut rhizosphere microbiome from the farms of Saurashtra regions of Gujarat, India. `10.1038/s41598-024-61343-5` (`PMC11079051`, `PRJNA851912`).
7. ICAR-IISS Bhopal (2024). Analysis of impact of agricultural practices on soil microbiome in central India. NCBI BioProject `PRJNA1126111`.
8. Gosal S.K. et al. Isolation and molecular characterisation of diazotrophic growth-promoting bacteria from wheat rhizospheric soils of Punjab. *Soil Research*. [Allowed reference — year/pages TO VERIFY]
9. *3 Biotech* (2015). Delineating bacterial community structure of polluted soil samples collected from cancer prone belt of Punjab, India. DOI `10.1007/s13205-014-0270-5`. [Allowed reference — authors/pages TO VERIFY]
10. *Frontiers / PMC* (`PMC10180744`). Artificial Intelligence: A Promising Tool in Exploring the Phytomicrobiome in Managing Disease and Promoting Plant Health. [Allowed reference — citation TO VERIFY]
11. `PMC13515909` (2026). Engineering Plant-Associated Soil Microbiomes for Sustainable and Climate-Resilient Agriculture. [Allowed reference — citation TO VERIFY]
