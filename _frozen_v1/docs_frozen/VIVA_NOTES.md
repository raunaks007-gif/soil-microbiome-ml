# Viva Voce Study Notes (B.Tech Biotechnology)

These notes explain each phase of the pipeline in plain language—what it does, why it is needed, and what can go wrong—followed by 15 likely oral-exam (viva) questions and concise model answers.

---

## Phase-by-Phase Viva Summary

### Phase 0: Environment Setup & Resource Audit
- **What it does**: Creates isolated, reproducible software environments (`environment.yml` for Python 3.11 ML/statistics, `environment_bioinfo.yml` for `sra-tools`, `cutadapt`, and R `dada2`), records CPU/RAM/disk resources, and sets a fixed random seed (`seed=42`).
- **Why it is needed**: Bioinformatics and ML packages have strict version dependencies; isolating environments prevents dependency conflicts and ensures the entire project can be reproduced on another machine.
- **What could go wrong**: Running out of disk space during raw sequence downloads, or package version mismatches causing silent numerical differences.

### Phase 1: Data Discovery & Audit
- **What it does**: Queries NCBI BioProject, SRA, BioSample, ENA, and EuropePMC to find Indian/Indo-Gangetic Plain (IGP) 16S rRNA soil/rhizosphere studies, verifies whether raw reads and soil chemistry actually exist, and builds a unified `metadata.csv` and `DATA_AUDIT.md`.
- **Why it is needed**: Public databases often contain incomplete submissions (e.g., `PRJEB24037` has zero deposited runs) or non-target amplicons (e.g., `PRJNA730654` is fungal ITS, not bacterial 16S). Auditing prevents garbage-in, garbage-out.
- **What could go wrong**: Missing sample-to-treatment keys, unit mismatches (e.g., g/kg vs % SOC, uS/cm vs dS/m EC), or accidentally mixing non-soil/non-16S samples.

### Phase 2: Sequence Processing (Tier 1: cutadapt + DADA2 + SILVA 138.1)
- **What it does**: Inspects raw FASTQ files for primer prefixes, trims primers if present (`cutadapt`), denoises paired-end reads into exact Amplicon Sequence Variants (ASVs) per study (`dada2`), removes chimeras, assigns taxonomy against SILVA 138.1, harmonizes genus names, and flags low-read samples (`< 5,000` reads).
- **Why it is needed**: Different studies use different PCR primers, read lengths, and sequencing error profiles, so DADA2 must learn error rates per study separately. Merging at the genus level allows cross-study comparison.
- **What could go wrong**: Over-aggressive truncation can eliminate paired-end overlap; failing to remove primers or chimeras creates spurious ASVs; low-depth samples distort diversity and relative abundances.

### Phase 3: Exploratory Data Analysis & Batch-Effect Check
- **What it does**: Computes alpha diversity (Shannon, observed genera), applies CLR + Aitchison distance for beta diversity, plots PCoA colored by study, crop, and target class, and runs PERMANOVA (999 permutations) to quantify variance explained (`R2`) by `study_id` vs biology.
- **Why it is needed**: Combining studies from different labs and primers introduces strong technical batch effects. If `study_id` explains more variance than the soil property, random sample splitting would severely overstate accuracy.
- **What could go wrong**: Using Bray-Curtis on raw counts without accounting for compositionality, or ignoring a dominant batch effect and claiming high accuracy from random splits.

### Phase 4: Leakage-Safe Feature Construction
- **What it does**: Filters rare genera (present in `>= 10%` of samples in `>= 2` studies), applies CLR transformation (`pseudocount=0.5`), imputes missing environmental values with training-fold medians + missingness indicators, scales features, and constructs Feature Sets A (Env/Location), B (Microbiome), and C (Combined)—strictly excluding the target variable.
- **Why it is needed**: Microbiome data is compositional (arbitrary total read depth), so raw proportions create spurious correlations; CLR moves data into Euclidean space. Fitting all parameters on training folds only prevents data leakage.
- **What could go wrong**: Computing CLR or prevalence filtering on the full dataset before splitting (leakage), or leaving a target-derived variable in the feature matrix (label leakage).

### Phase 5: Nested LOSO Modelling & Evaluation
- **What it does**: Evaluates Dummy, Logistic/Ridge, Random Forest, and XGBoost models using Leave-One-Study-Out (LOSO) outer CV and GroupKFold inner CV for tuning, alongside a 200-shuffle within-study label-permutation test and a learning curve.
- **Why it is needed**: LOSO tests the true scientific question—whether a model trained on known studies generalizes to a completely unseen study. Nested CV prevents optimistic bias from hyperparameter tuning.
- **What could go wrong**: Reporting random-split CV instead of LOSO, omitting baselines (Dummy and Env-only), or failing to test whether performance is distinguishable from chance.

### Phase 6: Interpretation (SHAP & Biological Context)
- **What it does**: Computes SHAP values strictly on held-out LOSO folds to rank the top 20 genera, their effect direction, and their cross-fold stability, and tests sensitivity to per-study CLR mean-centering.
- **Why it is needed**: Identifying which bacterial genera drive predictions (and whether they are consistent across studies) turns a black-box model into testable biological hypotheses.
- **What could go wrong**: Computing SHAP on training data (overfitting artifacts), or over-interpreting correlation as causation.

### Phase 7: Reproducibility, Testing & Documentation
- **What it does**: Packages everything behind `Makefile` (`make all`), unit tests (`pytest`) for CLR and leakage prevention, `REPORT.md`, `README.md`, and `DECISIONS.md`.
- **Why it is needed**: Automated tests guarantee no study overlap or label leakage, and `make all` ensures every number, table, and figure is reproducible.
- **What could go wrong**: Hard-coded paths, unseeded randomness, or undocumented manual steps.

---

## 15 Likely Viva Questions & Model Answers

1. **Why did you use Leave-One-Study-Out (LOSO) instead of standard 5-fold random cross-validation?**
   - In random CV, samples from the same study appear in both train and test sets, so the model memorizes study-specific technical artifacts (batch effects like primers and lab protocols) rather than true soil biology. LOSO tests generalization to completely unseen studies.
2. **What is compositional data, and why did you use the CLR transform?**
   - 16S sequencing gives relative read counts whose total sum depends on sequencing depth, not absolute microbial biomass. Because proportions sum to 1, increasing one genus forces others down. CLR (`log(x + 0.5) - mean(log(x + 0.5))`) removes this constraint and maps compositions to unconstrained Euclidean space.
3. **Why did you add a pseudocount of 0.5 before taking logarithms?**
   - Microbiome count tables are sparse and contain many zeros, and `log(0)` is undefined. Adding a small positive pseudocount (`0.5`) makes all values strictly positive while preserving relative differences.
4. **Why did you run DADA2 separately for each BioProject instead of pooling all FASTQs together?**
   - DADA2 learns a sequencing error model from base-quality scores. Different studies used different sequencing runs, read lengths, and sometimes different primers, so they have distinct error profiles that must be denoised separately before merging at the genus level.
5. **What is the difference between an ASV and an OTU?**
   - An OTU (Operational Taxonomic Unit) clusters reads at an arbitrary similarity threshold (typically 97%), losing fine resolution and depending on the dataset. An ASV (Amplicon Sequence Variant) uses DADA2 error modeling to infer exact biological sequences, which are reproducible across studies.
6. **Why did you merge studies at the genus level rather than the ASV level?**
   - Different studies sometimes amplify slightly different hypervariable regions or trim reads to different lengths, meaning exact ASV sequences do not match across studies. Genus-level taxonomy (via SILVA 138.1) provides a common biological vocabulary across studies.
7. **How did you prevent data leakage during preprocessing?**
   - Prevalence filtering, median imputation, CLR transformation, tertile class boundaries, and `StandardScaler` were all fitted strictly inside each training fold and then applied unchanged to the held-out test fold. We also wrote automated `pytest` unit tests to verify this.
8. **What is label leakage, and how did you guard against it?**
   - Label leakage occurs when the target variable (or a variable derived from it) is included as an input feature. Our preprocessor explicitly rejects `pH`, `SOC`, and `soil_health_class` from environmental features, enforced by a unit test.
9. **Why did you choose soil pH as the primary target instead of Soil Organic Carbon (SOC)?**
   - Following our pre-specified target decision rules (`>= 40` samples and `>= 3` studies), `SOC` was only available in 2 qualifying studies (55 samples), whereas `pH` was available in 5 qualifying Indian agricultural studies (268 samples).
10. **How did you define Low, Medium, and High classes for pH without leaking test data?**
    - Inside each outer LOSO fold, we computed the 33rd and 67th percentiles (tertiles) on the pooled training data only, and applied those exact cutpoints to label the held-out test study.
11. **What is PERMANOVA, and what did your batch-effect check show?**
    - PERMANOVA tests how much variance (`R2`) in a beta-diversity distance matrix (here Aitchison distance) is explained by a grouping factor using permutations. When `study_id` explains more variance than the biological target, batch effects dominate and only LOSO metrics are trustworthy.
12. **Why do you always compare against a Dummy baseline and an Environment-only baseline?**
    - A high accuracy number means nothing in isolation—if classes are imbalanced or location alone predicts pH, a simple baseline might score just as well. Microbiome features are only scientifically useful if they beat both baselines on unseen studies.
13. **What does the label-permutation test tell us?**
    - By shuffling target labels within each training study 200 times and re-running the exact same LOSO pipeline, we generate a null distribution of scores expected by chance alone. The p-value measures whether our observed model genuinely outperforms random noise.
14. **Can your model prove that specific bacteria cause higher or lower soil pH?**
    - No. Observational amplicon sequencing + ML establishes predictive association (correlation), not causation. Soil pH strongly shapes microbial communities, and microbes also modify their microenvironment; proving causality requires controlled inoculation experiments.
15. **What is the difference between DADA2/16S profiling and PICRUSt2 or shotgun metagenomics?**
    - 16S amplicon sequencing only sequences one marker gene to tell us *who is there* (taxonomy). PICRUSt2 *predicts* functional genes from 16S taxonomy using reference genomes, whereas shotgun metagenomics sequences all DNA in the soil to *directly measure* functional genes.
