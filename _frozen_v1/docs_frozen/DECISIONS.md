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

## D004 - Phase 2: Study-Specific Primers, Adaptive Truncation, and Ultra-Rare ASV Filter (`< 5` reads)
- **Date**: 2026-12-02
- **Decision**:
  1. Inspect 5' read prefixes per study: trim V3 (`341F`/`518R`) in `PRJNA1126111` (2x150 bp, `min_length=100`), V3-V4 (`341F`/`805R`) in `PRJNA665712` and `PRJNA851912`, and bidirectional V3-V4 (`341F`/`805R` on both R1 and R2, `-e 0.2`) in `PRJNA887236` (`PRJNA914075` has primers already removed).
  2. In `dada2_study.R`, set `truncF = max(100, min(medF - 5, 260))` and `truncR = max(100, min(medR - 15, 230))`.
  3. Filter out ultra-rare ASVs with total study count `< 5` reads before `removeBimeraDenovo` and `assignTaxonomy` for the remaining 4 studies.
- **Reason**: Filtering `< 5`-read singletons/doubletons before chimera checking and SILVA classification eliminates >80% of spurious non-overlapping concatenated ASVs while retaining >95% of reads and all genera capable of passing Phase 4's `>= 10%` sample prevalence filter, reducing per-study runtime from ~90 min to a few minutes.


