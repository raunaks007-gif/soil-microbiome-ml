# Project Progress Log

## Phase 0 - Setup (DONE)
- Created repository layout, `config/config.yaml`, `environment.yml`, `environment_bioinfo.yml`, `Makefile`, and `tests/test_smoke.py`.
- Built `.mamba/env` (Python 3.11) and `.mamba/bioinfo` (cutadapt 5.2, sra-tools 3.4.1, R dada2 1.38.0).
- Recorded system resources (`logs/system_resources.json`: 8 ARM64 cores, 16.0 GB RAM, ~34 GB free disk) and package versions (`logs/package_versions.txt`).

## Phase 1 - Data Discovery and Audit (DONE)
- Audited 19 candidate studies/BioProjects across NCBI, ENA, EuropePMC, Zenodo, and Figshare (`DATA_AUDIT.md`, `results/tables/data_audit.csv`).
- Included 5 Indian agricultural 16S studies (`n=268` raw samples): `PRJNA887236` (20), `PRJNA914075` (35), `PRJNA665712` (90), `PRJNA851912` (75), `PRJNA1126111` (48).
- Selected **Tier 1** and primary target **`pH`** per Section 5 rules (`DECISIONS.md` D002). Built `data/processed/metadata.csv`.
- Downloaded SILVA 138.1 training set and all 268 raw FASTQ pairs (9.46 GB, 0 failures).

## Phase 2 - Sequence Processing to Genus Table (DONE)
- Subsampled paired FASTQs in lockstep to 30,000 pairs/sample (`DECISIONS.md` D003), trimmed primers with `cutadapt`, ran per-study `DADA2` (`DECISIONS.md` D004), assigned taxonomy with SILVA 138.1, and harmonized 1,148 genera (`data/processed/genus_counts.csv`).
- Flagged 2 low-read samples (`< 5,000` reads) in `logs/low_read_samples.csv`, leaving `n = 266` QC-passing samples.
- Saved `results/tables/sequence_qc.csv` and `results/figures/rarefaction_curves.png`.

## Phase 3 - Exploratory Analysis & Batch-Effect Check (DONE)
- Computed alpha diversity and Aitchison PCoA (`results/figures/alpha_diversity_by_study.png`, `results/figures/pcoa_aitchison_batch_check.png`).
- PERMANOVA (999 permutations): `study_id R² = 0.3493` (`p = 0.001`) vs `pH_class R² = 0.0864` (`p = 0.001`), confirming dominant batch effects (`results/tables/permanova_results.csv`).

## Phase 4 - Feature Construction (DONE)
- Built `src/compositional.py` and `src/features.py` (strict training-fold prevalence filter, CLR, median imputation, scaling, and R5 label-leakage guard).
- Generated `results/tables/missingness_report.csv` and `data/processed/data_dictionary.csv` (291 features: 3 env + 288 prevalent genera).

## Phase 5 - Modelling and Evaluation (DONE)
- Ran 5-fold outer LOSO + 4-fold inner GroupKFold nested CV across feature sets A, B, C and Dummy/Linear/RF/XGBoost (`results/tables/model_comparison.csv`, `results/tables/per_study_performance.csv`).
- Fixed index alignment in `src/features.py` and `scripts/phase5_models.py` (position-based `.iloc` via `np.flatnonzero`), added step-skipping and `pooled_regression_metrics.csv`.
- Completed 200-shuffle within-study permutation test (`p = 0.0647`), learning curve (`results/tables/learning_curve.csv`), `results/tables/verdict.txt`, and `results/figures/performance_*.png`.

## Phase 6 - Interpretation & Sensitivity Analysis (DONE)
- Computed held-out SHAP values for `Set C + Ridge` (`results/tables/shap_top20_genera.csv`, `results/figures/shap_summary_top20.png`).
- Ran per-study centered-CLR sensitivity analysis (`results/tables/sensitivity_centered_clr_setC.csv`): centering degraded performance (`Set C RF` balanced acc `0.572 -> 0.439`), confirming between-study microbial shifts carry genuine regional pH signal alongside batch effects.

## Phase 7 - Packaging, Tests, and Documentation (DONE)
- Wrote `README.md`, `results/REPORT.md`, `VIVA_NOTES.md`, and `tests/test_leakage_and_clr.py`.
- Verified `make all` and `pytest tests/ -v` end-to-end.
