# Soil Microbiome -> Soil Health Prediction (Punjab / Indo-Gangetic Plain)

## Aim
Evaluate whether 16S rRNA soil/rhizosphere microbial community profiles improve prediction of soil health indicators on **completely unseen studies** (Leave-One-Study-Out cross-validation), compared with environmental/geographic baselines alone, across agricultural soils of India and the Indo-Gangetic Plain (IGP).

## Data Sources Used (Tier 1: Raw FASTQ -> cutadapt -> DADA2 -> SILVA 138.1)
Five Indian agricultural 16S rRNA amplicon studies passed our inclusion criteria (`DATA_AUDIT.md`):
1. **`PRJNA887236`** — Kumar et al. (2023), *Front. Plant Sci.* 14:1186162 (`PMC10226189`): 20 wheat rhizosphere samples across Uttar Pradesh (Upper IGP). Per-sample SOC, pH, EC, N, P, K, S, Fe, GPS.
2. **`PRJNA914075`** — Kumar et al. (2023), *Front. Microbiol.* (`PMC10356824`): 35 soil samples from rice–wheat–greengram systems at ICAR-RCER Patna, Bihar (Eastern IGP). Scenario-level SOC, pH, EC, N, P, K, micronutrients.
3. **`PRJNA665712`** — Hinsu et al. (2021), *Sci. Rep.* (`PMC8408145`): 90 peanut rhizosphere/bulk soil 16S samples from Gujarat with per-sample BioSample pH.
4. **`PRJNA851912`** — *Sci. Rep.* (2024, `PMC11079051`): 75 culture-independent peanut rhizosphere 16S samples from Gujarat with per-sample BioSample pH (73 passed `>= 5,000` read QC).
5. **`PRJNA1126111`** — ICAR-IISS Bhopal, Madhya Pradesh: 48 agricultural bulk soil 16S samples with per-sample BioSample pH.

**Primary Target**: **`pH`** (266 QC-passing samples across all 5 studies). Under Section 5 decision rules, `SOC` qualified in only 2 studies (`n=55`), below the `>= 3` studies minimum, whereas `pH` met both `>= 40` samples and `>= 3` studies.

## Setup
```bash
micromamba create -y -p ./.mamba/env -f environment.yml
micromamba create -y -p ./.mamba/bioinfo -f environment_bioinfo.yml
```

## How to Reproduce
Run the full downstream pipeline (EDA, feature dictionary, nested LOSO modelling, SHAP interpretation, and unit tests) from processed genus counts and metadata:
```bash
make all
```
To re-download raw FASTQs and re-run DADA2 from scratch (optional, ~9.5 GB download):
```bash
make download
make dada2
make all
```

## Folder Guide
- `config/` — `config.yaml` (seed=42, thresholds, resource caps)
- `data/{raw,interim,processed,synthetic}/` — raw FASTQs, DADA2 intermediates, aligned `metadata.csv`, `genus_counts.csv`, and `data_dictionary.csv`
- `src/` — reusable modules (`utils.py`, `compositional.py`, `features.py`)
- `scripts/` — end-to-end pipeline scripts (`discover_data.py` through `phase6_interpret.py`)
- `results/{figures,tables}/` — all publication figures, audit/model/SHAP CSVs, and `REPORT.md`
- `tests/` — `pytest` unit and leakage-prevention tests
- `DECISIONS.md`, `PROGRESS.md`, `DATA_AUDIT.md`, `VIVA_NOTES.md` — decision log, run log, audit, and viva preparation notes

## Limitations
- **Strong batch effects**: `study_id` explains 34.93% of Aitchison distance variance (PERMANOVA `p = 0.001`) versus 8.64% for `pH_class`.
- **Target availability**: `SOC` was available in only 2 studies (`PRJNA887236`, `PRJNA914075`), forcing `pH` as the cross-study primary target; no shared non-target soil chemistry covariates existed across all 5 studies, so Baseline A uses spatial/compartment covariates (`latitude`, `longitude`, `is_rhizosphere`).
- **Small study count & narrow within-study pH ranges**: Only 5 studies with distinct mean pH (7.27 to 8.61), causing negative out-of-study regression R².
- **Observational correlation**: Amplicon taxonomy does not establish causation or measure functional gene activity directly.


---

## Using the App (Extension Dashboard)

An interactive 3-tab Streamlit dashboard (`app/app.py`) sits on top of the frozen v1 pipeline (`_frozen_v1/`, `FROZEN_MANIFEST.json`):

```bash
# Run dashboard locally
make run-app
# or directly:
./.mamba/env/bin/python -m streamlit run app/app.py --server.port 8501

# Verify both frozen research tests and extension app/unit tests
make test
make test-ext
```

- **Tab 1 (`Results & Visuals`)**: Dynamically renders all saved metrics, interactive Plotly plots, all 7 publication PNGs, and the Model Card.
- **Tab 2 (`Microbiome -> pH class`)**: Deploys `Set B + RandomForest` (`n=266`, 288 genera) with 1-click sanity/OOD demo buttons, `>= 5,000` read & `>= 30%` genera QC checks, SHAP biomarker inspection, and Aitchison OOD alerts (`threshold = 34.36`).
- **Tab 3 (`Soil profile & crop suitability`)**: Includes a Soil Health Card text/CSV quick-import parser (`src_ext/shc_parser.py`), verified ICAR-IISS rule-based SQI (`config_ext/soil_ratings.yaml`), NASA POWER climatology lookup (`src_ext/climate.py`), and verified FAO EcoCrop / FAO Annex 1 crop suitability ranges (`config_ext/crop_requirements.yaml`; unverified `NPK`/`OC` ranges honestly shown as `unknown`).
- **Extension Docs & Slides**: See `docs_ext/MODEL_CARD.md`, `docs_ext/APP_GUIDE.md`, `docs_ext/SHAP_LITERATURE_NOTES.md`, `docs_ext/VIVA_NOTES_EXT.md`, and `docs_ext/Soil_Microbiome_ML_Presentation.pptx` (`make pptx`).
