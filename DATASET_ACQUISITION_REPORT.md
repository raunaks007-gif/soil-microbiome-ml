# Soil Microbiome Dataset Acquisition, Verification & Exclusion Report

## 1. Executive Summary
To overcome the primary generalization bottleneck of the original 5-study Indian agricultural microbiome cohort (`n = 268`, restricted strictly to neutral-alkaline `pH 6.82 – 10.00` with zero acidic soil coverage), we audited all user-prioritized candidate BioProjects/publications plus open-access soil 16S rRNA repositories across NCBI SRA/BioSample, EBI ENA/MGnify, EuropePMC, Zenodo/Dryad, and Qiita.

- **Total Raw Records Audited Across 16 Candidate Studies**: `1,278` records (sum of `raw_records_found` in the acquisition CSV)
- **Processed 16S Bacterial Profiles Inspected**: `608` samples
- **QC-Verified, Sample-Level Laboratory pH-Matched Soil Samples Included**: **`510` samples across `8` independent studies** (`pH 3.56 – 10.00`)
- **Saved Verified Sample-Level Dataset**: [`data_ext/harmonized/verified_soil_microbiome_pH_510.csv`](file:///Users/ankursharma/Desktop/freellmapi/ML%20Model/data_ext/harmonized/verified_soil_microbiome_pH_510.csv) (`510` samples × `1,097` strict microbial features + `11` sample/protocol metadata columns)
- **Machine-Readable Acquisition Summary**: [`data_ext/harmonized/dataset_acquisition_summary.csv`](file:///Users/ankursharma/Desktop/freellmapi/ML%20Model/data_ext/harmonized/dataset_acquisition_summary.csv)

---

## 2. Verification of Priority Candidate Studies (Prompt Section 2)

| Candidate Study | Accession / Source | Raw Records | Processed 16S Soil Samples | Verified Sample-Level `pH` | Disposition | Evidence & Technical Verification |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **1. Turmeric Soil Microbiome** | `PRJEB88143` / `PMC12777282` (Gujarat, India) | `108` ENA runs | `45` (plus `9` NF liquid inputs & `54` ITS) | **`0`** | **EXCLUDED** | Inspected all 9 sheets of `PMC12777282_MOESM2.xlsx` (`S1–S9`) and 15 EBI BioSample JSON records: `1 M KCl` soil pH is plotted graphically in `Fig. S4` only; zero numeric sample-level pH values exist in supplementary tables or BioSample attributes. |
| **2. Peanut Rhizosphere Microbiome** | `PRJNA851912` / `PMC11079051` (Gujarat, India) | `88` SRA runs | `75` CI (`13` cultured plate isolates excluded) | **`75`** (`7.33–8.11`) | **INCLUDED** | Tier-1 `cutadapt` + `DADA2` + `SILVA 138.1` V3–V4 16S counts paired 1:1 with BioSample `ph`. |
| **3. Central Indian Black Soil** | `PRJNA1126111` (ICAR-IISS Bhopal, MP, India) | `48` SRA runs | `48` | **`48`** (`7.50–10.00`) | **INCLUDED** | Tier-1 `DADA2` + `SILVA 138.1` V3 16S counts paired 1:1 with BioSample `ph`. |
| **4. Punjab Bacterial Soil** | `PRJNA1470979` (NCBI SRA) | `9` SRA runs | `0` (`9` WGS shotgun) | **`0`** | **EXCLUDED** | Queried NCBI E-utilities: all `9` SRA runs have `LibraryStrategy = WGS` (shotgun, not 16S amplicon) and `0` linked BioSample `pH` values. |
| **5. Bathinda Soil Bacterial Study** | `PMC8225767` / `PRJNA689921` (Bathinda, Punjab) | `4` SRA runs | `4` | **`0`** | **EXCLUDED** | Only `4` SRA amplicon runs (`< 10` minimum study size), `0` XML tables in `PMC8225767`, and `0/4` BioSamples (`SAMN17221885..91`) report soil `pH`. |

---

## 3. Complete Study-by-Study Inclusion & Exclusion Ledger

| Study ID | Country / Region | Platform & Marker | Original Taxonomy DB | pH Measurement Method | Downloaded / Raw | Processed 16S | Verified pH-Matched | pH Range | Status |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `PRJNA887236` | Uttar Pradesh, India (IGP Wheat) | Illumina MiSeq PE, 16S V3–V4 | SILVA 138.1 | 1:2.5 soil:water | 20 | 20 | **20** | `6.82 – 7.83` | **INCLUDED** |
| `PRJNA914075` | Bihar, India (IGP Rice–Wheat) | Illumina MiSeq PE, 16S V3–V4 | SILVA 138.1 | 1:2.5 soil:water (scenario) | 35 | 35 | **35** | `7.13 – 7.49` | **INCLUDED** |
| `PRJNA665712` | Gujarat, India (Peanut Bulk/Rhizo) | Illumina MiSeq PE, 16S V3–V4 | SILVA 138.1 | BioSample lab pH | 117 | 90 | **90** | `7.70 – 9.15` | **INCLUDED** |
| `PRJNA851912` | Gujarat, India (Peanut Rhizo) | Illumina MiSeq PE, 16S V3–V4 | SILVA 138.1 | BioSample lab pH | 88 | 75 | **75** | `7.33 – 8.11` | **INCLUDED** |
| `PRJNA1126111` | Madhya Pradesh, India (Black Soil) | Illumina PE, 16S V3 | SILVA 138.1 | BioSample lab pH | 48 | 48 | **48** | `7.50 – 10.00` | **INCLUDED** |
| `ZENODO_15163981_ECM` | USA (Mineral Topsoil) | Illumina MiSeq PE, 16S V4 | SILVA 138 | Soil suspension lab pH | 75 | 75 | **75** | `6.00 – 6.97` | **INCLUDED** |
| `ZENODO_4994442_ALASKA` | USA (Acidic Soil Cores) | Illumina MiSeq, 16S V4 | RDP -> SILVA 138.1 | Soil slurry lab pH | 118 | 97 | **79** | `3.91 – 5.91` | **INCLUDED** |
| `QIITA_103_88SOILS` | North & South America (Lauber 2009) | 454 Pyroseq, 16S V1–V2 | Greengenes -> SILVA 138.1 | 1:1 soil:water | 89 | 89 | **88** | `3.56 – 8.86` | **INCLUDED** |
| `PRJNA1531277` | Gwalior, MP, India | Illumina PE, **WGS** | — | 1:2.5 water | 16 | 0 | 16 | `7.20 – 7.80` | **EXCLUDED** (WGS shotgun) |
| `PRJNA1538705` | Gwalior, MP, India | Illumina PE, **WGS** | — | BioSample pH | 8 | 0 | 8 | `7.00 – 7.90` | **EXCLUDED** (WGS shotgun) |
| `PRJNA252425` | Himachal/Uttarakhand, India | LS454, **Fungal ITS** | — | KCl extraction | 300 | 0 | 13 | `4.79 – 5.70` | **EXCLUDED** (ITS fungus, not 16S) |
| `PRJNA579851` | India / Global | PacBio SMRT, **ITS** | — | KCl extraction | 213 | 0 | 11 | `3.88 – 7.85` | **EXCLUDED** (ITS fungus, not 16S) |
| `ZENODO_10630767` | Germany (Soil Amelioration) | Illumina, 16S V3–V4 | SILVA | Not reported | 30 | 30 | 0 | — | **EXCLUDED** (No sample pH) |

---

## 4. Cross-Study Variation & Taxonomic Harmonization Rules
1. **Read-Depth Quality Control**: Samples with failed sequencing libraries were removed prior to normalization (`103.BB1` in `QIITA_103_88SOILS` had `1` total read vs `>= 438` reads across all other `88` soils; all `422` Illumina samples have `>= 3,181` reads).
2. **Unified SILVA 138.1 Multi-Rank Mapping** ([`src_ext/microbiome_harmonizer.py`](file:///Users/ankursharma/Desktop/freellmapi/ML%20Model/src_ext/microbiome_harmonizer.py)):
   - Built an exact + normalized `3,577`-genus lineage lookup directly from local `silva_nr99_v138.1_train_set.fa.gz`.
   - Mapped legacy RDP and Greengenes synonyms onto SILVA 138.1 (`Acidobacteria -> Acidobacteriota`, `Actinobacteria -> Actinobacteriota`, `Bacteroidetes -> Bacteroidota`, `Verrucomicrobia -> Verrucomicrobiota`, `Planctomycetes -> Planctomycetota`, `Gemmatimonadetes -> Gemmatimonadota`, `Betaproteobacteria -> Gammaproteobacteria`, `Acidobacteria Gp1/Gp2/Gp3/Solibacteres -> Acidobacteriae`, `Gp6/Acidobacteria-6 -> Vicinamibacteria`, `Gp4/Chloracidobacteria -> Blastocatellia`, `Bradyrhizobiaceae -> Xanthobacteraceae`).
   - Aggregated counts within each sample into relative abundance $\times 10^4$ across **Phylum, Class, Order, Family, and Genus**, plus **6 compositional log-ratios** (`ratio__*`) and **3 alpha-diversity metrics** (`eco__*`) derived strictly from microbial counts.
