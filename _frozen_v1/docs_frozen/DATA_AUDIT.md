# Data Audit Report

## Search & Discovery Summary
We queried NCBI BioProject, NCBI SRA, NCBI BioSample, ENA Portal, EuropePMC, CrossRef, Zenodo, and Figshare for 16S rRNA amplicon studies of Indian and Indo-Gangetic Plain (IGP) agricultural soils and crop rhizospheres with paired soil physicochemical measurements.

## Study-by-Study Audit (Inclusion / Exclusion)

| Study / Accession | Publication / Source | Region & Country | Crop / System | Sequencing | Samples (Runs) | Measured Chemistry | Included? | Reason |
|---|---|---|---|---|---|---|---|---|
| **PRJNA887236** | Kumar et al. 2023, *Front. Plant Sci.* 14:1186162 (`PMC10226189`) | Upper IGP, Uttar Pradesh, India (20 sites) | Wheat rhizosphere | Illumina MiSeq PE 16S | 20 | Per-sample SOC, pH, EC, Total/Avail N, P, K, S, Fe + GPS | **YES** | Meets all criteria; wheat rhizosphere in IGP India with full per-sample chemistry. |
| **PRJNA914075** | Kumar et al. 2023, *Front. Microbiol.* (`PMC10356824`) | Eastern IGP, Patna, Bihar, India | Rice–Wheat–Greengram | Illumina MiSeq PE 16S | 35 (7 scenarios x 5 reps) | Scenario-level pH, EC, SOC, N, P, K, Fe, Mn, Zn, Cu (`Table 2` + `Data_Sheet_1` Fig S1 mapping `A1..G5` -> `scI..scVII`) | **YES** | Meets all criteria; Rice-Wheat IGP India. Note: chemistry values are scenario means (flagged in `label_source`). |
| **PRJNA665712** | Hinsu et al. 2021, *Sci. Rep.* (`PMC8408145`) | Saurashtra, Gujarat, India | Peanut rhizosphere & bulk soil | Illumina MiSeq PE 16S V3-V4 | 90 (of 106 AMPLICON; 11 WGS excluded) | Per-sample `pH` in BioSample | **YES** | Meets all criteria (`>= 10` samples, Indian agricultural soil, 16S, per-sample pH). WGS & unlabelled runs excluded. |
| **PRJNA851912** | *Sci. Rep.* 2024 (`PMC11079051`) | Saurashtra, Gujarat, India (13 farms) | Peanut rhizosphere | Illumina MiSeq PE 16S V3-V4 | 75 CI runs (of 88; 13 cultured-isolate runs excluded) | Per-sample `pH` in BioSample | **YES** | Meets all criteria (`>= 10` samples, Indian agricultural rhizosphere, 16S, per-sample pH). Culture-dependent plate runs excluded. |
| **PRJNA1126111** | ICAR-IISS Bhopal (NCBI BioProject) | Bhopal, Madhya Pradesh, India | Chickpea / agricultural bulk soil | Illumina PE 16S | 48 | Per-sample `pH` in BioSample | **YES** | Meets all criteria (`>= 10` samples, Indian agricultural soil, 16S, per-sample pH). |
| PRJEB24037 | Seed BioProject | Punjab, India | Rice PSB | None deposited | 0 | None | **NO** | Zero sequence runs and zero BioSamples deposited in NCBI/ENA. |
| PRJNA574892 | `PMC11671494` (2024) | Faisalabad & Sheikhupura, Pakistan | Basmati rice (leaf + soil) | Illumina MiSeq PE 16S | 15 (mixed leaf & soil) | None per sample | **NO** | Pakistan (non-India); lacks per-sample soil chemistry; mixed phyllosphere/soil (`< 10` soil samples). |
| PRJNA544498 | Data in Brief 2022 (`PMC8956909`) | Kallar Syedan, Punjab, Pakistan | Maize & wheat rhizosphere | Ion Torrent SE 16S | 4 | Bulk soil depth summary only | **NO** | Only 4 samples (`< 10` minimum) and located in Pakistan. |
| PRJEB88143 | `PMC12777282` (2025) | Sardarkrushinagar, Gujarat, India | Turmeric (CFS vs NFS) | Illumina PE 16S + ITS | 45 16S soil runs | Figures only (`Fig S4`), no per-sample table | **NO** | No numeric per-sample soil chemistry table in paper or `MOESM2.xlsx`. |
| PRJNA563825 | `PMC7399647` (2020) | Karnal, Haryana, India (IGP) | Rice–Wheat CA | Illumina PE 16S | 6 | Scenario-level SOC, pH, EC, N, P, K | **NO** | Only 6 pooled SRA runs (`< 10` minimum sample criterion). |
| PRJNA719998 | `PMC10307972` (2023) | Hyderabad, India | Pigeonpea–Castor CA | Illumina PE 16S | 9 | Treatment-level SOC, N, P, K | **NO** | Only 9 SRA runs (`< 10` minimum sample criterion). |
| PRJNA544901 | `PMC7283456` (2020) | Shillong, Meghalaya, India | Pea in rice rotation | Illumina MiSeq PE 16S | 36 | Treatment-level SOC, pH, N, P, K | **NO** | Sample IDs (`B01..B18`, `R01..R18`) lack published mapping to Table 1 treatments (R1: cannot guess labels). |
| PRJNA730654 | NCBI BioProject | Kashmir Himalaya, India | Wild *Leucanthemum vulgare* | Illumina HiSeq PE ITS | 32 | Per-sample pH, SOC, N | **NO** | Fungal ITS amplicon (`ITS-Fungus`), not 16S rRNA bacteria. |
| PRJNA1209648 | NCBI BioProject | Sardarkrushinagar, Gujarat, India | Wheat (CFS vs NFS) | Illumina PE 16S + ITS | 108 | None in BioSample/paper | **NO** | No linked publication or soil chemistry values available. |
| PRJNA1012368 | ICAR-IIWBR Karnal | Karnal, Haryana, India | Rice–Barley CA | Illumina SE | 28 | None in BioSample/paper | **NO** | No linked publication or soil chemistry values available. |
| PRJNA790010 | `PMC9702084` (2022) | Mau, UP, India (IGP) | Indica rice cultivars | Illumina PE 16S | 30 | None per sample | **NO** | No soil chemistry table in paper or BioSample. |
| PRJNA1171966 | `PMC12016423` (2025) | Multiple Indian soils | Pigeonpea root nodules | Illumina PE 16S | 156 | Soil characterization | **NO** | Root nodule endosphere samples, not soil/rhizosphere. |
| PMC6764247 | *Front. Microbiol.* 2019 | Kerala & Indian states | Rice rhizobiome | MG-RAST (`mgm4758099.3..122.3`) | 24 | None per sample | **NO** | No soil chemistry variables reported per sample. |
| PRJEB103795 | `PMC13525719` (2026) | Kenya | Maize long-term trials | Illumina PE 16S | >40 | Soil properties | **NO** | Outside India / IGP (Kenya). |

## Summary of Included Cohort (5 Studies, 268 Samples)
- **Primary target (`pH`)**: 268 labelled samples across all 5 included studies (`PRJNA887236`: 20, `PRJNA914075`: 35, `PRJNA665712`: 90, `PRJNA851912`: 75, `PRJNA1126111`: 48).
- **Why `pH` instead of `SOC`**: Under Section 5 Decision Rules, `SOC` is present in only 2 qualifying studies (`PRJNA887236` + `PRJNA914075`, 55 samples total), failing the `>= 3 studies` minimum. `pH` is present in 5 qualifying studies (268 samples), satisfying both `>= 40 samples` and `>= 3 studies`.
