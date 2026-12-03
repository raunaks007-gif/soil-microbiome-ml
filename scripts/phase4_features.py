"""Phase 4: Missingness audit and data dictionary generation for feature sets A, B, and C."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import PROJECT_ROOT, load_config, setup_logger

LOGGER = setup_logger("phase4_features", PROJECT_ROOT / "logs" / "phase4_features.log")


def main() -> None:
    cfg = load_config()
    meta = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "metadata.csv")
    genus = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "genus_counts.csv", index_col=0)

    min_reads = int(cfg["qc"]["min_reads_per_sample"])
    keep_ids = genus.index[genus.sum(axis=1) >= min_reads].tolist()
    meta = meta[meta["sample_id"].isin(keep_ids)].copy().reset_index(drop=True)
    genus = genus.loc[meta["sample_id"]].copy()

    # Missingness report per column and per study
    chem_env_cols = ["latitude", "longitude", "SOC", "N", "P", "K", "pH", "EC", "rainfall_mm", "temp_c", "yield"]
    miss_rows = []
    for col in chem_env_cols:
        miss_rows.append({
            "study_id": "ALL",
            "column": col,
            "n_total": len(meta),
            "n_missing": int(meta[col].isna().sum()),
            "pct_missing": round(100.0 * meta[col].isna().mean(), 2),
        })
        for st, grp in meta.groupby("study_id"):
            miss_rows.append({
                "study_id": st,
                "column": col,
                "n_total": len(grp),
                "n_missing": int(grp[col].isna().sum()),
                "pct_missing": round(100.0 * grp[col].isna().mean(), 2),
            })
    miss_df = pd.DataFrame(miss_rows)
    tab_dir = PROJECT_ROOT / "results" / "tables"
    tab_dir.mkdir(parents=True, exist_ok=True)
    miss_df.to_csv(tab_dir / "missingness_report.csv", index=False)

    # Data dictionary: every feature and its origin (fitted prevalence filter on full cohort just for dictionary listing;
    # actual modelling fits prevalence filter strictly inside each CV training fold!)
    dict_rows = [
        {
            "feature_name": "env__latitude",
            "feature_set": "A, C",
            "type": "numeric",
            "origin": "metadata.csv (sample/site GPS latitude; imputed by training-fold median if missing)",
            "target_leakage_check": "SAFE (not target)",
        },
        {
            "feature_name": "env__longitude",
            "feature_set": "A, C",
            "type": "numeric",
            "origin": "metadata.csv (sample/site GPS longitude; imputed by training-fold median if missing)",
            "target_leakage_check": "SAFE (not target)",
        },
        {
            "feature_name": "env__is_rhizosphere",
            "feature_set": "A, C",
            "type": "binary",
            "origin": "metadata.csv (1 if rhizosphere_or_bulk == 'rhizosphere', else 0)",
            "target_leakage_check": "SAFE (not target)",
        },
    ]

    # List genera passing overall >=10% in >=2 studies for reference
    studies = meta["study_id"].unique()
    pass_counts = pd.Series(0, index=genus.columns, dtype=int)
    for st in studies:
        sub = genus.loc[meta.loc[meta["study_id"] == st, "sample_id"]]
        pass_counts += ((sub > 0).mean(axis=0) >= float(cfg["features"]["min_prevalence_frac"])).astype(int)
    prevalent_genera = pass_counts[pass_counts >= int(cfg["features"]["min_prevalence_studies"])].index.tolist()
    for g in sorted(prevalent_genera):
        dict_rows.append({
            "feature_name": f"genus__{g}",
            "feature_set": "B, C",
            "type": "numeric (CLR)",
            "origin": "genus_counts.csv (Tier 1 DADA2 + SILVA 138.1; CLR with pseudocount=0.5 fitted per fold)",
            "target_leakage_check": "SAFE (microbiome count)",
        })

    dd_df = pd.DataFrame(dict_rows)
    dd_df.to_csv(PROJECT_ROOT / "data" / "processed" / "data_dictionary.csv", index=False)
    LOGGER.info(
        "Wrote missingness_report.csv (%d rows) and data_dictionary.csv (%d features: 3 env + %d prevalent genera).",
        len(miss_df),
        len(dd_df),
        len(prevalent_genera),
    )


if __name__ == "__main__":
    main()
