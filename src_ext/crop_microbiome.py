"""Read-only crop microbiome summary helper for Tab 1 exploration.

Reads data/processed/genus_counts.csv and metadata.csv strictly read-only,
applies the >= 5,000-read QC threshold, and computes mean relative abundance (%)
of top prevalent genera per crop group.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
MIN_READS = 5000


def compute_crop_microbiome_summary(top_n: int = 12) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (crop_counts_summary_df, long_genus_abundance_df).

    Only crops with >= 10 post-QC samples are broken out individually to avoid
    tiny-group clutter; smaller treatment tags (e.g. linseed/vermi/no crop) are
    summarized in crop_counts_summary_df.
    """
    counts = pd.read_csv(DATA_DIR / "genus_counts.csv", index_col=0)
    meta = pd.read_csv(DATA_DIR / "metadata.csv").set_index("sample_id")

    qc_ids = counts.index[counts.sum(axis=1) >= MIN_READS]
    counts_qc = counts.loc[qc_ids]
    meta_qc = meta.loc[qc_ids]

    rel_pct = counts_qc.div(counts_qc.sum(axis=1), axis=0) * 100.0

    crop_summary = (
        meta_qc.groupby("crop")
        .agg(
            n_samples=("study_id", "count"),
            n_studies=("study_id", "nunique"),
            ph_mean=("pH", "mean"),
            ph_min=("pH", "min"),
            ph_max=("pH", "max"),
        )
        .reset_index()
        .sort_values("n_samples", ascending=False)
    )

    major_crops = crop_summary.loc[crop_summary["n_samples"] >= 10, "crop"].tolist()
    rel_major = rel_pct.loc[meta_qc["crop"].isin(major_crops)].copy()
    crops_major = meta_qc.loc[rel_major.index, "crop"]

    mean_by_crop = rel_major.groupby(crops_major).mean()
    # Pick top N genera by max mean relative abundance across major crops (excluding Unclassified if abundant, keep informative)
    candidates = [c for c in mean_by_crop.columns if c.lower() != "unclassified"]
    top_genera = (
        mean_by_crop[candidates].max(axis=0).sort_values(ascending=False).head(top_n).index.tolist()
    )

    long_df = (
        mean_by_crop[top_genera]
        .reset_index()
        .melt(id_vars="crop", var_name="genus", value_name="mean_rel_abundance_pct")
    )
    return crop_summary, long_df
