"""Phase 3: Exploratory analysis, alpha/beta diversity, PCoA, and PERMANOVA batch-effect check."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from skbio.diversity import alpha_diversity
from skbio.stats.distance import DistanceMatrix, permanova
from skbio.stats.ordination import pcoa

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.compositional import aitchison_distance, clr_transform, observed_features, shannon_diversity
from src.utils import PROJECT_ROOT, load_config, setup_logger

LOGGER = setup_logger("phase3_eda", PROJECT_ROOT / "logs" / "phase3_eda.log")


def assign_tertile_classes(series: pd.Series) -> pd.Series:
    """Assign Low/Medium/High tertiles on pooled data strictly for exploratory visualization."""
    return pd.qcut(series, q=3, labels=["Low", "Medium", "High"])


def main() -> None:
    cfg = load_config()
    meta = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "metadata.csv")
    genus = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "genus_counts.csv", index_col=0)

    # Filter out low-read samples (<5000 reads) per Phase 2 rule
    min_reads = int(cfg["qc"]["min_reads_per_sample"])
    keep_ids = genus.index[genus.sum(axis=1) >= min_reads].tolist()
    dropped = len(genus) - len(keep_ids)
    if dropped > 0:
        LOGGER.info("Excluded %d samples with < %d reads from EDA", dropped, min_reads)
    meta = meta[meta["sample_id"].isin(keep_ids)].copy().reset_index(drop=True)
    genus = genus.loc[meta["sample_id"]].copy()

    # Alpha diversity
    meta["shannon"] = shannon_diversity(genus).values
    meta["observed_genera"] = observed_features(genus).values
    meta["target_class_viz"] = assign_tertile_classes(meta["pH"]).astype(str)

    fig_dir = PROJECT_ROOT / "results" / "figures"
    tab_dir = PROJECT_ROOT / "results" / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    # Alpha diversity plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.boxplot(data=meta, x="study_id", y="shannon", ax=axes[0])
    axes[0].set_title("Shannon Diversity by Study")
    axes[0].tick_params(axis="x", rotation=25)
    sns.boxplot(data=meta, x="study_id", y="observed_genera", ax=axes[1])
    axes[1].set_title("Observed Genera by Study")
    axes[1].tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(fig_dir / "alpha_diversity_by_study.png", dpi=200)
    plt.close(fig)

    # Beta diversity: Aitchison distance on CLR
    # Keep genera present in at least 2 samples for stable ordination
    prev_mask = (genus > 0).sum(axis=0) >= 2
    clr_df = clr_transform(genus.loc[:, prev_mask], pseudocount=float(cfg["features"]["clr_pseudocount"]))
    dist_mat = aitchison_distance(clr_df)
    dm = DistanceMatrix(dist_mat, ids=meta["sample_id"].astype(str).tolist())

    ord_res = pcoa(dm, number_of_dimensions=5)
    pc_df = ord_res.samples[["PC1", "PC2"]].copy()
    pc_df["study_id"] = meta["study_id"].values
    pc_df["crop"] = meta["crop"].values
    pc_df["pH_class"] = meta["target_class_viz"].values
    var_exp = ord_res.proportion_explained * 100

    # PCoA plots colored by study, crop, and target class
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, col, title in [
        (axes[0], "study_id", "PCoA (Aitchison) by Study"),
        (axes[1], "crop", "PCoA (Aitchison) by Crop"),
        (axes[2], "pH_class", "PCoA (Aitchison) by Soil pH Class"),
    ]:
        sns.scatterplot(data=pc_df, x="PC1", y="PC2", hue=col, ax=ax, s=45, alpha=0.85)
        ax.set_xlabel(f"PC1 ({var_exp['PC1']:.1f}%)")
        ax.set_ylabel(f"PC2 ({var_exp['PC2']:.1f}%)")
        ax.set_title(title)
        ax.legend(fontsize=7, frameon=True)
    fig.tight_layout()
    fig.savefig(fig_dir / "pcoa_aitchison_batch_check.png", dpi=200)
    plt.close(fig)

    # PERMANOVA (999 permutations) for study_id, crop, and target class separately
    perm_rows = []
    for factor in ["study_id", "crop", "target_class_viz"]:
        grouping = pd.Series(meta[factor].astype(str).values, index=meta["sample_id"].astype(str).values, name=factor)
        res = permanova(dm, grouping, permutations=999, seed=42)
        f_stat = float(res["test statistic"])
        n = len(meta)
        k = grouping.nunique()
        # Convert pseudo-F to R2 = (F * (k - 1)) / (F * (k - 1) + (n - k))
        r2 = (f_stat * (k - 1)) / (f_stat * (k - 1) + (n - k))
        perm_rows.append({
            "factor": "pH_class" if factor == "target_class_viz" else factor,
            "n_groups": k,
            "pseudo_F": round(f_stat, 4),
            "R2": round(r2, 4),
            "p_value": float(res["p-value"]),
            "permutations": 999,
        })
    perm_df = pd.DataFrame(perm_rows)
    perm_df.to_csv(tab_dir / "permanova_results.csv", index=False)
    LOGGER.info("PERMANOVA results:\n%s", perm_df.to_string(index=False))

    study_r2 = float(perm_df.loc[perm_df["factor"] == "study_id", "R2"].iloc[0])
    target_r2 = float(perm_df.loc[perm_df["factor"] == "pH_class", "R2"].iloc[0])
    if study_r2 > target_r2:
        LOGGER.warning(
            "BATCH EFFECT WARNING: study_id R2 (%.4f) > pH_class R2 (%.4f). Only LOSO results are meaningful.",
            study_r2,
            target_r2,
        )


if __name__ == "__main__":
    main()
