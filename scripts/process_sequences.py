"""Phase 2: Subsampling (30k pairs), primer trimming (cutadapt), per-study DADA2, genus harmonization, QC."""

from __future__ import annotations

import argparse
import gzip
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import PROJECT_ROOT, load_config, setup_logger

LOGGER = setup_logger("process_sequences", PROJECT_ROOT / "logs" / "phase2_dada2.log")
BIOINFO_BIN = PROJECT_ROOT / ".mamba" / "bioinfo" / "bin"

ALL_PRIMERS = [
    "CCTACGGGNGGCWGCAG",
    "CCTACGGGNBGCASCAG",
    "CCTAYGGGRBGCASCAG",
    "CCTATGGGNGGCWGCAG",
    "ACTCCTACGGGAGGCAGCAG",
    "ATTACCGCGGCTGCTGG",
    "GACTACHVGGGTATCTAATCC",
    "GACTACNVGGGTATCTAATCC",
    "GGACTACHVGGGTWTCTAAT",
    "GGACTACHVGGGTATCTAATCC",
]


def detect_primers(fastq_gz: Path) -> bool:
    """Check if universal 16S primer prefixes appear in the first 500 reads."""
    prefixes = ("CCTACGG", "GTGCCAG", "GTGTCAG", "ACTCCTAC", "GACTAC", "GGACTAC")
    hits = 0
    total = 0
    with gzip.open(fastq_gz, "rt", encoding="utf-8", errors="ignore") as f:
        for i, line in enumerate(f):
            if i % 4 == 1:
                total += 1
                if line.strip().startswith(prefixes):
                    hits += 1
                if total >= 500:
                    break
    frac = hits / max(total, 1)
    LOGGER.info("Primer prefix fraction in %s: %.3f (%d/%d)", fastq_gz.name, frac, hits, total)
    return frac >= 0.15


def subsample_paired_fastq(in1: Path, in2: Path, out1: Path, out2: Path, max_reads: int = 30000, seed: int = 42) -> int:
    """Deterministically subsample paired FASTQ files in lockstep up to max_reads pairs."""
    # First count total reads quickly
    n_total = 0
    with gzip.open(in1, "rt", encoding="utf-8", errors="ignore") as f1:
        for _ in f1:
            n_total += 1
    n_pairs = n_total // 4
    if n_pairs <= max_reads:
        shutil.copy2(in1, out1)
        shutil.copy2(in2, out2)
        return n_pairs

    rng = np.random.default_rng(seed)
    keep_idx = set(rng.choice(n_pairs, size=max_reads, replace=False).tolist())
    with (
        gzip.open(in1, "rt", encoding="utf-8", errors="ignore") as f1,
        gzip.open(in2, "rt", encoding="utf-8", errors="ignore") as f2,
        gzip.open(out1, "wt", encoding="utf-8", compresslevel=1) as o1,
        gzip.open(out2, "wt", encoding="utf-8", compresslevel=1) as o2,
    ):
        for idx in range(n_pairs):
            r1 = [f1.readline(), f1.readline(), f1.readline(), f1.readline()]
            r2 = [f2.readline(), f2.readline(), f2.readline(), f2.readline()]
            if idx in keep_idx:
                o1.writelines(r1)
                o2.writelines(r2)
    return max_reads


def prepare_study_fastqs(study_id: str, raw_dir: Path, work_dir: Path, runs: list[str], max_reads: int, seed: int) -> Path:
    sub_dir = work_dir / "subsampled"
    sub_dir.mkdir(parents=True, exist_ok=True)
    for r in runs:
        out1 = sub_dir / f"{r}_1.fastq.gz"
        out2 = sub_dir / f"{r}_2.fastq.gz"
        if out1.exists() and out2.exists():
            continue
        in1 = raw_dir / f"{r}_1.fastq.gz"
        in2 = raw_dir / f"{r}_2.fastq.gz"
        if in1.exists() and in2.exists():
            subsample_paired_fastq(in1, in2, out1, out2, max_reads=max_reads, seed=seed)

    sample_r1 = next(sub_dir.glob("*_1.fastq.gz"))
    if not detect_primers(sample_r1):
        LOGGER.info("[%s] Primers not detected at 5' ends; skipping cutadapt.", study_id)
        return sub_dir

    trim_dir = work_dir / "trimmed"
    trim_dir.mkdir(parents=True, exist_ok=True)
    cutadapt_cmd = [str(BIOINFO_BIN / "python"), "-m", "cutadapt"]
    fwd_args = [arg for p in ALL_PRIMERS for arg in ("-g", p)]
    rev_args = [arg for p in ALL_PRIMERS for arg in ("-G", p)]

    for r in runs:
        in1 = sub_dir / f"{r}_1.fastq.gz"
        in2 = sub_dir / f"{r}_2.fastq.gz"
        out1 = trim_dir / f"{r}_1.fastq.gz"
        out2 = trim_dir / f"{r}_2.fastq.gz"
        if out1.exists() and out2.exists():
            continue
        cmd = [
            *cutadapt_cmd, *fwd_args, *rev_args,
            "-e", "0.2",
            "--minimum-length", "100",
            "-j", "4",
            "-o", str(out1), "-p", str(out2),
            str(in1), str(in2),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    shutil.rmtree(sub_dir, ignore_errors=True)
    LOGGER.info("[%s] cutadapt trimming complete.", study_id)
    return trim_dir


def harmonize_genus_name(g: str) -> str:
    g = str(g).strip()
    if not g or g.lower() in ("na", "nan", "unclassified", "uncultured", "unknown"):
        return "Unclassified"
    g = g.replace("[", "").replace("]", "")
    return g[0].upper() + g[1:]


def plot_rarefaction(genus_df: pd.DataFrame, meta: pd.DataFrame, out_path: Path) -> None:
    """Plot rarefaction curves (observed genera vs read depth) colored by study."""
    rng = np.random.default_rng(42)
    fig, ax = plt.subplots(figsize=(8, 5))
    study_map = meta.set_index("sample_id")["study_id"].to_dict()
    studies = sorted(meta["study_id"].unique())
    colors = plt.cm.tab10(np.linspace(0, 1, len(studies)))
    color_map = dict(zip(studies, colors))

    plotted_studies = set()
    for sid, row in genus_df.iterrows():
        counts = row.values.astype(int)
        tot = int(counts.sum())
        if tot < 500:
            continue
        depths = np.unique(np.linspace(500, min(tot, 25000), 12, dtype=int))
        probs = counts / tot
        obs = [int((rng.multinomial(d, probs) > 0).sum()) for d in depths]
        st = study_map.get(sid, "Unknown")
        lbl = st if st not in plotted_studies else None
        plotted_studies.add(st)
        ax.plot(depths, obs, color=color_map[st], alpha=0.4, linewidth=1.0, label=lbl)

    ax.axvline(5000, color="red", linestyle="--", linewidth=1.2, label="Min read threshold (5,000)")
    ax.set_xlabel("Subsampled Reads per Sample")
    ax.set_ylabel("Observed Genera")
    ax.set_title("Per-Sample Genus Rarefaction Curves Across Studies")
    ax.legend(frameon=True, fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config()
    seed = int(cfg["seed"])
    max_reads = int(cfg["resources"]["low_res_max_reads_per_sample"])
    meta = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "metadata.csv")
    silva_path = PROJECT_ROOT / "data" / "interim" / "silva" / "silva_nr99_v138.1_train_set.fa.gz"
    rscript = str(BIOINFO_BIN / "Rscript")
    dada2_script = str(PROJECT_ROOT / "scripts" / "dada2_study.R")

    studies_to_run = [args.study] if args.study else sorted(meta["study_id"].unique())
    for study_id in studies_to_run:
        grp = meta[meta["study_id"] == study_id]
        raw_dir = PROJECT_ROOT / "data" / "raw" / study_id
        interim_dir = PROJECT_ROOT / "data" / "interim" / "dada2" / study_id
        genus_csv = interim_dir / f"genus_counts_{study_id}.csv"
        qc_csv = interim_dir / f"qc_{study_id}.csv"
        if genus_csv.exists() and qc_csv.exists():
            LOGGER.info("[%s] DADA2 output already exists; skipping.", study_id)
            continue
        fq_dir = prepare_study_fastqs(study_id, raw_dir, interim_dir, grp["run_accession"].tolist(), max_reads=max_reads, seed=seed)
        LOGGER.info("[%s] Running DADA2 via Rscript...", study_id)
        subprocess.run(
            [rscript, dada2_script, study_id, str(fq_dir), str(interim_dir), str(silva_path)],
            check=True,
        )
        # Clean subsampled/trimmed copies after DADA2 finishes
        shutil.rmtree(interim_dir / "subsampled", ignore_errors=True)
        shutil.rmtree(interim_dir / "trimmed", ignore_errors=True)

    if args.study:
        return

    qc_frames = []
    genus_frames = []
    for study_id in sorted(meta["study_id"].unique()):
        interim_dir = PROJECT_ROOT / "data" / "interim" / "dada2" / study_id
        qc_frames.append(pd.read_csv(interim_dir / f"qc_{study_id}.csv"))
        gdf = pd.read_csv(interim_dir / f"genus_counts_{study_id}.csv", index_col=0)
        gdf.index = [f"{study_id}_{idx}" for idx in gdf.index]
        gdf.columns = [harmonize_genus_name(c) for c in gdf.columns]
        gdf = gdf.T.groupby(level=0).sum().T
        genus_frames.append(gdf)

    all_qc = pd.concat(qc_frames, ignore_index=True)
    all_qc.to_csv(PROJECT_ROOT / "results" / "tables" / "sequence_qc.csv", index=False)

    merged_genus = pd.concat(genus_frames, axis=0, sort=True).fillna(0).astype(int)
    merged_genus = merged_genus.reindex(meta["sample_id"]).fillna(0).astype(int)
    assert list(merged_genus.index) == list(meta["sample_id"]), "sample_id mismatch!"

    min_reads = int(cfg["qc"]["min_reads_per_sample"])
    read_totals = merged_genus.sum(axis=1)
    low_read_ids = read_totals[read_totals < min_reads].index.tolist()
    if low_read_ids:
        low_df = meta[meta["sample_id"].isin(low_read_ids)][["sample_id", "study_id", "run_accession"]].copy()
        low_df["nonchim_reads"] = [int(read_totals[s]) for s in low_df["sample_id"]]
        low_df.to_csv(PROJECT_ROOT / "logs" / "low_read_samples.csv", index=False)
        LOGGER.warning("Flagged %d samples with < %d reads (logged to logs/low_read_samples.csv)", len(low_read_ids), min_reads)

    merged_genus.to_csv(PROJECT_ROOT / "data" / "processed" / "genus_counts.csv")
    plot_rarefaction(merged_genus, meta, PROJECT_ROOT / "results" / "figures" / "rarefaction_curves.png")
    LOGGER.info("Saved data/processed/genus_counts.csv (%s) and QC outputs.", merged_genus.shape)


if __name__ == "__main__":
    main()
