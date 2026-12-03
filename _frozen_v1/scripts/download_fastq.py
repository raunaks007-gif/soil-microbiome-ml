"""Phase 1/2: Download SILVA 138.1 taxonomy and raw FASTQ files via prefetch + fasterq-dump with resume & R10 cap."""

from __future__ import annotations

import argparse
import gzip
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import PROJECT_ROOT, load_config, setup_logger

LOGGER = setup_logger("download_fastq", PROJECT_ROOT / "logs" / "phase1_download.log")
BIOINFO_BIN = PROJECT_ROOT / ".mamba" / "bioinfo" / "bin"
SILVA_URL = "https://zenodo.org/records/4587955/files/silva_nr99_v138.1_train_set.fa.gz?download=1"


def download_silva(dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / "silva_nr99_v138.1_train_set.fa.gz"
    if dest.exists() and dest.stat().st_size > 1_000_000:
        LOGGER.info("SILVA 138.1 already exists: %s", dest)
        return dest
    LOGGER.info("Downloading SILVA 138.1 training set from Zenodo 4587955...")
    with requests.get(SILVA_URL, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                f.write(chunk)
    LOGGER.info("Downloaded SILVA 138.1 (%.2f MB)", dest.stat().st_size / 1e6)
    return dest


def gzip_file(src: Path) -> Path:
    gz = src.with_suffix(src.suffix + ".gz")
    with open(src, "rb") as f_in, gzip.open(gz, "wb", compresslevel=1) as f_out:
        shutil.copyfileobj(f_in, f_out)
    src.unlink()
    return gz


def fetch_run(run_acc: str, study_dir: Path) -> bool:
    r1_gz = study_dir / f"{run_acc}_1.fastq.gz"
    r2_gz = study_dir / f"{run_acc}_2.fastq.gz"
    se_gz = study_dir / f"{run_acc}.fastq.gz"
    if (r1_gz.exists() and r2_gz.exists()) or se_gz.exists():
        return True

    sra_cache = study_dir / "_sra_cache"
    sra_cache.mkdir(parents=True, exist_ok=True)
    prefetch = str(BIOINFO_BIN / "prefetch")
    fasterq = str(BIOINFO_BIN / "fasterq-dump")

    for attempt in range(1, 4):
        try:
            subprocess.run(
                [prefetch, run_acc, "-O", str(sra_cache), "--max-size", "20G"],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            sra_target = sra_cache / run_acc / f"{run_acc}.sra"
            inp = str(sra_target) if sra_target.exists() else run_acc
            subprocess.run(
                [fasterq, inp, "--split-files", "--threads", "4", "--outdir", str(study_dir), "--temp", str(sra_cache)],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            for fq in study_dir.glob(f"{run_acc}*.fastq"):
                gzip_file(fq)
            shutil.rmtree(sra_cache / run_acc, ignore_errors=True)
            return True
        except Exception as exc:
            LOGGER.warning("Attempt %d failed for %s: %s", attempt, run_acc, exc)
            time.sleep(2 * attempt)
    return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--study", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config()
    meta = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "metadata.csv")
    if args.study:
        meta = meta[meta["study_id"] == args.study].copy()

    # Dry-run size check from discovery runinfo
    total_mb = 0.0
    for bp, g in meta.groupby("bioproject"):
        rf = PROJECT_ROOT / "data" / "interim" / "discovery" / f"{bp}_sra_runinfo.csv"
        if rf.exists():
            rinfo = pd.read_csv(rf)
            sub = rinfo[rinfo["Run"].isin(g["run_accession"])]
            mb = float(sub["size_MB"].sum())
            total_mb += mb
            print(f"{bp}: {len(sub)} runs, {mb:.1f} MB ({mb/1024:.2f} GB)")

    total_gb = total_mb / 1024.0
    cap_gb = float(cfg["resources"]["max_download_gb"])
    print(f"Total estimated SRA size: {total_gb:.2f} GB (R10 cap: {cap_gb:.1f} GB)")
    if total_gb > cap_gb:
        raise RuntimeError(f"Download size {total_gb:.2f} GB exceeds R10 cap {cap_gb:.1f} GB!")

    if args.dry_run:
        return

    download_silva(PROJECT_ROOT / "data" / "interim" / "silva")

    from concurrent.futures import ThreadPoolExecutor, as_completed

    raw_dir = PROJECT_ROOT / "data" / "raw"
    failed = []
    tasks = []
    for _, row in meta.iterrows():
        bp = row["bioproject"]
        run_acc = row["run_accession"]
        sdir = raw_dir / bp
        sdir.mkdir(parents=True, exist_ok=True)
        tasks.append((bp, run_acc, sdir))

    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(fetch_run, run_acc, sdir): (bp, run_acc) for bp, run_acc, sdir in tasks}
        for fut in as_completed(futs):
            bp, run_acc = futs[fut]
            try:
                ok = fut.result()
            except Exception as exc:
                LOGGER.error("Exception for %s/%s: %s", bp, run_acc, exc)
                ok = False
            if not ok:
                failed.append((bp, run_acc))
                LOGGER.error("FAILED permanently after 3 attempts: %s %s", bp, run_acc)
            else:
                LOGGER.info("Ready: %s/%s", bp, run_acc)

    if failed:
        pd.DataFrame(failed, columns=["bioproject", "run_accession"]).to_csv(
            PROJECT_ROOT / "logs" / "failed_downloads.csv", index=False
        )
    LOGGER.info("Download pass complete. Failed=%d / %d", len(failed), len(meta))


if __name__ == "__main__":
    main()
