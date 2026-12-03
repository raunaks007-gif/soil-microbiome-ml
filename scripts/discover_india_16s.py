"""Targeted discovery of Indian & IGP soil/rhizosphere 16S datasets with soil chemistry."""

from __future__ import annotations

import json
import re
import sys
import time
from io import StringIO
from pathlib import Path
from typing import Any

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import PROJECT_ROOT, setup_logger

OUT_DIR = PROJECT_ROOT / "data" / "interim" / "discovery"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOGGER = setup_logger("discover_india_16s", PROJECT_ROOT / "logs" / "phase1_india.log")
HEADERS = {"User-Agent": "SoilMicrobiomeIGP/1.0"}


def get_json(url: str, params: dict[str, Any] | None = None) -> Any:
    for attempt in range(3):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=25)
            if r.status_code == 200:
                return r.json()
        except Exception as exc:
            LOGGER.warning("Attempt %d failed %s: %s", attempt + 1, url, exc)
        time.sleep(1.0 * (attempt + 1))
    return None


def get_text(url: str, params: dict[str, Any] | None = None) -> str | None:
    for attempt in range(3):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=30)
            if r.status_code == 200:
                return r.text
        except Exception as exc:
            LOGGER.warning("Attempt %d failed %s: %s", attempt + 1, url, exc)
        time.sleep(1.0 * (attempt + 1))
    return None


def search_epmc_targeted() -> pd.DataFrame:
    queries = [
        '(TITLE:rhizosphere OR TITLE:soil) AND (TITLE:wheat OR TITLE:rice OR TITLE:paddy OR TITLE:Indo-Gangetic OR TITLE:Punjab) AND (16S AND India) AND ("PRJNA" OR "PRJEB" OR "PRJDB")',
        '(TITLE:microbiome OR TITLE:bacterial OR TITLE:microbial) AND (TITLE:soil OR TITLE:rhizosphere) AND (TITLE:India OR TITLE:Punjab OR TITLE:"Indo-Gangetic") AND ("16S rRNA") AND ("organic carbon" OR "SOC" OR "physicochemical")',
        '("Indo-Gangetic" OR "Punjab, India" OR "Haryana" OR "Uttar Pradesh" OR "Bihar" OR "West Bengal") AND ("16S rRNA" AND ("MiSeq" OR "DADA2" OR "QIIME")) AND ("soil organic carbon" OR "organic carbon") AND ("PRJNA" OR "PRJEB")',
        '("wheat" OR "rice" OR "paddy") AND ("India") AND ("16S rRNA") AND ("PRJNA" OR "PRJEB") AND ("organic carbon" OR "pH") AND ("rhizosphere" OR "bulk soil")',
    ]
    rows = []
    seen = set()
    for q in queries:
        res = get_json(
            "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
            {"query": q, "format": "json", "resultType": "core", "pageSize": 50},
        )
        hits = (res or {}).get("resultList", {}).get("result", [])
        LOGGER.info("EuropePMC query returned %d hits", len(hits))
        for h in hits:
            key = h.get("pmcid") or h.get("doi") or h.get("pmid")
            if not key or key in seen:
                continue
            seen.add(key)
            rows.append({
                "pmcid": h.get("pmcid"),
                "pmid": h.get("pmid"),
                "doi": h.get("doi"),
                "year": h.get("pubYear"),
                "title": h.get("title"),
                "journal": (h.get("journalInfo") or {}).get("journal", {}).get("title"),
                "isOpenAccess": h.get("isOpenAccess"),
                "abstract": (h.get("abstractText") or "")[:600],
            })
    return pd.DataFrame(rows)


def search_sra_india() -> pd.DataFrame:
    queries = [
        '("India"[All Fields] OR "Punjab"[All Fields] OR "Indo-Gangetic"[All Fields]) AND "16S"[All Fields] AND ("soil"[All Fields] OR "rhizosphere"[All Fields]) AND ("wheat"[All Fields] OR "rice"[All Fields] OR "paddy"[All Fields])',
        '("Punjab"[All Fields] OR "Haryana"[All Fields] OR "Uttar Pradesh"[All Fields] OR "Bihar"[All Fields] OR "Indo-Gangetic"[All Fields]) AND "amplicon"[All Fields] AND "soil"[All Fields]',
    ]
    all_uids = []
    for q in queries:
        time.sleep(0.4)
        res = get_json(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
            {"db": "sra", "term": q, "retmax": 500, "retmode": "json"},
        )
        ids = (res or {}).get("esearchresult", {}).get("idlist", [])
        LOGGER.info("SRA query '%s...' -> %d UIDs", q[:60], len(ids))
        all_uids.extend(ids)
    all_uids = list(dict.fromkeys(all_uids))[:400]
    if not all_uids:
        return pd.DataFrame()
    dfs = []
    for start in range(0, len(all_uids), 100):
        batch = all_uids[start : start + 100]
        time.sleep(0.4)
        txt = get_text(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
            {"db": "sra", "id": ",".join(batch), "rettype": "runinfo", "retmode": "text"},
        )
        if txt and "," in txt:
            try:
                dfs.append(pd.read_csv(StringIO(txt)))
            except Exception as exc:
                LOGGER.warning("Failed parsing SRA runinfo batch: %s", exc)
    if not dfs:
        return pd.DataFrame()
    return pd.concat(dfs, ignore_index=True).drop_duplicates(subset=["Run"])


def main() -> None:
    epmc_df = search_epmc_targeted()
    epmc_df.to_csv(OUT_DIR / "epmc_targeted_india.csv", index=False)
    LOGGER.info("Saved %d unique EuropePMC candidate papers", len(epmc_df))

    # For open-access PMC papers in epmc_df, fetch XML from NCBI PMC efetch (more reliable than EBI fullTextXML)
    oa_pmcids = [p for p in epmc_df["pmcid"].dropna().tolist() if str(p).startswith("PMC")][:40]
    extracted = []
    for pmcid in oa_pmcids:
        time.sleep(0.35)
        xml_txt = get_text(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
            {"db": "pmc", "id": pmcid.replace("PMC", ""), "retmode": "xml"},
        )
        if not xml_txt:
            continue
        prjs = sorted(set(re.findall(r"\b(?:PRJ[EDN][A-Z]?\d+)\b", xml_txt)))
        has_tables = len(re.findall(r"<table-wrap", xml_txt))
        has_soc = bool(re.search(r"organic carbon|SOC\b", xml_txt, flags=re.I))
        has_ph = bool(re.search(r"\bpH\b", xml_txt))
        extracted.append({
            "pmcid": pmcid,
            "bioprojects": ";".join(prjs),
            "n_tables": has_tables,
            "mentions_soc": has_soc,
            "mentions_ph": has_ph,
        })
        if prjs and has_tables > 0:
            (OUT_DIR / f"{pmcid}_ncbi.xml").write_text(xml_txt, encoding="utf-8")
    pd.DataFrame(extracted).to_csv(OUT_DIR / "epmc_extracted_bioprojects.csv", index=False)

    sra_df = search_sra_india()
    if not sra_df.empty:
        sra_df.to_csv(OUT_DIR / "sra_india_runs.csv", index=False)
        bp_counts = sra_df.groupby("BioProject").agg(
            runs=("Run", "count"),
            spots=("spots", "sum"),
            size_MB=("size_MB", "sum"),
            platform=("Platform", "first"),
            layout=("LibraryLayout", "first"),
        ).reset_index().sort_values("runs", ascending=False)
        bp_counts.to_csv(OUT_DIR / "sra_india_bioprojects_summary.csv", index=False)
        LOGGER.info("Found %d BioProjects across %d SRA runs", len(bp_counts), len(sra_df))


if __name__ == "__main__":
    main()
