"""Inspect candidate Indian/IGP BioProjects, BioSamples, and PMC papers for sample-level soil chemistry."""

from __future__ import annotations

import json
import re
import sys
import time
import xml.etree.ElementTree as ET
from io import StringIO
from pathlib import Path
from typing import Any

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import PROJECT_ROOT, setup_logger

OUT_DIR = PROJECT_ROOT / "data" / "interim" / "discovery"
LOGGER = setup_logger("inspect_candidates", PROJECT_ROOT / "logs" / "phase1_candidates.log")
HEADERS = {"User-Agent": "SoilMicrobiomeIGP/1.0"}


def get_json(url: str, params: dict[str, Any] | None = None) -> Any:
    for attempt in range(3):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=25)
            if r.status_code == 200:
                return r.json()
        except Exception:
            pass
        time.sleep(0.8 * (attempt + 1))
    return None


def get_text(url: str, params: dict[str, Any] | None = None) -> str | None:
    for attempt in range(3):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=30)
            if r.status_code == 200:
                return r.text
        except Exception:
            pass
        time.sleep(0.8 * (attempt + 1))
    return None


def inspect_bioproject(acc: str) -> dict[str, Any]:
    time.sleep(0.35)
    es = get_json(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
        {"db": "bioproject", "term": f"{acc}[All Fields]", "retmode": "json"},
    )
    uids = (es or {}).get("esearchresult", {}).get("idlist", [])
    info = {}
    if uids:
        time.sleep(0.35)
        sm = get_json(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
            {"db": "bioproject", "id": uids[0], "retmode": "json"},
        )
        info = (sm or {}).get("result", {}).get(uids[0], {})

    # Check linked PMC/PubMed articles in EuropePMC by BioProject accession
    ep = get_json(
        "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
        {"query": f'"{acc}"', "format": "json", "resultType": "lite", "pageSize": 10},
    )
    papers = [
        {"pmcid": h.get("pmcid"), "doi": h.get("doi"), "year": h.get("pubYear"), "title": h.get("title")}
        for h in (ep or {}).get("resultList", {}).get("result", [])
    ]

    # SRA runinfo
    time.sleep(0.35)
    sra_es = get_json(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
        {"db": "sra", "term": f"{acc}[BioProject]", "retmax": 500, "retmode": "json"},
    )
    sra_ids = (sra_es or {}).get("esearchresult", {}).get("idlist", [])
    n_runs, total_mb, layout, platform = 0, 0.0, "", ""
    if sra_ids:
        time.sleep(0.35)
        txt = get_text(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
            {"db": "sra", "id": ",".join(sra_ids[:200]), "rettype": "runinfo", "retmode": "text"},
        )
        if txt and "," in txt:
            df = pd.read_csv(StringIO(txt))
            df.to_csv(OUT_DIR / f"{acc}_sra_runinfo.csv", index=False)
            n_runs = len(df)
            total_mb = float(df["size_MB"].sum()) if "size_MB" in df else 0.0
            layout = str(df["LibraryLayout"].iloc[0]) if "LibraryLayout" in df and len(df) else ""
            platform = str(df["Platform"].iloc[0]) if "Platform" in df and len(df) else ""

    # BioSample attributes
    time.sleep(0.35)
    bs_es = get_json(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
        {"db": "biosample", "term": f"{acc}[BioProject]", "retmax": 200, "retmode": "json"},
    )
    bs_ids = (bs_es or {}).get("esearchresult", {}).get("idlist", [])
    bs_cols = []
    if bs_ids:
        time.sleep(0.35)
        xml_txt = get_text(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
            {"db": "biosample", "id": ",".join(bs_ids[:100]), "retmode": "xml"},
        )
        if xml_txt:
            root = ET.fromstring(xml_txt)
            rows = []
            for bs in root.findall(".//BioSample"):
                row = {
                    "biosample_accession": bs.attrib.get("accession"),
                    "title": bs.findtext("./Description/Title"),
                }
                for attr in bs.findall("./Attributes/Attribute"):
                    k = attr.attrib.get("harmonized_name") or attr.attrib.get("attribute_name") or "attr"
                    row[k] = attr.text
                rows.append(row)
            if rows:
                bs_df = pd.DataFrame(rows)
                bs_df.to_csv(OUT_DIR / f"{acc}_biosamples.csv", index=False)
                bs_cols = list(bs_df.columns)

    return {
        "accession": acc,
        "title": info.get("project_title"),
        "description": (info.get("project_description") or "")[:300],
        "n_runs": n_runs,
        "size_MB": total_mb,
        "platform": platform,
        "layout": layout,
        "n_biosamples": len(bs_ids),
        "biosample_cols": bs_cols,
        "papers": papers,
    }


def search_more_epmc() -> pd.DataFrame:
    queries = [
        '(Punjab OR Haryana OR "Indo-Gangetic" OR "Uttar Pradesh" OR Bihar) AND ("16S rRNA" OR "16S amplicon") AND ("soil organic carbon" OR "organic carbon") AND (wheat OR rice OR paddy) AND (rhizosphere OR "soil bacterial")',
        '("India") AND ("16S rRNA") AND ("soil organic carbon" OR "organic carbon") AND (wheat OR rice OR paddy) AND (MiSeq OR Illumina OR QIIME OR DADA2)',
        '("Punjab" AND "India") AND ("16S" AND "soil") AND (wheat OR rice OR paddy OR agriculture)',
        '("Indo-Gangetic" OR "IGP") AND ("16S" AND ("rhizosphere" OR "soil")) AND ("pH" AND ("carbon" OR "SOC"))',
    ]
    rows = []
    seen = set()
    for q in queries:
        res = get_json(
            "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
            {"query": q, "format": "json", "resultType": "lite", "pageSize": 50},
        )
        hits = (res or {}).get("resultList", {}).get("result", [])
        LOGGER.info("Broad EPMC query -> %d hits", len(hits))
        for h in hits:
            k = h.get("pmcid") or h.get("doi") or h.get("pmid")
            if not k or k in seen:
                continue
            seen.add(k)
            rows.append({
                "pmcid": h.get("pmcid"),
                "doi": h.get("doi"),
                "year": h.get("pubYear"),
                "title": h.get("title"),
                "journal": h.get("journalTitle"),
                "isOpenAccess": h.get("isOpenAccess"),
            })
    return pd.DataFrame(rows)


def main() -> None:
    candidates = [
        "PRJNA914075", "PRJNA544901", "PRJNA851912", "PRJNA1358411",
        "PRJNA1209648", "PRJEB84354", "PRJNA1012368", "PRJNA1560993",
        "PRJNA1027613", "PRJNA574892", "PRJNA887236",
    ]
    results = []
    for c in candidates:
        LOGGER.info("Inspecting %s", c)
        results.append(inspect_bioproject(c))
    (OUT_DIR / "candidate_bioprojects_detail.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    more_df = search_more_epmc()
    more_df.to_csv(OUT_DIR / "epmc_broad_india_igp.csv", index=False)
    LOGGER.info("Saved %d broad EPMC hits", len(more_df))

    # Extract BioProjects & tables from broad OA PMC hits
    oa_pmcids = [p for p in more_df["pmcid"].dropna().tolist() if str(p).startswith("PMC")][:60]
    extracted = []
    for pmcid in oa_pmcids:
        xml_path = OUT_DIR / f"{pmcid}_ncbi.xml"
        if xml_path.exists():
            xml_txt = xml_path.read_text(encoding="utf-8")
        else:
            time.sleep(0.35)
            xml_txt = get_text(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
                {"db": "pmc", "id": pmcid.replace("PMC", ""), "retmode": "xml"},
            )
            if not xml_txt:
                continue
        prjs = sorted(set(re.findall(r"\b(?:PRJ[EDN][A-Z]?\d+|SRP\d+|ERP\d+)\b", xml_txt)))
        n_tables = len(re.findall(r"<table-wrap", xml_txt))
        has_india = bool(re.search(r"\b(?:India|Punjab|Haryana|Uttar Pradesh|Bihar|Bengal|Odisha|Assam|Ludhiana|Karnal|Patna|Varanasi)\b", xml_txt))
        if prjs and has_india:
            xml_path.write_text(xml_txt, encoding="utf-8")
        extracted.append({
            "pmcid": pmcid,
            "bioprojects": ";".join(prjs),
            "n_tables": n_tables,
            "has_india_kw": has_india,
            "has_soc_kw": bool(re.search(r"organic carbon|\bSOC\b", xml_txt, flags=re.I)),
        })
    pd.DataFrame(extracted).to_csv(OUT_DIR / "epmc_broad_extracted.csv", index=False)
    LOGGER.info("Broad extraction complete (%d OA papers checked)", len(extracted))


if __name__ == "__main__":
    main()
