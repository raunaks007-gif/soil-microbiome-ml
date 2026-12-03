"""Search NCBI BioSample attributes and EuropePMC for additional Indian/IGP 16S studies with SOC/pH."""

from __future__ import annotations

import json
import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import PROJECT_ROOT, setup_logger

OUT_DIR = PROJECT_ROOT / "data" / "interim" / "discovery"
LOGGER = setup_logger("search_more", PROJECT_ROOT / "logs" / "phase1_more.log")
HEADERS = {"User-Agent": "SoilMicrobiomeIGP/1.0"}


def get_json(url: str, params: dict | None = None):
    for attempt in range(3):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=25)
            if r.status_code == 200:
                return r.json()
        except Exception:
            pass
        time.sleep(0.8 * (attempt + 1))
    return None


def get_text(url: str, params: dict | None = None):
    for attempt in range(3):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=25)
            if r.status_code == 200:
                return r.text
        except Exception:
            pass
        time.sleep(0.8 * (attempt + 1))
    return None


def search_epmc_indian_institutes() -> pd.DataFrame:
    queries = [
        '("Punjab Agricultural University" OR "PAU" OR "Ludhiana" OR "Karnal" OR "IARI" OR "New Delhi" OR "Varanasi" OR "Patna") AND ("16S rRNA" OR "16S amplicon") AND ("soil organic carbon" OR "organic carbon" OR "SOC") AND ("PRJNA" OR "PRJEB" OR "SRP")',
        '(India) AND ("soil bacterial" OR "rhizosphere bacterial" OR "rhizobiome") AND ("16S") AND ("PRJNA" OR "PRJEB") AND ("organic carbon" OR "SOC")',
        '(India) AND ("soil" AND "16S") AND ("PRJNA" OR "PRJEB") AND ("pH" AND "organic carbon") AND (rice OR wheat OR paddy OR maize OR sorghum OR millet)',
    ]
    rows = []
    seen = set()
    for q in queries:
        res = get_json(
            "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
            {"query": q, "format": "json", "resultType": "lite", "pageSize": 100},
        )
        hits = (res or {}).get("resultList", {}).get("result", [])
        LOGGER.info("EPMC query -> %d hits", len(hits))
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
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "epmc_indian_soil_16s.csv", index=False)
    return df


def search_biosample_india_soc() -> None:
    q = '("India"[All Fields]) AND ("soil"[All Fields] OR "rhizosphere"[All Fields]) AND ("tot_org_carb"[All Fields] OR "organic carbon"[All Fields] OR "ph"[All Fields]) AND ("metagenome"[Organism] OR "soil metagenome"[Organism] OR "rhizosphere metagenome"[Organism])'
    time.sleep(0.4)
    res = get_json(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
        {"db": "biosample", "term": q, "retmax": 500, "retmode": "json"},
    )
    ids = (res or {}).get("esearchresult", {}).get("idlist", [])
    LOGGER.info("BioSample India+soil+chem search -> %d IDs", len(ids))
    if not ids:
        return
    rows = []
    for start in range(0, min(len(ids), 400), 100):
        batch = ids[start : start + 100]
        time.sleep(0.4)
        xml_txt = get_text(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
            {"db": "biosample", "id": ",".join(batch), "retmode": "xml"},
        )
        if not xml_txt:
            continue
        root = ET.fromstring(xml_txt)
        for bs in root.findall(".//BioSample"):
            row = {
                "biosample": bs.attrib.get("accession"),
                "title": bs.findtext("./Description/Title"),
            }
            for link in bs.findall("./Links/Link"):
                if link.attrib.get("target") == "bioproject":
                    row["bioproject"] = link.attrib.get("label") or link.text
            for attr in bs.findall("./Attributes/Attribute"):
                k = attr.attrib.get("harmonized_name") or attr.attrib.get("attribute_name") or "attr"
                row[k] = attr.text
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "biosample_india_chem_hits.csv", index=False)
    LOGGER.info("Saved %d BioSample rows with cols: %s", len(df), list(df.columns)[:30])


def main() -> None:
    df = search_epmc_indian_institutes()
    oa_pmc = [p for p in df["pmcid"].dropna().tolist() if str(p).startswith("PMC")][:50]
    extracted = []
    for pmcid in oa_pmc:
        xml_path = OUT_DIR / f"{pmcid}_ncbi.xml"
        if xml_path.exists():
            txt = xml_path.read_text(encoding="utf-8")
        else:
            time.sleep(0.35)
            txt = get_text(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
                {"db": "pmc", "id": pmcid.replace("PMC", ""), "retmode": "xml"},
            )
            if not txt:
                continue
        prjs = sorted(set(re.findall(r"\b(?:PRJ[EDN][A-Z]?\d+|SRP\d+|ERP\d+)\b", txt)))
        # Check if India is actually the sampling site (not just affiliation/citation)
        body_match = bool(re.search(r"(?:India|Punjab|Haryana|Uttar Pradesh|Bihar|Bengal|Odisha|Gujarat|Maharashtra|Karnataka|Telangana|Assam|Meghalaya|Tamil Nadu|Kerala).{0,120}(?:soil|sample|collected|site|latitude|longitude)", txt, flags=re.I | re.S))
        if prjs and body_match:
            xml_path.write_text(txt, encoding="utf-8")
            extracted.append({
                "pmcid": pmcid,
                "bioprojects": ";".join(prjs),
                "n_tables": len(re.findall(r"<table-wrap", txt)),
                "title": df.loc[df["pmcid"] == pmcid, "title"].iloc[0],
            })
    pd.DataFrame(extracted).to_csv(OUT_DIR / "epmc_indian_extracted.csv", index=False)
    LOGGER.info("Indian sampling-site papers with BioProjects: %d", len(extracted))
    search_biosample_india_soc()


if __name__ == "__main__":
    main()
