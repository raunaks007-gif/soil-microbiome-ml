"""Check linked papers, BioSamples, and 16S vs ITS status for remaining candidate BioProjects."""

from __future__ import annotations

import json
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import PROJECT_ROOT

OUT_DIR = PROJECT_ROOT / "data" / "interim" / "discovery"


def fetch_biosamples_from_runinfo(bp: str) -> pd.DataFrame:
    bs_file = OUT_DIR / f"{bp}_biosamples.csv"
    if bs_file.exists():
        return pd.read_csv(bs_file)
    rf = OUT_DIR / f"{bp}_sra_runinfo.csv"
    if not rf.exists():
        return pd.DataFrame()
    df = pd.read_csv(rf)
    bs_accs = [str(x) for x in df["BioSample"].dropna().unique().tolist() if str(x).startswith("SAM")]
    rows = []
    for start in range(0, len(bs_accs), 50):
        batch = bs_accs[start : start + 50]
        time.sleep(0.35)
        xml_txt = requests.get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
            params={"db": "biosample", "id": ",".join(batch), "retmode": "xml"},
            timeout=25,
        ).text
        root = ET.fromstring(xml_txt)
        for bs in root.findall(".//BioSample"):
            row = {"biosample_accession": bs.attrib.get("accession"), "title": bs.findtext("./Description/Title")}
            for attr in bs.findall("./Attributes/Attribute"):
                k = attr.attrib.get("harmonized_name") or attr.attrib.get("attribute_name") or "attr"
                row[k] = attr.text
            rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv(bs_file, index=False)
    return res


def search_pmc_pubmed(term: str) -> list[dict]:
    time.sleep(0.35)
    r = requests.get(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
        params={"db": "pmc", "term": term, "retmax": 5, "retmode": "json"},
        timeout=20,
    ).json()
    ids = r.get("esearchresult", {}).get("idlist", [])
    if not ids:
        return []
    time.sleep(0.35)
    sm = requests.get(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
        params={"db": "pmc", "id": ",".join(ids), "retmode": "json"},
        timeout=20,
    ).json().get("result", {})
    return [{"pmcid": f"PMC{i}", "title": sm.get(i, {}).get("title"), "pubdate": sm.get(i, {}).get("pubdate")} for i in ids]


def main() -> None:
    for bp in ["PRJNA1126111", "PRJNA665712", "PRJNA730654"]:
        bs = fetch_biosamples_from_runinfo(bp)
        print(f"\n=== {bp} BioSamples ({len(bs)}) ===")
        print("Columns:", list(bs.columns))
        if not bs.empty:
            print(bs.head(4).to_string(index=False))

    queries = {
        "PRJNA1126111": '"PRJNA1126111"',
        "PRJNA665712": '"PRJNA665712" OR ("Ranakandorana" AND "16S")',
        "PRJNA730654": '"PRJNA730654" OR ("Leucanthemum vulgare" AND "Kashmir" AND "16S")',
        "PRJNA1209648": '"PRJNA1209648" OR "PRJEB84354"',
        "PRJNA1012368": '"PRJNA1012368" OR ("IIWBR" AND "rice-barley" AND "16S")',
    }
    paper_hits = {}
    for k, q in queries.items():
        paper_hits[k] = search_pmc_pubmed(q)
    print("\n=== PMC LINKED PAPERS ===")
    print(json.dumps(paper_hits, indent=2))
    (OUT_DIR / "remaining_linked_papers.json").write_text(json.dumps(paper_hits, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
