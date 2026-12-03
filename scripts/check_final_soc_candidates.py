"""Final check on remaining Indian 16S + SOC/pH candidates (Data in Brief, PMC12777282, PRJNA544901 SRA XML)."""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import PROJECT_ROOT

OUT_DIR = PROJECT_ROOT / "data" / "interim" / "discovery"


def main() -> None:
    # 1. Check PRJNA544901 SRA Experiment XML for treatment labels on B01..B18 / R01..R18
    es = requests.get(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
        params={"db": "sra", "term": "PRJNA544901[BioProject]", "retmax": 50, "retmode": "json"},
        timeout=20,
    ).json()
    ids = es.get("esearchresult", {}).get("idlist", [])
    if ids:
        sxml = requests.get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
            params={"db": "sra", "id": ",".join(ids[:10]), "retmode": "xml"},
            timeout=25,
        ).text
        print("=== PRJNA544901 SRA XML snippets ===")
        for m in re.findall(r"<EXPERIMENT [^>]+>.*?</EXPERIMENT>", sxml, re.S)[:5]:
            print(m[:600])

    # 2. Check PMC12777282 DOI & supplements
    p127 = OUT_DIR / "PMC12777282_ncbi.xml"
    if p127.exists():
        txt = p127.read_text(encoding="utf-8")
        doi = re.search(r'<article-id pub-id-type="doi">([^<]+)</article-id>', txt)
        print("\n=== PMC12777282 ===", doi.group(1) if doi else "")
        print("Supp mentions:", re.findall(r"<supplementary-material[^>]*>.*?</supplementary-material>", txt, re.S)[:5])

    # 3. Search EuropePMC for Data in Brief / Scientific Data / Mendeley Indian soil 16S
    queries = [
        '("Data in brief" OR "Scientific data") AND (India) AND ("16S") AND ("soil" OR "rhizosphere") AND ("organic carbon" OR "pH")',
        '("Mendeley Data" OR "figshare" OR "zenodo") AND (India) AND ("16S") AND ("soil organic carbon" OR "organic carbon") AND (rice OR wheat OR soil)',
        '("PRJNA" OR "PRJEB") AND ("rice" OR "wheat") AND ("India") AND ("16S") AND ("organic carbon") AND ("Table")',
    ]
    hits_out = []
    seen = set()
    for q in queries:
        try:
            r = requests.get(
                "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
                params={"query": q, "format": "json", "resultType": "lite", "pageSize": 30},
                timeout=25,
            ).json()
            for h in r.get("resultList", {}).get("result", []):
                k = h.get("pmcid") or h.get("doi")
                if k and k not in seen:
                    seen.add(k)
                    hits_out.append({
                        "pmcid": h.get("pmcid"),
                        "doi": h.get("doi"),
                        "year": h.get("pubYear"),
                        "journal": h.get("journalTitle"),
                        "title": h.get("title"),
                    })
        except Exception as exc:
            print("EPMC error:", exc)
    print(f"\n=== Data-in-Brief / Repo hits ({len(hits_out)}) ===")
    for h in hits_out[:25]:
        print(h)
    (OUT_DIR / "dib_repo_hits.json").write_text(json.dumps(hits_out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
