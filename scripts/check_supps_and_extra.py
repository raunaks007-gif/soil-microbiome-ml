"""Check supplementary files, BioSample details, and Zenodo/Figshare/SRA for Indian soil 16S + SOC datasets."""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import PROJECT_ROOT, setup_logger

OUT_DIR = PROJECT_ROOT / "data" / "interim" / "discovery"
SUPP_DIR = OUT_DIR / "supplements"
SUPP_DIR.mkdir(parents=True, exist_ok=True)
LOGGER = setup_logger("check_supps", PROJECT_ROOT / "logs" / "phase1_supps.log")
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; SoilMicrobiomeIGP/1.0)"}


def fetch_pmc_supp_links(pmcid: str) -> list[str]:
    url = f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/"
    try:
        r = requests.get(url, headers=HEADERS, timeout=25)
        if r.status_code == 200:
            links = sorted(set(re.findall(r'href="([^"]*(?:bin/|supp|Table|Data_Sheet|MOESM|mmc)[^"]*)"', r.text, flags=re.I)))
            return links
    except Exception as exc:
        LOGGER.warning("PMC page fetch failed for %s: %s", pmcid, exc)
    return []


def inspect_runinfo_details() -> None:
    for bp in ["PRJNA1012368", "PRJNA1209648", "PRJNA914075", "PRJNA544901", "PRJNA851912", "PRJNA719998"]:
        rf = OUT_DIR / f"{bp}_sra_runinfo.csv"
        if not rf.exists():
            continue
        df = pd.read_csv(rf)
        print(f"\n=== {bp} ({len(df)} runs) ===")
        for col in ["LibraryStrategy", "LibrarySelection", "LibrarySource", "LibraryLayout", "avgLength"]:
            if col in df.columns:
                print(f"  {col}: {df[col].value_counts().to_dict()}")
        if "LibraryName" in df.columns:
            print("  LibraryNames:", df["LibraryName"].astype(str).tolist()[:40])
        if "SampleName" in df.columns:
            print("  SampleNames:", df["SampleName"].astype(str).tolist()[:40])


def search_zenodo_figshare() -> None:
    z_hits = []
    for q in ["soil 16S India organic carbon", "wheat rhizosphere 16S India", "rice rhizosphere 16S India", "Punjab soil 16S"]:
        try:
            r = requests.get("https://zenodo.org/api/records", params={"q": q, "size": 15}, timeout=20)
            if r.status_code == 200:
                for h in r.json().get("hits", {}).get("hits", []):
                    z_hits.append({
                        "source": "zenodo",
                        "id": h.get("id"),
                        "doi": h.get("doi"),
                        "title": h.get("metadata", {}).get("title"),
                        "files": [f.get("key") for f in h.get("files", [])][:10],
                    })
        except Exception as exc:
            LOGGER.warning("Zenodo failed: %s", exc)
    f_hits = []
    for q in ["wheat rhizosphere 16S India", "Indo-Gangetic soil 16S", "Punjab soil microbiome 16S", "India soil organic carbon 16S"]:
        try:
            r = requests.post("https://api.figshare.com/v2/articles/search", json={"search_for": q, "page_size": 15}, timeout=20)
            if r.status_code == 200:
                for h in r.json():
                    f_hits.append({
                        "source": "figshare",
                        "id": h.get("id"),
                        "doi": h.get("doi"),
                        "title": h.get("title"),
                    })
        except Exception as exc:
            LOGGER.warning("Figshare failed: %s", exc)
    (OUT_DIR / "zenodo_figshare_hits.json").write_text(json.dumps({"zenodo": z_hits, "figshare": f_hits}, indent=2), encoding="utf-8")
    LOGGER.info("Zenodo hits: %d | Figshare hits: %d", len(z_hits), len(f_hits))


def main() -> None:
    inspect_runinfo_details()
    supp_map = {}
    for pmcid in ["PMC10226189", "PMC10356824", "PMC7283456", "PMC11079051", "PMC10307972", "PMC6764247", "PMC9702084", "PMC9769940"]:
        links = fetch_pmc_supp_links(pmcid)
        supp_map[pmcid] = links
        LOGGER.info("%s -> %d supp links", pmcid, len(links))
    (OUT_DIR / "pmc_supp_links.json").write_text(json.dumps(supp_map, indent=2), encoding="utf-8")
    search_zenodo_figshare()


if __name__ == "__main__":
    main()
