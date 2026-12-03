"""Resolve SRA BioProjects for Indian BioSamples with SOC/pH and inspect 28 EPMC papers."""

from __future__ import annotations

import json
import re
import sys
import time
from io import StringIO
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import PROJECT_ROOT, setup_logger

OUT_DIR = PROJECT_ROOT / "data" / "interim" / "discovery"
LOGGER = setup_logger("resolve_bs", PROJECT_ROOT / "logs" / "phase1_resolve_bs.log")


def main() -> None:
    bs = pd.read_csv(OUT_DIR / "biosample_india_chem_hits.csv")
    # Resolve SRA runinfo for BioSamples where bioproject is NaN and tot_org_carb or ph is present
    nan_bs = bs[bs["bioproject"].isna()]["biosample"].dropna().tolist()
    LOGGER.info("Resolving %d BioSamples without BioProject link", len(nan_bs))
    rows = []
    for start in range(0, len(nan_bs), 25):
        batch = nan_bs[start : start + 25]
        term = " OR ".join(f"{x}[BioSample]" for x in batch)
        time.sleep(0.4)
        r = requests.get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
            params={"db": "sra", "term": term, "retmax": 200, "retmode": "json"},
            timeout=25,
        )
        ids = r.json().get("esearchresult", {}).get("idlist", []) if r.status_code == 200 else []
        if ids:
            time.sleep(0.4)
            txt = requests.get(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
                params={"db": "sra", "id": ",".join(ids), "rettype": "runinfo", "retmode": "text"},
                timeout=30,
            ).text
            if "," in txt:
                rows.append(pd.read_csv(StringIO(txt)))
    if rows:
        sra_nan = pd.concat(rows, ignore_index=True).drop_duplicates(subset=["Run"])
        sra_nan.to_csv(OUT_DIR / "nan_biosamples_sra_runinfo.csv", index=False)
        print("Resolved nan BioSamples -> BioProjects:")
        print(sra_nan.groupby(["BioProject", "LibraryStrategy", "Platform"]).size())

    # Check SRA runinfo + papers for PRJNA665712, PRJNA1126111, PRJNA252425, PRJNA579851, PRJNA1531277
    extra_bps = ["PRJNA665712", "PRJNA1126111", "PRJNA252425", "PRJNA579851", "PRJNA1531277"]
    if rows:
        extra_bps.extend([x for x in sra_nan["BioProject"].dropna().unique().tolist() if x not in extra_bps])
    summary = []
    for bp in extra_bps:
        time.sleep(0.4)
        es = requests.get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
            params={"db": "sra", "term": f"{bp}[BioProject]", "retmax": 300, "retmode": "json"},
            timeout=25,
        ).json()
        ids = es.get("esearchresult", {}).get("idlist", [])
        n_runs, strat, plat, mb = 0, "", "", 0.0
        if ids:
            time.sleep(0.4)
            txt = requests.get(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
                params={"db": "sra", "id": ",".join(ids[:200]), "rettype": "runinfo", "retmode": "text"},
                timeout=30,
            ).text
            if "," in txt:
                df = pd.read_csv(StringIO(txt))
                df.to_csv(OUT_DIR / f"{bp}_sra_runinfo.csv", index=False)
                n_runs = len(df)
                strat = str(df["LibraryStrategy"].iloc[0]) if len(df) else ""
                plat = str(df["Platform"].iloc[0]) if len(df) else ""
                mb = float(df["size_MB"].sum()) if "size_MB" in df else 0.0
        ep = requests.get(
            "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
            params={"query": f'"{bp}"', "format": "json", "resultType": "lite", "pageSize": 5},
            timeout=20,
        ).json()
        papers = [{"pmcid": h.get("pmcid"), "doi": h.get("doi"), "title": h.get("title")} for h in ep.get("resultList", {}).get("result", [])]
        summary.append({"bioproject": bp, "n_runs": n_runs, "strategy": strat, "platform": plat, "size_MB": mb, "papers": papers})
    (OUT_DIR / "extra_bioprojects_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

    # Also check epmc_indian_soil_16s.csv
    ep_df = pd.read_csv(OUT_DIR / "epmc_indian_soil_16s.csv")
    print("\n=== epmc_indian_soil_16s.csv ===")
    print(ep_df[["pmcid", "year", "title"]].to_string(index=False))


if __name__ == "__main__":
    main()
