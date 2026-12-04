"""Verify candidate BioProjects & discover downloadable 16S + sample-level soil pH datasets.

Checks:
1. Priority candidates from user prompt:
   - PRJEB88143 (PMC12777282 turmeric soil) via ENA Portal & EBI BioSamples
   - PRJNA851912 (Peanut rhizosphere) & PRJNA1126111 (Central India black soil)
   - PRJNA1470979 (NCBI BioProject / SRA existence check)
   - PMC8225767 (Bathinda Bathinda soil, PRJNA689921) via PMC XML & BioSample/SRA
2. Local BioSample chemistry hits: PRJNA252425, PRJNA579851, PRJNA1538705, PRJNA1531277
3. Zenodo & MGnify open-access soil 16S bacterial datasets with sample-level pH.
"""

from __future__ import annotations

from io import StringIO
import json
from pathlib import Path
import re
import time
import xml.etree.ElementTree as ET

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "data_ext" / "acquisition"
OUT_DIR.mkdir(parents=True, exist_ok=True)
HEADERS = {"User-Agent": "SoilIntelligenceResearch/2.0 (mailto:research@example.org)"}


def safe_get(url: str, params: dict | None = None, timeout: int = 25) -> requests.Response | None:
    for attempt in range(3):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=timeout)
            if r.status_code == 200:
                return r
        except Exception as exc:
            print(f"  [warn] GET {url} attempt {attempt+1}: {exc}")
        time.sleep(0.8 * (attempt + 1))
    return None


def check_ncbi_bioproject(acc: str) -> dict:
    info = {"bioproject": acc, "esearch_count": 0, "sra_runs": 0, "amplicon_16s_runs": 0, "biosamples_with_ph": 0}
    r = safe_get(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
        {"db": "bioproject", "term": f"{acc}[PRJA] OR {acc}[All Fields]", "retmode": "json"},
    )
    if r:
        res = r.json().get("esearchresult", {})
        info["esearch_count"] = int(res.get("count", 0))
    # SRA runinfo
    sr = safe_get(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
        {"db": "sra", "term": f"{acc}[BioProject]", "retmax": 500, "retmode": "json"},
    )
    ids = sr.json().get("esearchresult", {}).get("idlist", []) if sr else []
    if ids:
        ef = safe_get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
            {"db": "sra", "id": ",".join(ids[:300]), "rettype": "runinfo", "retmode": "text"},
        )
        if ef and "," in ef.text:
            df_sra = pd.read_csv(StringIO(ef.text))
            df_sra.to_csv(OUT_DIR / f"{acc}_sra_runinfo.csv", index=False)
            info["sra_runs"] = int(len(df_sra))
            info["library_strategies"] = df_sra["LibraryStrategy"].value_counts().to_dict() if "LibraryStrategy" in df_sra else {}
            info["platforms"] = df_sra["Platform"].value_counts().to_dict() if "Platform" in df_sra else {}
            info["layouts"] = df_sra["LibraryLayout"].value_counts().to_dict() if "LibraryLayout" in df_sra else {}
            info["total_MB"] = round(float(pd.to_numeric(df_sra.get("size_MB", 0), errors="coerce").sum()), 1)

    # BioSample XML
    bs = safe_get(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
        {"db": "biosample", "term": f"{acc}[BioProject]", "retmax": 500, "retmode": "json"},
    )
    bids = bs.json().get("esearchresult", {}).get("idlist", []) if bs else []
    info["biosample_count"] = len(bids)
    if bids:
        bx = safe_get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
            {"db": "biosample", "id": ",".join(bids[:300]), "retmode": "xml"},
        )
        if bx:
            root = ET.fromstring(bx.text)
            rows = []
            for sample in root.findall(".//BioSample"):
                row = {
                    "biosample": sample.attrib.get("accession", ""),
                    "title": (sample.findtext(".//Description/Title") or "").strip(),
                }
                for attr in sample.findall(".//Attributes/Attribute"):
                    k = attr.attrib.get("harmonized_name") or attr.attrib.get("attribute_name") or ""
                    if k:
                        row[k] = (attr.text or "").strip()
                rows.append(row)
            df_bs = pd.DataFrame(rows)
            df_bs.to_csv(OUT_DIR / f"{acc}_biosamples.csv", index=False)
            ph_cols = [c for c in df_bs.columns if c.lower() in ("ph", "soil_ph")]
            if ph_cols:
                vals = pd.to_numeric(df_bs[ph_cols[0]], errors="coerce")
                info["biosamples_with_ph"] = int(vals.notna().sum())
                info["ph_range"] = [float(vals.min()), float(vals.max())] if vals.notna().any() else []
    return info


def check_prjeb88143_ena() -> dict:
    info = {"bioproject": "PRJEB88143", "ena_runs": 0, "biosamples_checked": 0, "biosamples_with_ph": 0}
    r = safe_get(
        "https://www.ebi.ac.uk/ena/portal/api/filereport",
        {
            "accession": "PRJEB88143",
            "result": "read_run",
            "fields": "run_accession,sample_accession,sample_alias,sample_title,library_strategy,library_source,instrument_platform,read_count,fastq_bytes",
            "format": "tsv",
        },
    )
    if r and r.text.strip():
        df = pd.read_csv(StringIO(r.text), sep="\t")
        df.to_csv(OUT_DIR / "PRJEB88143_ena_read_runs.tsv", sep="\t", index=False)
        info["ena_runs"] = int(len(df))
        info["unique_samples"] = int(df["sample_accession"].nunique())
        # Spot-check EBI BioSamples for pH attribute across soil accessions
        samp_accs = df["sample_accession"].dropna().unique().tolist()
        for acc in samp_accs[:15]:
            sr = safe_get(f"https://www.ebi.ac.uk/biosamples/samples/{acc}.json")
            if sr:
                info["biosamples_checked"] += 1
                chars = sr.json().get("characteristics", {})
                if any("ph" in k.lower() for k in chars):
                    info["biosamples_with_ph"] += 1
                    info["sample_char_keys"] = list(chars.keys())
    return info


def check_pmc8225767() -> dict:
    info = {"pmcid": "PMC8225767", "bioproject": "PRJNA689921"}
    r = safe_get(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
        {"db": "pmc", "id": "PMC8225767", "retmode": "xml"},
    )
    if r:
        (OUT_DIR / "PMC8225767.xml").write_text(r.text, encoding="utf-8")
        txt = re.sub(r"<[^>]+>", " ", r.text)
        txt = re.sub(r"\s+", " ", txt)
        info["xml_len"] = len(r.text)
        info["tables_count"] = r.text.count("<table-wrap")
        ph_hits = []
        for m in re.finditer(r"(pH|Bathinda|PRJNA689921|SAMN\d+)", txt):
            ph_hits.append(txt[max(0, m.start() - 80) : min(len(txt), m.end() + 140)])
        info["ph_snippets"] = ph_hits[:12]
    info["ncbi_sra_bs"] = check_ncbi_bioproject("PRJNA689921")
    return info


def search_zenodo_soil_16s_ph() -> list[dict]:
    queries = [
        '"soil pH" "16S" "genus" csv',
        '"soil pH" "16S" "ASV" csv',
        '"soil pH" "16S" "OTU" taxonomy',
        '"soil" "16S" "pH" "India"',
    ]
    hits = {}
    for q in queries:
        r = safe_get("https://zenodo.org/api/records", {"q": q, "size": 15})
        if not r:
            continue
        for h in r.json().get("hits", {}).get("hits", []):
            rid = h.get("id")
            if rid in hits:
                continue
            files = [
                {"key": f.get("key"), "size_mb": round((f.get("size") or 0) / 1e6, 2), "url": f.get("links", {}).get("self")}
                for f in h.get("files", [])
            ]
            data_files = [f for f in files if any(str(f["key"]).lower().endswith(ext) for ext in (".csv", ".tsv", ".txt", ".xlsx", ".zip"))]
            if data_files:
                hits[rid] = {
                    "id": rid,
                    "doi": h.get("doi"),
                    "title": h.get("metadata", {}).get("title"),
                    "files": data_files[:10],
                }
    return list(hits.values())


def search_mgnify_soil_ph() -> list[dict]:
    out = []
    for kw in ["soil pH", "rhizosphere pH", "India soil 16S"]:
        r = safe_get(
            "https://www.ebi.ac.uk/metagenomics/api/v1/studies",
            {"search": kw, "biome_name": "Soil", "page_size": 15},
        )
        if not r:
            continue
        for item in r.json().get("data", []):
            attrs = item.get("attributes", {})
            out.append({
                "study_id": item.get("id"),
                "accession": attrs.get("bioproject"),
                "samples_count": attrs.get("samples-count"),
                "study_name": attrs.get("study-name"),
            })
    # Check candidate BioProjects in MGnify
    for bp in ["PRJNA887236", "PRJNA914075", "PRJNA665712", "PRJNA851912", "PRJNA1126111", "PRJNA252425", "PRJNA579851", "PRJNA689921", "PRJNA1538705", "PRJEB88143"]:
        r = safe_get("https://www.ebi.ac.uk/metagenomics/api/v1/studies", {"accession": bp})
        if r and r.json().get("data"):
            for item in r.json().get("data", []):
                attrs = item.get("attributes", {})
                out.append({
                    "study_id": item.get("id"),
                    "accession": bp,
                    "samples_count": attrs.get("samples-count"),
                    "study_name": attrs.get("study-name"),
                    "matched_candidate": True,
                })
    return out


def main() -> None:
    report = {}
    print("1. Checking PRJEB88143 on ENA & BioSamples...")
    report["PRJEB88143"] = check_prjeb88143_ena()
    print(json.dumps(report["PRJEB88143"], indent=2))

    print("\n2. Checking PRJNA1470979 existence on NCBI...")
    report["PRJNA1470979"] = check_ncbi_bioproject("PRJNA1470979")
    print(json.dumps(report["PRJNA1470979"], indent=2))

    print("\n3. Checking PMC8225767 / PRJNA689921 (Bathinda)...")
    report["PMC8225767_PRJNA689921"] = check_pmc8225767()
    print(json.dumps({k: v for k, v in report["PMC8225767_PRJNA689921"].items() if k != "ph_snippets"}, indent=2))

    print("\n4. Checking extra local Indian BioProjects (PRJNA1538705, PRJNA579851, PRJNA252425)...")
    for bp in ["PRJNA1538705", "PRJNA579851", "PRJNA252425"]:
        report[bp] = check_ncbi_bioproject(bp)
        print(bp, json.dumps(report[bp], indent=2))

    print("\n5. Searching Zenodo soil 16S + pH tabular archives...")
    z = search_zenodo_soil_16s_ph()
    report["zenodo_hits"] = z
    print(f"Found {len(z)} Zenodo records with data files")
    for rec in z[:12]:
        print(" ", rec["id"], rec["title"][:80], [f["key"] for f in rec["files"][:4]])

    print("\n6. Checking MGnify soil studies...")
    mg = search_mgnify_soil_ph()
    report["mgnify_hits"] = mg
    print(f"Found {len(mg)} MGnify entries")
    for m in mg[:15]:
        print(" ", m)

    (OUT_DIR / "acquisition_probe_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nWrote data_ext/acquisition/acquisition_probe_report.json")


if __name__ == "__main__":
    main()
