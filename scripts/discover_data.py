"""Phase 1: Automated discovery and metadata inspection from NCBI (BioProject, SRA, BioSample, PMC), ENA, and CrossRef."""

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
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOGGER = setup_logger("discover_data", PROJECT_ROOT / "logs" / "phase1_discovery.log")

HEADERS = {"User-Agent": "SoilMicrobiomeIGP/1.0 (mailto:student_project@example.org)"}
TIMEOUT = 15


def get_json(url: str, params: dict[str, Any] | None = None) -> dict[str, Any] | list[Any] | None:
    for attempt in range(2):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=TIMEOUT)
            if r.status_code == 200:
                return r.json()
            LOGGER.warning("HTTP %s for %s", r.status_code, r.url)
        except Exception as exc:
            LOGGER.warning("Attempt %d failed for %s: %s", attempt + 1, url, exc)
        time.sleep(1.0)
    return None


def get_text(url: str, params: dict[str, Any] | None = None) -> str | None:
    for attempt in range(2):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=TIMEOUT)
            if r.status_code == 200:
                return r.text
            LOGGER.warning("HTTP %s for %s", r.status_code, r.url)
        except Exception as exc:
            LOGGER.warning("Attempt %d failed for %s: %s", attempt + 1, url, exc)
        time.sleep(1.0)
    return None


def fetch_ncbi_sra_runinfo(acc: str) -> pd.DataFrame:
    """Fetch SRA runinfo CSV via NCBI eutils (esearch -> efetch rettype=runinfo)."""
    res = get_json(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
        {"db": "sra", "term": f"{acc}[BioProject] OR {acc}[All Fields]", "retmax": 500, "retmode": "json"},
    )
    ids = (res or {}).get("esearchresult", {}).get("idlist", [])
    if not ids:
        return pd.DataFrame()
    dfs = []
    for start in range(0, len(ids), 200):
        batch = ids[start : start + 200]
        time.sleep(0.35)
        txt = get_text(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
            {"db": "sra", "id": ",".join(batch), "rettype": "runinfo", "retmode": "text"},
        )
        if txt and "Run," in txt:
            dfs.append(pd.read_csv(StringIO(txt)))
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


def fetch_ena_filereport(accession: str) -> pd.DataFrame:
    fields = (
        "study_accession,secondary_study_accession,sample_accession,"
        "experiment_accession,run_accession,scientific_name,instrument_platform,"
        "instrument_model,library_layout,library_strategy,library_source,read_count,base_count,"
        "fastq_bytes,fastq_ftp,sample_alias,sample_title,country,lat,lon,collection_date"
    )
    txt = get_text(
        "https://www.ebi.ac.uk/ena/portal/api/filereport",
        {"accession": accession, "result": "read_run", "fields": fields, "format": "tsv"},
    )
    if not txt or len(txt.strip().splitlines()) <= 1:
        return pd.DataFrame()
    return pd.read_csv(StringIO(txt), sep="\t")


def fetch_ncbi_bioproject_summary(acc: str) -> dict[str, Any]:
    res = get_json(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
        {"db": "bioproject", "term": f"{acc}[All Fields]", "retmode": "json"},
    )
    ids = (res or {}).get("esearchresult", {}).get("idlist", [])
    if not ids:
        return {"accession": acc, "found": False}
    time.sleep(0.35)
    summary = get_json(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
        {"db": "bioproject", "id": ",".join(ids), "retmode": "json"},
    )
    info = (summary or {}).get("result", {}).get(ids[0], {})
    return {
        "accession": acc,
        "found": True,
        "uid": ids[0],
        "title": info.get("project_title"),
        "description": info.get("project_description"),
        "organism": info.get("organism_name"),
        "project_data_type": info.get("project_data_type"),
        "registration_date": info.get("registration_date"),
    }


def fetch_ncbi_biosamples_for_bioproject(acc: str) -> pd.DataFrame:
    res = get_json(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
        {"db": "biosample", "term": f"{acc}[BioProject] OR {acc}[All Fields]", "retmax": 500, "retmode": "json"},
    )
    ids = (res or {}).get("esearchresult", {}).get("idlist", [])
    if not ids:
        return pd.DataFrame()
    rows = []
    for start in range(0, len(ids), 100):
        batch = ids[start : start + 100]
        time.sleep(0.35)
        xml_txt = get_text(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
            {"db": "biosample", "id": ",".join(batch), "retmode": "xml"},
        )
        if not xml_txt:
            continue
        root = ET.fromstring(xml_txt)
        for bs in root.findall(".//BioSample"):
            row: dict[str, Any] = {
                "biosample_accession": bs.attrib.get("accession"),
                "title": bs.findtext("./Description/Title"),
                "organism": bs.findtext("./Description/Organism/OrganismName"),
            }
            for attr in bs.findall("./Attributes/Attribute"):
                k = attr.attrib.get("harmonized_name") or attr.attrib.get("attribute_name") or "attr"
                row[k] = attr.text
            rows.append(row)
    return pd.DataFrame(rows)


def inspect_pmc_or_doi(identifier: str) -> dict[str, Any]:
    out: dict[str, Any] = {"identifier": identifier, "found": False}
    pmcid = identifier if identifier.startswith("PMC") else None

    if not pmcid:
        # CrossRef lookup
        cr = get_json(f"https://api.crossref.org/works/{identifier}")
        if cr and "message" in cr:
            msg = cr["message"]
            out["found"] = True
            out["title"] = (msg.get("title") or [""])[0]
            out["journal"] = (msg.get("container-title") or [""])[0]
            out["crossref_links"] = [l.get("URL") for l in msg.get("link", [])]
            out["abstract"] = msg.get("abstract")
        # Resolve PMCID via NCBI ID Converter
        conv = get_json(
            "https://www.ncbi.nlm.nih.gov/pmc/utils/idconv/v1.0/",
            {"ids": identifier, "format": "json"},
        )
        recs = (conv or {}).get("records", [])
        if recs and recs[0].get("pmcid"):
            pmcid = recs[0]["pmcid"]
            out["pmcid"] = pmcid
            out["pmid"] = recs[0].get("pmid")

    if pmcid:
        out["found"] = True
        out["pmcid"] = pmcid
        num_id = pmcid.replace("PMC", "")
        time.sleep(0.35)
        xml_txt = get_text(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
            {"db": "pmc", "id": num_id, "retmode": "xml"},
        )
        if xml_txt:
            (OUT_DIR / f"{pmcid}_fulltext.xml").write_text(xml_txt, encoding="utf-8")
            accessions = sorted(
                set(
                    re.findall(
                        r"\b(?:PRJ[EDN][A-Z]?\d+|SRP\d+|ERP\d+|DRP\d+|SRR\d+|ERR\d+|DRR\d+|SAM[END][A-Z]?\d+)\b",
                        xml_txt,
                    )
                )
            )
            supp_links = sorted(set(re.findall(r'xlink:href="([^"]+)"', xml_txt)))
            out["extracted_accessions"] = accessions
            out["xml_links"] = supp_links
            # Extract article title if missing
            m = re.search(r"<article-title>(.*?)</article-title>", xml_txt, re.S)
            if m and not out.get("title"):
                out["title"] = re.sub(r"<[^>]+>", "", m.group(1)).strip()
    return out


def search_ncbi_bioprojects(queries: list[str]) -> pd.DataFrame:
    seen_uids: dict[str, list[str]] = {}
    for q in queries:
        time.sleep(0.35)
        res = get_json(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
            {"db": "bioproject", "term": q, "retmax": 40, "retmode": "json"},
        )
        ids = (res or {}).get("esearchresult", {}).get("idlist", [])
        LOGGER.info("BioProject search '%s' -> %d hits", q, len(ids))
        for uid in ids:
            seen_uids.setdefault(uid, []).append(q)
    if not seen_uids:
        return pd.DataFrame()
    all_ids = list(seen_uids.keys())
    rows = []
    for start in range(0, len(all_ids), 50):
        batch = all_ids[start : start + 50]
        time.sleep(0.35)
        summary = get_json(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
            {"db": "bioproject", "id": ",".join(batch), "retmode": "json"},
        )
        result = (summary or {}).get("result", {})
        for uid in batch:
            info = result.get(uid, {})
            if not isinstance(info, dict):
                continue
            rows.append({
                "uid": uid,
                "accession": info.get("project_acc"),
                "title": info.get("project_title"),
                "organism": info.get("organism_name"),
                "data_type": info.get("project_data_type"),
                "matched_queries": "; ".join(seen_uids[uid]),
                "description": (info.get("project_description") or "")[:500],
            })
    return pd.DataFrame(rows)


def search_ncbi_pmc(queries: list[str]) -> pd.DataFrame:
    seen_pmc: dict[str, list[str]] = {}
    for q in queries:
        time.sleep(0.35)
        res = get_json(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
            {"db": "pmc", "term": q, "retmax": 25, "retmode": "json"},
        )
        ids = (res or {}).get("esearchresult", {}).get("idlist", [])
        LOGGER.info("PMC search '%s' -> %d hits", q, len(ids))
        for pid in ids:
            seen_pmc.setdefault(pid, []).append(q)
    if not seen_pmc:
        return pd.DataFrame()
    rows = []
    all_ids = list(seen_pmc.keys())
    for start in range(0, len(all_ids), 50):
        batch = all_ids[start : start + 50]
        time.sleep(0.35)
        summary = get_json(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
            {"db": "pmc", "id": ",".join(batch), "retmode": "json"},
        )
        result = (summary or {}).get("result", {})
        for pid in batch:
            info = result.get(pid, {})
            if not isinstance(info, dict):
                continue
            article_ids = {a.get("idtype"): a.get("value") for a in info.get("articleids", [])}
            rows.append({
                "pmcid": f"PMC{pid}",
                "doi": article_ids.get("doi"),
                "pmid": article_ids.get("pmid"),
                "pubdate": info.get("pubdate"),
                "title": info.get("title"),
                "journal": info.get("fulljournalname"),
                "matched_queries": "; ".join(seen_pmc[pid]),
            })
    return pd.DataFrame(rows)


def main() -> None:
    seed_bioprojects = ["PRJEB24037", "PRJNA574892"]
    seed_papers = ["10.3389/fpls.2023.1186162", "PMC6764247", "10.1016/j.dib.2022.108057"]

    paper_info = {}
    extra_bioprojects = set(seed_bioprojects)
    for sp in seed_papers:
        LOGGER.info("Inspecting paper %s", sp)
        info = inspect_pmc_or_doi(sp)
        paper_info[sp] = info
        for acc in info.get("extracted_accessions", []):
            if acc.startswith("PRJ"):
                extra_bioprojects.add(acc)
    (OUT_DIR / "seed_papers.json").write_text(json.dumps(paper_info, indent=2), encoding="utf-8")

    bp_summaries = {}
    for acc in sorted(extra_bioprojects):
        LOGGER.info("Inspecting BioProject %s", acc)
        bp_summaries[acc] = fetch_ncbi_bioproject_summary(acc)
        sra_df = fetch_ncbi_sra_runinfo(acc)
        if not sra_df.empty:
            sra_df.to_csv(OUT_DIR / f"{acc}_sra_runinfo.csv", index=False)
            bp_summaries[acc]["sra_run_count"] = len(sra_df)
            if "size_MB" in sra_df.columns:
                bp_summaries[acc]["sra_total_gb"] = round(pd.to_numeric(sra_df["size_MB"], errors="coerce").sum() / 1024.0, 3)
        else:
            bp_summaries[acc]["sra_run_count"] = 0

        ena_df = fetch_ena_filereport(acc)
        if not ena_df.empty:
            ena_df.to_csv(OUT_DIR / f"{acc}_ena_runs.tsv", sep="\t", index=False)
            bp_summaries[acc]["ena_run_count"] = len(ena_df)
        else:
            bp_summaries[acc]["ena_run_count"] = 0

        bs_df = fetch_ncbi_biosamples_for_bioproject(acc)
        if not bs_df.empty:
            bs_df.to_csv(OUT_DIR / f"{acc}_biosamples.csv", index=False)
            bp_summaries[acc]["biosample_count"] = len(bs_df)
            bp_summaries[acc]["biosample_columns"] = list(bs_df.columns)
        else:
            bp_summaries[acc]["biosample_count"] = 0

    (OUT_DIR / "seed_bioprojects.json").write_text(json.dumps(bp_summaries, indent=2), encoding="utf-8")

    sra_queries = [
        '"wheat rhizosphere" AND 16S AND India',
        '"rice rhizosphere" AND 16S AND Punjab',
        '"Indo-Gangetic" AND soil AND 16S',
        '"paddy soil" AND 16S AND India',
        'wheat AND rice AND soil AND microbiome AND India AND 16S',
        'Punjab AND soil AND 16S AND microbiome',
        'India AND soil AND 16S AND "organic carbon"',
    ]
    bp_hits = search_ncbi_bioprojects(sra_queries)
    bp_hits.to_csv(OUT_DIR / "ncbi_bioproject_search.csv", index=False)

    pmc_hits = search_ncbi_pmc(sra_queries[:5])
    pmc_hits.to_csv(OUT_DIR / "ncbi_pmc_search.csv", index=False)

    LOGGER.info("Discovery complete. Outputs saved to %s", OUT_DIR)


if __name__ == "__main__":
    main()
