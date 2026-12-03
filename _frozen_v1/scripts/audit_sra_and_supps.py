"""Audit SRA runinfo, BioSample attributes, and PMC supplementary links for candidate studies."""

from __future__ import annotations

import json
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
LOGGER = setup_logger("audit_sra_supps", PROJECT_ROOT / "logs" / "phase1_audit.log")
HEADERS = {"User-Agent": "SoilMicrobiomeIGP/1.0"}


def get_text(url: str, params: dict[str, Any] | None = None) -> str | None:
    for attempt in range(3):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=25)
            if r.status_code == 200:
                return r.text
        except Exception:
            pass
        time.sleep(0.8 * (attempt + 1))
    return None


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


def fetch_runs_and_biosamples(acc: str) -> dict[str, Any]:
    run_file = OUT_DIR / f"{acc}_sra_runinfo.csv"
    if not run_file.exists():
        time.sleep(0.35)
        es = get_json(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
            {"db": "sra", "term": f"{acc}[BioProject]", "retmax": 500, "retmode": "json"},
        )
        ids = (es or {}).get("esearchresult", {}).get("idlist", [])
        if ids:
            time.sleep(0.35)
            txt = get_text(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
                {"db": "sra", "id": ",".join(ids[:250]), "rettype": "runinfo", "retmode": "text"},
            )
            if txt and "," in txt:
                run_file.write_text(txt, encoding="utf-8")

    if not run_file.exists():
        return {"bioproject": acc, "n_runs": 0}

    df = pd.read_csv(run_file)
    bs_accs = [str(x) for x in df["BioSample"].dropna().unique().tolist() if str(x).startswith("SAM")]
    bs_file = OUT_DIR / f"{acc}_biosamples.csv"
    bs_cols: list[str] = []
    if bs_accs and not bs_file.exists():
        rows = []
        for start in range(0, len(bs_accs), 50):
            batch = bs_accs[start : start + 50]
            time.sleep(0.35)
            xml_txt = get_text(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
                {"db": "biosample", "id": ",".join(batch), "retmode": "xml"},
            )
            if not xml_txt:
                continue
            try:
                root = ET.fromstring(xml_txt)
            except ET.ParseError:
                continue
            for bs in root.findall(".//BioSample"):
                row: dict[str, Any] = {
                    "biosample_accession": bs.attrib.get("accession"),
                    "title": bs.findtext("./Description/Title"),
                }
                for attr in bs.findall("./Attributes/Attribute"):
                    k = attr.attrib.get("harmonized_name") or attr.attrib.get("attribute_name") or "attr"
                    row[k] = attr.text
                rows.append(row)
        if rows:
            bs_df = pd.DataFrame(rows)
            bs_df.to_csv(bs_file, index=False)
            bs_cols = list(bs_df.columns)
    elif bs_file.exists():
        bs_cols = list(pd.read_csv(bs_file).columns)

    return {
        "bioproject": acc,
        "n_runs": len(df),
        "n_unique_biosamples": len(bs_accs),
        "size_MB": float(df["size_MB"].sum()) if "size_MB" in df else 0.0,
        "platform": str(df["Platform"].iloc[0]) if len(df) and "Platform" in df else "",
        "layout": str(df["LibraryLayout"].iloc[0]) if len(df) and "LibraryLayout" in df else "",
        "center": str(df["CenterName"].iloc[0]) if len(df) and "CenterName" in df else "",
        "sample_names_preview": df["SampleName"].astype(str).head(6).tolist() if "SampleName" in df else [],
        "biosample_cols": bs_cols,
    }


def main() -> None:
    bioprojects = [
        "PRJNA887236",
        "PRJNA914075",
        "PRJNA563825",
        "PRJNA794312",
        "PRJNA790010",
        "PRJNA719998",
        "PRJNA1171966",
        "PRJNA1209648",
        "PRJEB84354",
        "PRJNA1012368",
        "PRJNA544901",
        "PRJNA851912",
        "PRJNA1345035",
        "PRJNA574892",
        "PRJNA544498",
    ]
    out = []
    for bp in bioprojects:
        LOGGER.info("Auditing %s", bp)
        out.append(fetch_runs_and_biosamples(bp))
    (OUT_DIR / "detailed_bioproject_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    LOGGER.info("Wrote detailed_bioproject_audit.json")


if __name__ == "__main__":
    main()
