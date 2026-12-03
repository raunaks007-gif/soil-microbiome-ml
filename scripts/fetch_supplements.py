"""Download and inspect key supplementary files and search CrossRef/EuropePMC for BioProject papers."""

from __future__ import annotations

import json
import re
import sys
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import PROJECT_ROOT, setup_logger

SUPP_DIR = PROJECT_ROOT / "data" / "interim" / "discovery" / "supplements"
SUPP_DIR.mkdir(parents=True, exist_ok=True)
LOGGER = setup_logger("fetch_supps", PROJECT_ROOT / "logs" / "phase1_fetch_supps.log")
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; SoilMicrobiomeIGP/1.0)"}


def download_file(url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    try:
        r = requests.get(url, headers=HEADERS, timeout=30, allow_redirects=True)
        if r.status_code == 200 and len(r.content) > 100:
            dest.write_bytes(r.content)
            LOGGER.info("Downloaded %s (%d bytes)", dest.name, len(r.content))
            return True
        LOGGER.warning("HTTP %s (%d bytes) for %s", r.status_code, len(r.content), url)
    except Exception as exc:
        LOGGER.warning("Failed %s: %s", url, exc)
    return False


def read_docx_text(path: Path) -> str:
    try:
        with zipfile.ZipFile(path) as z:
            xml_content = z.read("word/document.xml")
        root = ET.fromstring(xml_content)
        lines = []
        for tbl in root.findall(".//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}tbl"):
            for tr in tbl.findall(".//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}tr"):
                cells = [
                    "".join(tc.itertext()).strip()
                    for tc in tr.findall(".//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}tc")
                ]
                lines.append(" | ".join(cells))
            lines.append("---END TABLE---")
        paragraphs = [
            "".join(p.itertext()).strip()
            for p in root.findall(".//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}p")
        ]
        return "\n".join([p for p in paragraphs if p][:80]) + "\n=== TABLES ===\n" + "\n".join(lines[:120])
    except Exception as exc:
        return f"DOCX parse error: {exc}"


def main() -> None:
    targets = [
        # Figshare direct URLs for Frontiers papers or PMC bin URLs
        ("PMC10226189_Table_1.docx", "https://pmc.ncbi.nlm.nih.gov/articles/instance/10226189/bin/Table_1.docx"),
        ("PMC10226189_Table_2.docx", "https://pmc.ncbi.nlm.nih.gov/articles/instance/10226189/bin/Table_2.docx"),
        ("PMC10356824_Data_Sheet_1.doc", "https://pmc.ncbi.nlm.nih.gov/articles/instance/10356824/bin/Data_Sheet_1.doc"),
        ("PMC7283456_Data_Sheet_1.pdf", "https://pmc.ncbi.nlm.nih.gov/articles/instance/7283456/bin/Data_Sheet_1.PDF"),
        ("PMC11079051_MOESM1.docx", "https://pmc.ncbi.nlm.nih.gov/articles/instance/11079051/bin/41598_2024_61343_MOESM1_ESM.docx"),
        ("PMC9702084_Data_Sheet_1.xlsx", "https://pmc.ncbi.nlm.nih.gov/articles/instance/9702084/bin/Data_Sheet_1.XLSX"),
        ("PMC9702084_Data_Sheet_2.xlsx", "https://pmc.ncbi.nlm.nih.gov/articles/instance/9702084/bin/Data_Sheet_2.XLSX"),
        ("PMC9702084_Data_Sheet_3.docx", "https://pmc.ncbi.nlm.nih.gov/articles/instance/9702084/bin/Data_Sheet_3.DOCX"),
        ("PMC6764247_Data_Sheet_1.pdf", "https://pmc.ncbi.nlm.nih.gov/articles/instance/6764247/bin/Data_Sheet_1.pdf"),
    ]
    for fname, url in targets:
        dest = SUPP_DIR / fname
        ok = download_file(url, dest)
        if ok and fname.lower().endswith(".docx"):
            txt = read_docx_text(dest)
            (SUPP_DIR / f"{fname}.txt").write_text(txt, encoding="utf-8")
        elif ok and fname.lower().endswith(".xlsx"):
            try:
                xl = pd.ExcelFile(dest)
                summary = {s: xl.parse(s).head(15).to_dict(orient="records") for s in xl.sheet_names}
                (SUPP_DIR / f"{fname}.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
            except Exception as exc:
                LOGGER.warning("XLSX parse error %s: %s", fname, exc)

    # Search CrossRef for PRJNA1012368, PRJNA1209648, PRJEB84354, PRJEB88143, and Rice-Barley Karnal
    cr_queries = [
        "Conservation Practices in Rice-Barley Cropping System on Soil Nutrients Bacterial Community Structure",
        "PRJNA1209648",
        "PRJEB84354",
        "PRJNA1012368",
        "16S rRNA Natural Farming System wheat Sardarkrushinagar",
    ]
    cr_out = {}
    for q in cr_queries:
        try:
            r = requests.get("https://api.crossref.org/works", params={"query": q, "rows": 3}, timeout=20)
            if r.status_code == 200:
                items = r.json().get("message", {}).get("items", [])
                cr_out[q] = [{"doi": it.get("DOI"), "title": it.get("title"), "year": it.get("issued")} for it in items]
        except Exception:
            pass
    (SUPP_DIR / "crossref_lookup.json").write_text(json.dumps(cr_out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
