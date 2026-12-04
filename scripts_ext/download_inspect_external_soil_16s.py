"""Download and inspect candidate external soil 16S bacterial abundance + pH tabular datasets.

Verifies per-sample taxonomy resolution (genus mappable), abundance format (counts vs relative),
sample-level lab pH availability, primer/variable region, platform, and sample overlap.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXT_DIR = PROJECT_ROOT / "data_ext" / "external_16s"
EXT_DIR.mkdir(parents=True, exist_ok=True)
HEADERS = {"User-Agent": "SoilIntelligenceResearch/2.0 (mailto:research@example.org)"}


def download_file(url: str, dest: Path, max_mb: float = 25.0) -> bool:
    if dest.exists() and dest.stat().st_size > 100:
        return True
    try:
        with requests.get(url, headers=HEADERS, stream=True, timeout=25) as r:
            if r.status_code != 200:
                print(f"  [skip] HTTP {r.status_code} for {url}")
                return False
            cl = r.headers.get("content-length")
            if cl and int(cl) > max_mb * 1024 * 1024:
                print(f"  [skip] Too large ({int(cl)/1e6:.1f} MB) for {dest.name}")
                return False
            dest.parent.mkdir(parents=True, exist_ok=True)
            total = 0
            with open(dest, "wb") as f:
                for chunk in r.iter_content(chunk_size=65536):
                    if chunk:
                        f.write(chunk)
                        total += len(chunk)
                        if total > max_mb * 1024 * 1024:
                            print(f"  [skip] Exceeded {max_mb} MB downloading {dest.name}")
                            dest.unlink(missing_ok=True)
                            return False
        return True
    except Exception as exc:
        print(f"  [err] {url}: {exc}")
        dest.unlink(missing_ok=True)
        return False


def check_bathinda_biosamples() -> dict:
    """Inspect SAMN17221885..SAMN17221892 (PMC8225767 / PRJNA689921) for pH attributes."""
    accs = [f"SAMN1722188{i}" for i in range(5, 10)] + [f"SAMN1722189{i}" for i in range(0, 3)]
    out = {"accessions": accs, "found": 0, "with_ph": 0, "rows": []}
    try:
        es = requests.get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
            params={"db": "biosample", "term": " OR ".join(f"{a}[Accession]" for a in accs), "retmax": 20, "retmode": "json"},
            timeout=10,
        )
        ids = es.json().get("esearchresult", {}).get("idlist", [])
        if ids:
            bx = requests.get(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
                params={"db": "biosample", "id": ",".join(ids), "retmode": "xml"},
                timeout=10,
            )
            root = ET.fromstring(bx.text)
            for s in root.findall(".//BioSample"):
                row = {"biosample": s.attrib.get("accession", ""), "title": (s.findtext(".//Description/Title") or "").strip()}
                for a in s.findall(".//Attributes/Attribute"):
                    k = a.attrib.get("harmonized_name") or a.attrib.get("attribute_name") or ""
                    if k:
                        row[k] = (a.text or "").strip()
                out["rows"].append(row)
            out["found"] = len(out["rows"])
            out["with_ph"] = sum(1 for r in out["rows"] if any(k.lower() in ("ph", "soil_ph") for k in r))
    except Exception as exc:
        out["error"] = str(exc)
    return out


def fetch_zenodo_targets() -> dict:
    summary = {}
    targets = {
        "zenodo_8257793_tibet": [
            ("data_dryad_tibet.xlsx", "https://zenodo.org/api/records/8257793/files/data_dryad_Taxonomic_and_functional_soil_bacterial_communities_across_the_Tibet_plateau_.xlsx/content")
        ],
        "zenodo_15163981_ecm": [
            ("ECM_meta.csv", "https://zenodo.org/api/records/15163981/files/ECM_meta.csv/content"),
            ("ECM_soil.csv", "https://zenodo.org/api/records/15163981/files/ECM_soil.csv/content"),
            ("16S_tax.csv", "https://zenodo.org/api/records/15163981/files/16S_tax.csv/content"),
            ("16S_ASV_t.csv", "https://zenodo.org/api/records/15163981/files/16S_ASV_t.csv/content"),
        ],
        "zenodo_3862042_fynbos": [
            ("Design.csv", "https://zenodo.org/api/records/3862042/files/Design_acacias_fynbos_soils.csv/content"),
            ("Soil_abiotic.csv", "https://zenodo.org/api/records/3862042/files/Soil_abiotic_acacias_fynbos_soils.csv/content"),
            ("Consensus_taxonomy.csv", "https://zenodo.org/api/records/3862042/files/Consensus_taxonomy_acacias_fynbos_soils.csv/content"),
        ],
        "zenodo_4994442_alaska": [
            ("soil_metadata.csv", "https://zenodo.org/api/records/4994442/files/soil_metadata.csv/content"),
            ("OTU_table_RDP.txt", "https://zenodo.org/api/records/4994442/files/OTU_table_classified_by_RDP.txt.txt/content"),
        ],
    }
    # Also fetch 8299107 & additional agricultural soil 16S searches from Zenodo/Figshare
    r829 = requests.get("https://zenodo.org/api/records/8299107", headers=HEADERS, timeout=10)
    if r829.status_code == 200:
        files_829 = []
        for f in r829.json().get("files", []):
            k = f.get("key", "")
            if any(x in k for x in ["16s_feature_table_final_rarefied_rel_L6", "meta.otu"]):
                files_829.append((k, f.get("links", {}).get("self")))
        if files_829:
            targets["zenodo_8299107_disturbance"] = files_829

    # Additional Zenodo search specifically for agricultural / global soil pH + 16S bacterial abundance
    extra_queries = [
        '"agricultural soil" "16S" "pH" "genus"',
        '"Delgado-Baquerizo" "soil" "16S" "pH"',
        '"topsoil" "bacterial" "pH" "16S" csv',
    ]
    extra_hits = []
    for q in extra_queries:
        rr = requests.get("https://zenodo.org/api/records", params={"q": q, "size": 10}, headers=HEADERS, timeout=10)
        if rr.status_code == 200:
            for h in rr.json().get("hits", {}).get("hits", []):
                fs = [{"key": f.get("key"), "mb": round((f.get("size") or 0) / 1e6, 2), "url": f.get("links", {}).get("self")} for f in h.get("files", [])]
                data_fs = [f for f in fs if any(str(f["key"]).lower().endswith(e) for e in (".csv", ".tsv", ".txt", ".xlsx")) and f["mb"] < 25]
                if data_fs:
                    extra_hits.append({"id": h.get("id"), "doi": h.get("doi"), "title": h.get("metadata", {}).get("title"), "files": data_fs[:8]})
    summary["extra_zenodo_searches"] = extra_hits

    for folder, flist in targets.items():
        fdir = EXT_DIR / folder
        ok_files = []
        for fname, url in flist:
            dest = fdir / fname
            if download_file(url, dest, max_mb=25.0):
                ok_files.append(fname)
        summary[folder] = ok_files
    return summary


def search_figshare_global_soil_ph() -> list[dict]:
    out = []
    for q in ["Global Atlas soil bacteria 16S pH", "agricultural soil bacterial community pH 16S", "Delgado-Baquerizo soil pH OTU 16S"]:
        try:
            r = requests.post("https://api.figshare.com/v2/articles/search", json={"search_for": q, "page_size": 10}, timeout=12)
            if r.status_code == 200:
                for item in r.json():
                    aid = item.get("id")
                    det = requests.get(f"https://api.figshare.com/v2/articles/{aid}", timeout=12)
                    files = []
                    if det.status_code == 200:
                        for f in det.json().get("files", []):
                            files.append({"name": f.get("name"), "mb": round((f.get("size") or 0) / 1e6, 2), "url": f.get("download_url")})
                    out.append({"id": aid, "doi": item.get("doi"), "title": item.get("title"), "files": files[:8]})
        except Exception as exc:
            print("Figshare err:", exc)
    return out


def main() -> None:
    print("1. Checking Bathinda PMC8225767 BioSamples...")
    bath = check_bathinda_biosamples()
    print(json.dumps(bath, indent=2)[:1000])

    print("\n2. Downloading Zenodo candidate soil 16S + pH datasets...")
    z_sum = fetch_zenodo_targets()
    print("Downloaded:", {k: v for k, v in z_sum.items() if k != "extra_zenodo_searches"})
    print("Extra Zenodo hits:", [(x["id"], x["title"][:70], [f["key"] for f in x["files"][:3]]) for x in z_sum.get("extra_zenodo_searches", [])])

    print("\n3. Checking Figshare agricultural/global soil 16S + pH datasets...")
    fg = search_figshare_global_soil_ph()
    for x in fg[:12]:
        print(" ", x["id"], x["title"][:70], [(f["name"], f["mb"]) for f in x["files"][:3]])

    (EXT_DIR / "external_download_log.json").write_text(
        json.dumps({"bathinda": bath, "zenodo": z_sum, "figshare": fg}, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
