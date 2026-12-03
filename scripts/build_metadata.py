"""Phase 1: Build aligned data/processed/metadata.csv from verified XML tables, runinfo, and BioSamples."""

from __future__ import annotations

import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import PROJECT_ROOT, setup_logger

DISC_DIR = PROJECT_ROOT / "data" / "interim" / "discovery"
OUT_PATH = PROJECT_ROOT / "data" / "processed" / "metadata.csv"
LOGGER = setup_logger("build_metadata", PROJECT_ROOT / "logs" / "phase1_metadata.log")

COLUMNS = [
    "sample_id",
    "study_id",
    "bioproject",
    "run_accession",
    "country",
    "state",
    "crop",
    "rhizosphere_or_bulk",
    "sampling_stage",
    "latitude",
    "longitude",
    "SOC",
    "N",
    "P",
    "K",
    "pH",
    "EC",
    "rainfall_mm",
    "temp_c",
    "yield",
    "soil_health_class",
    "label_source",
    "notes",
]


def parse_lat_lon(val: Any) -> tuple[float | None, float | None]:
    if pd.isna(val):
        return None, None
    s = str(val).strip()
    m = re.search(r"([0-9.]+)\s*([NS])\s+([0-9.]+)\s*([EW])", s, flags=re.I)
    if not m:
        return None, None
    lat = float(m.group(1)) * (-1 if m.group(2).upper() == "S" else 1)
    lon = float(m.group(3)) * (-1 if m.group(4).upper() == "W" else 1)
    return lat, lon


def parse_mean_pm(val: str) -> float | None:
    s = str(val).strip().replace("−", "-")
    m = re.match(r"([0-9.]+)", s)
    return float(m.group(1)) if m else None


def clean_xml_text(el: ET.Element | None) -> str:
    if el is None:
        return ""
    return " ".join("".join(el.itertext()).split())


def build_prjna887236() -> list[dict[str, Any]]:
    """Kumar et al. 2023 (PMC10226189): 20 wheat rhizosphere sites in Upper IGP, UP."""
    xml_path = DISC_DIR / "PMC10226189_fulltext.xml"
    root = ET.fromstring(xml_path.read_text(encoding="utf-8"))
    coords = {}
    chem = {}
    for tw in root.findall(".//table-wrap"):
        tid = tw.attrib.get("id", "")
        rows = [[clean_xml_text(td) for td in tr] for tr in tw.findall(".//tr")]
        if tid == "T1":
            for r in rows[1:]:
                if len(r) >= 2 and r[0].startswith("S"):
                    coords[r[0]] = parse_lat_lon(r[1].replace(",", ""))
        elif tid == "T2":
            for r in rows[1:]:
                if len(r) >= 14 and r[0].startswith("S"):
                    chem[r[0]] = {
                        "EC": parse_mean_pm(r[1]),  # uS/cm -> convert to dS/m by /1000
                        "pH": parse_mean_pm(r[2]),
                        "N": parse_mean_pm(r[4]),   # Available N (mg/kg)
                        "K": parse_mean_pm(r[6]),   # Available K (mg/kg)
                        "P": parse_mean_pm(r[9]),   # Available P (mg/kg)
                        "SOC": parse_mean_pm(r[13]),  # Organic carbon (%)
                    }
    runs = pd.read_csv(DISC_DIR / "PRJNA887236_sra_runinfo.csv")
    out = []
    for _, r in runs.iterrows():
        sid = str(r["LibraryName"]).strip()
        lat, lon = coords.get(sid, (None, None))
        ch = chem.get(sid, {})
        ec_dsm = round(ch["EC"] / 1000.0, 4) if ch.get("EC") is not None else None
        out.append({
            "sample_id": f"PRJNA887236_{r['Run']}",
            "study_id": "PRJNA887236",
            "bioproject": "PRJNA887236",
            "run_accession": r["Run"],
            "country": "India",
            "state": "Uttar Pradesh",
            "crop": "wheat",
            "rhizosphere_or_bulk": "rhizosphere",
            "sampling_stage": "45-50d seedling",
            "latitude": lat,
            "longitude": lon,
            "SOC": ch.get("SOC"),
            "N": ch.get("N"),
            "P": ch.get("P"),
            "K": ch.get("K"),
            "pH": ch.get("pH"),
            "EC": ec_dsm,
            "rainfall_mm": None,
            "temp_c": None,
            "yield": None,
            "soil_health_class": None,
            "label_source": "PMC10226189 Table 1 & Table 2 (per-sample)",
            "notes": f"Site {sid} ({r['SampleName']}); EC converted from uS/cm to dS/m",
        })
    return out


def build_prjna914075() -> list[dict[str, Any]]:
    """Kumar et al. 2023 (PMC10356824): 35 samples in Eastern IGP, Patna, Bihar."""
    xml_path = DISC_DIR / "PMC10356824_ncbi.xml"
    root = ET.fromstring(xml_path.read_text(encoding="utf-8"))
    chem = {}
    for tw in root.findall(".//table-wrap"):
        if tw.attrib.get("id") == "tab2":
            for tr in tw.findall(".//tr")[1:]:
                cells = [clean_xml_text(td) for td in tr]
                if len(cells) >= 7 and cells[0].startswith("sc"):
                    chem[cells[0]] = {
                        "pH": parse_mean_pm(cells[1]),
                        "EC": parse_mean_pm(cells[2]),
                        "SOC": round(parse_mean_pm(cells[3]) / 10.0, 4),  # g/kg -> %
                        "N": parse_mean_pm(cells[4]),  # kg/ha
                        "P": parse_mean_pm(cells[5]),  # kg/ha
                        "K": parse_mean_pm(cells[6]),  # kg/ha
                    }
    # Explicit mapping from PMC10356824 Data_Sheet_1 Supplementary Figure 1
    letter_to_sc = {
        "A": "scI", "B": "scII", "C": "scIII", "D": "scIV",
        "E": "scV", "F": "scVI", "G": "scVII",
    }
    runs = pd.read_csv(DISC_DIR / "PRJNA914075_sra_runinfo.csv")
    out = []
    for _, r in runs.iterrows():
        lib = str(r["LibraryName"]).strip()
        sc = letter_to_sc[lib[0]]
        ch = chem[sc]
        out.append({
            "sample_id": f"PRJNA914075_{r['Run']}",
            "study_id": "PRJNA914075",
            "bioproject": "PRJNA914075",
            "run_accession": r["Run"],
            "country": "India",
            "state": "Bihar",
            "crop": "rice-wheat-greengram",
            "rhizosphere_or_bulk": "bulk",
            "sampling_stage": "post-wheat/CA long-term",
            "latitude": 25.61,
            "longitude": 85.15,
            "SOC": ch["SOC"],
            "N": ch["N"],
            "P": ch["P"],
            "K": ch["K"],
            "pH": ch["pH"],
            "EC": ch["EC"],
            "rainfall_mm": None,
            "temp_c": None,
            "yield": None,
            "soil_health_class": None,
            "label_source": f"PMC10356824 Table 2 ({sc} scenario mean) + Data_Sheet_1 Fig S1 ({lib})",
            "notes": f"Scenario {sc} ({lib}); SOC converted from g/kg to %; scenario-level mean assigned to replicate",
        })
    return out


def build_prjna665712() -> list[dict[str, Any]]:
    """Hinsu et al. 2021 (PMC8408145): 90 16S amplicon runs with per-sample BioSample pH."""
    runs = pd.read_csv(DISC_DIR / "PRJNA665712_sra_runinfo.csv")
    bs = pd.read_csv(DISC_DIR / "PRJNA665712_biosamples.csv")
    m = runs[runs["LibraryStrategy"] == "AMPLICON"].merge(
        bs, left_on="BioSample", right_on="biosample_accession", how="inner"
    )
    m["ph_num"] = pd.to_numeric(m["ph"], errors="coerce")
    m = m[m["ph_num"].notna()].copy()
    out = []
    for _, r in m.iterrows():
        lat, lon = parse_lat_lon(r.get("lat_lon"))
        title = str(r.get("title", ""))
        rhizo = "rhizosphere" if "rhizosphere" in title.lower() else "bulk"
        out.append({
            "sample_id": f"PRJNA665712_{r['Run']}",
            "study_id": "PRJNA665712",
            "bioproject": "PRJNA665712",
            "run_accession": r["Run"],
            "country": "India",
            "state": "Gujarat",
            "crop": "peanut",
            "rhizosphere_or_bulk": rhizo,
            "sampling_stage": title,
            "latitude": lat,
            "longitude": lon,
            "SOC": None,
            "N": None,
            "P": None,
            "K": None,
            "pH": float(r["ph_num"]),
            "EC": None,
            "rainfall_mm": None,
            "temp_c": None,
            "yield": None,
            "soil_health_class": None,
            "label_source": f"NCBI BioSample {r['BioSample']} (PMC8408145)",
            "notes": f"Sample {r['SampleName']} ({title})",
        })
    return out


def build_prjna851912() -> list[dict[str, Any]]:
    """PMC11079051 (2024): 75 culture-independent peanut rhizosphere 16S runs with BioSample pH."""
    runs = pd.read_csv(DISC_DIR / "PRJNA851912_sra_runinfo.csv")
    bs = pd.read_csv(DISC_DIR / "PRJNA851912_biosamples.csv")
    m = runs[runs["LibraryStrategy"] == "AMPLICON"].merge(
        bs, left_on="BioSample", right_on="biosample_accession", how="inner"
    )
    m["ph_num"] = pd.to_numeric(m["ph"], errors="coerce")
    m = m[m["ph_num"].notna() & m["title"].astype(str).str.contains("Rhizosphere soil sample", case=False, na=False)].copy()
    out = []
    for _, r in m.iterrows():
        lat, lon = parse_lat_lon(r.get("lat_lon"))
        out.append({
            "sample_id": f"PRJNA851912_{r['Run']}",
            "study_id": "PRJNA851912",
            "bioproject": "PRJNA851912",
            "run_accession": r["Run"],
            "country": "India",
            "state": "Gujarat",
            "crop": "peanut",
            "rhizosphere_or_bulk": "rhizosphere",
            "sampling_stage": "vegetative/podding",
            "latitude": lat,
            "longitude": lon,
            "SOC": None,
            "N": None,
            "P": None,
            "K": None,
            "pH": float(r["ph_num"]),
            "EC": None,
            "rainfall_mm": None,
            "temp_c": None,
            "yield": None,
            "soil_health_class": None,
            "label_source": f"NCBI BioSample {r['BioSample']} (PMC11079051)",
            "notes": f"Farm sample {r['SampleName']} ({r['geo_loc_name']})",
        })
    return out


def build_prjna1126111() -> list[dict[str, Any]]:
    """ICAR-IISS Bhopal: 48 agricultural soil 16S runs with BioSample pH."""
    runs = pd.read_csv(DISC_DIR / "PRJNA1126111_sra_runinfo.csv")
    bs = pd.read_csv(DISC_DIR / "PRJNA1126111_biosamples.csv")
    m = runs[runs["LibraryStrategy"] == "AMPLICON"].merge(
        bs, left_on="BioSample", right_on="biosample_accession", how="inner"
    )
    m["ph_num"] = pd.to_numeric(m["ph"], errors="coerce")
    m = m[m["ph_num"].notna()].copy()
    out = []
    for _, r in m.iterrows():
        lat, lon = parse_lat_lon(r.get("lat_lon"))
        out.append({
            "sample_id": f"PRJNA1126111_{r['Run']}",
            "study_id": "PRJNA1126111",
            "bioproject": "PRJNA1126111",
            "run_accession": r["Run"],
            "country": "India",
            "state": "Madhya Pradesh",
            "crop": str(r.get("crop", "chickpea/agricultural")).lower(),
            "rhizosphere_or_bulk": "bulk",
            "sampling_stage": str(r.get("collection_date", "")),
            "latitude": lat,
            "longitude": lon,
            "SOC": None,
            "N": None,
            "P": None,
            "K": None,
            "pH": float(r["ph_num"]),
            "EC": None,
            "rainfall_mm": None,
            "temp_c": None,
            "yield": None,
            "soil_health_class": None,
            "label_source": f"NCBI BioSample {r['BioSample']} (PRJNA1126111)",
            "notes": f"Sample {r.get('sample_code', r['SampleName'])}, treatment={r.get('treatment', '')}",
        })
    return out


def main() -> None:
    rows = []
    rows.extend(build_prjna887236())
    rows.extend(build_prjna914075())
    rows.extend(build_prjna665712())
    rows.extend(build_prjna851912())
    rows.extend(build_prjna1126111())
    df = pd.DataFrame(rows, columns=COLUMNS)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    LOGGER.info("Built metadata.csv with %d samples across %d studies", len(df), df["study_id"].nunique())
    print(df.groupby("study_id")[["pH", "SOC", "latitude", "longitude"]].count())


if __name__ == "__main__":
    main()
