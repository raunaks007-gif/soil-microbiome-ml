"""Fetch compact tabular agricultural & global dryland soil 16S + pH archives."""

from __future__ import annotations

from pathlib import Path
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXT_DIR = PROJECT_ROOT / "data_ext" / "external_16s"
HEADERS = {"User-Agent": "SoilIntelligenceResearch/2.0"}


def dl(url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 100:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    r = requests.get(url, headers=HEADERS, stream=True, timeout=30)
    if r.status_code != 200:
        print(f"FAIL {r.status_code}: {url}")
        return False
    with open(dest, "wb") as f:
        for chunk in r.iter_content(65536):
            if chunk:
                f.write(chunk)
    print(f"OK {dest.relative_to(PROJECT_ROOT)} ({dest.stat().st_size/1e6:.2f} MB)")
    return True


def main() -> None:
    targets = [
        (
            "https://zenodo.org/api/records/10630767/files/V3V4%20ASVs%20counts.tsv/content",
            EXT_DIR / "zenodo_10630767_amelioration" / "V3V4_ASVs_counts.tsv",
        ),
        (
            "https://zenodo.org/api/records/10630767/files/V3V4%20ASVs%20taxonomy.tsv/content",
            EXT_DIR / "zenodo_10630767_amelioration" / "V3V4_ASVs_taxonomy.tsv",
        ),
        (
            "https://zenodo.org/api/records/10630767/files/metadata.txt/content",
            EXT_DIR / "zenodo_10630767_amelioration" / "metadata.txt",
        ),
        (
            "https://ndownloader.figshare.com/files/34549613",
            EXT_DIR / "figshare_19447088_drylands" / "Data_Pescador_2022_PhiTra_B.xlsx",
        ),
        (
            "https://ndownloader.figshare.com/files/65611002",
            EXT_DIR / "figshare_32693388_farmland" / "nw_china_farmland.zip",
        ),
        (
            "https://ndownloader.figshare.com/files/69637932",
            EXT_DIR / "figshare_34065642_salvadora" / "sm5463.txt",
        ),
        (
            "https://ndownloader.figshare.com/files/69637935",
            EXT_DIR / "figshare_34065642_salvadora" / "sm5462.xlsx",
        ),
        (
            "https://ndownloader.figshare.com/files/69637938",
            EXT_DIR / "figshare_34065642_salvadora" / "sm5464.txt",
        ),
        (
            "https://ndownloader.figshare.com/files/69637941",
            EXT_DIR / "figshare_34065642_salvadora" / "sm5465.xlsx",
        ),
    ]
    for u, d in targets:
        try:
            dl(u, d)
        except Exception as exc:
            print(f"ERR {d.name}: {exc}")


if __name__ == "__main__":
    main()
