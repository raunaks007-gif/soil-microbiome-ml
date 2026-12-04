"""Fetch classic open-access Lauber 88soils (biocore/gneiss) and microeco 16S soil pH datasets from GitHub."""

from __future__ import annotations

from pathlib import Path
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXT_DIR = PROJECT_ROOT / "data_ext" / "external_16s"
HEADERS = {"User-Agent": "SoilIntelligenceResearch/2.0"}


def check_repo_tree(repo: str, kw: str) -> list[dict]:
    for branch in ("master", "main"):
        r = requests.get(f"https://api.github.com/repos/{repo}/git/trees/{branch}?recursive=1", headers=HEADERS, timeout=15)
        if r.status_code == 200:
            out = []
            for item in r.json().get("tree", []):
                p = item.get("path", "")
                if kw.lower() in p.lower() and item.get("type") == "blob":
                    out.append({"branch": branch, "path": p, "size": item.get("size", 0)})
            return out
    return []


def dl(url: str, dest: Path) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    r = requests.get(url, headers=HEADERS, timeout=25)
    if r.status_code == 200:
        dest.write_bytes(r.content)
        print(f"OK {dest.relative_to(PROJECT_ROOT)} ({len(r.content)/1024:.1f} KB)")
        return True
    print(f"FAIL {r.status_code}: {url}")
    return False


def main() -> None:
    print("1. Inspecting biocore/gneiss for 88soils...")
    g_files = check_repo_tree("biocore/gneiss", "88soils")
    for f in g_files:
        print(" ", f)
        if f["size"] < 15_000_000:
            raw_url = f"https://raw.githubusercontent.com/biocore/gneiss/{f['branch']}/{f['path']}"
            dl(raw_url, EXT_DIR / "github_88soils" / Path(f["path"]).name)

    print("\n2. Inspecting mecodev/microeco for data/*.rda...")
    m_files = check_repo_tree("mecodev/microeco", "data/")
    for f in m_files:
        if any(k in f["path"] for k in ("16S", "env_data")):
            print(" ", f)
            raw_url = f"https://raw.githubusercontent.com/mecodev/microeco/{f['branch']}/{f['path']}"
            dl(raw_url, EXT_DIR / "github_microeco" / Path(f["path"]).name)


if __name__ == "__main__":
    main()
