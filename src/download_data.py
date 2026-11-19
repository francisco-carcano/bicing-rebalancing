"""Downloads the monthly Bicing files used by the project from Barcelona's open data portal.

Two datasets (CC BY 4.0, Ajuntament de Barcelona): station status every 5 minutes
(estat-estacions-bicing) and station information (informacio-estacions-bicing). Each month is
a 7z archive; src/build_dataset.py extracts it (needs a tar that reads 7z: Windows' built-in
tar.exe or bsdtar on macOS; on Linux, install p7zip or libarchive-tools).

Usage: python src/download_data.py            (January to October 2026, about 300 MB)
"""
from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
API = "https://opendata-ajuntament.barcelona.cat/data/api/3/action/package_show?id="
DATASETS = {"ESTACIONS": "estat-estacions-bicing", "INFORMACIO": "informacio-estacions-bicing"}
MONTHS = ["2026_01_Gener", "2026_02_Febrer", "2026_03_Marc", "2026_04_Abril", "2026_05_Maig", "2026_06_Juny",
          "2026_07_Juliol", "2026_08_Agost", "2026_09_Setembre", "2026_10_Octubre"]


def _get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request) as response:
        return response.read()


def resource_urls(dataset: str) -> dict[str, str]:
    """Name -> download URL for every file of an open data dataset."""
    package = json.loads(_get(API + dataset))["result"]
    return {r["name"]: r["url"] for r in package["resources"]}


def main(months: list[str]) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for kind, dataset in DATASETS.items():
        urls = resource_urls(dataset)
        for month in months:
            name = f"{month}_BicingNou_{kind}.7z"
            target = RAW_DIR / name
            if target.exists():
                continue
            if name not in urls:
                print(f"Not on the portal: {name}")
                continue
            print(f"Downloading {name}")
            target.write_bytes(_get(urls[name]))
    print(f"Done. Next: python src/build_dataset.py {' '.join(months)}")


if __name__ == "__main__":
    main(sys.argv[1:] or MONTHS)
