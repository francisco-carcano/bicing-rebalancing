"""Writes docs/demo_data.json, the aggregated results the interactive map shows.

Usage: python src/export_demo_data.py   (after src/routing.py 5 and src/routing.py 0)
"""
from __future__ import annotations

import json

import pandas as pd

import mornings as mo

DEMO_PATH = mo.ROOT / "docs" / "demo_data.json"
SHIFTS = {"two_hours": "routing.json", "whole_night": "routing_whole_night.json"}


def clean_name(name: str) -> str:
    """Station names arrive as UTF-8 read as Windows-1252 ("NÃ€POLS"); undo it where possible."""
    try:
        name = name.encode("cp1252").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        pass
    return " ".join(name.split())


def rounded(values: list[float]) -> list[float]:
    return [round(v, 1) for v in values]


def shift_data(raw: dict) -> dict:
    return {"nights": raw["nights"], "example_day": raw["example_day"],
            "km": {k: round(v, 1) for k, v in raw["km"].items()},
            "curve": [{k: round(v, 1) for k, v in row.items()} for row in raw["curve"]],
            "unserved": {k: rounded(v) for k, v in raw["unserved"].items()},
            "unserved_by_vans": {k: rounded(v) for k, v in raw["unserved_by_vans"].items()}, "trips": raw["trips"]}


def main() -> None:
    raw = {k: json.loads((mo.PROCESSED_DIR / f).read_text(encoding="utf-8")) for k, f in SHIFTS.items()}
    ids = raw["two_hours"]["ids"]
    assert all(r["ids"] == ids for r in raw.values())
    st = pd.read_csv(mo.PROCESSED_DIR / "stations.csv", index_col="station_id").loc[ids]
    data = {"stations": [[clean_name(str(n)), round(a, 5), round(o, 5), int(h)]
                         for n, a, o, h in zip(st["name"], st["lat"], st["lon"], st["altitude"])],
            "shifts": {k: shift_data(r) for k, r in raw.items()}}
    DEMO_PATH.parent.mkdir(exist_ok=True)
    DEMO_PATH.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {DEMO_PATH} ({DEMO_PATH.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
