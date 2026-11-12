"""First look at one month of Bicing data: coverage, daily pattern, empty/full stations, truck moves.

Reproduces the figures in the project notes. Usage:
    python src/explore_month.py 2026_10_Octubre
(expects data/raw/<month>_BicingNou_ESTACIONS.csv and ..._INFORMACIO.csv, extracted from the 7z files)
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
TZ = "Europe/Madrid"
TRUCK_JUMP = 8  # a change of 8+ bikes in one 5-minute step is a truck, not riders
STATUS_COLS = ["station_id", "num_bikes_available", "num_bikes_available_types.mechanical",
               "num_bikes_available_types.ebike", "num_docks_available", "status", "last_updated"]
INFO_COLS = ["station_id", "lat", "lon", "altitude", "cross_street", "capacity", "last_updated"]
# District names arrive with broken accents in the source, so they are keyed by their number.
DISTRICTS = {1: "Ciutat Vella", 2: "Eixample", 3: "Sants-Montjuïc", 4: "Les Corts", 5: "Sarrià-Sant Gervasi",
             6: "Gràcia", 7: "Horta-Guinardó", 8: "Nou Barris", 9: "Sant Andreu", 10: "Sant Martí"}


def load_status(month: str) -> pd.DataFrame:
    s = pd.read_csv(RAW_DIR / f"{month}_BicingNou_ESTACIONS.csv", usecols=STATUS_COLS)
    s = s.rename(columns={"num_bikes_available": "bikes", "num_bikes_available_types.mechanical": "mechanical",
                          "num_bikes_available_types.ebike": "ebike", "num_docks_available": "docks"})
    s["time"] = pd.to_datetime(s.pop("last_updated"), unit="s", utc=True).dt.tz_convert(TZ)
    return s


def load_stations(month: str) -> pd.DataFrame:
    """Latest record per station: location, altitude, district and capacity."""
    info = pd.read_csv(RAW_DIR / f"{month}_BicingNou_INFORMACIO.csv", usecols=INFO_COLS)
    st = info.sort_values("last_updated").groupby("station_id").last().drop(columns="last_updated")
    st["district"] = st.pop("cross_street").str.extract(r"^(\d+)")[0].astype(int).map(DISTRICTS)
    return st


def report(month: str) -> None:
    s, st = load_status(month), load_stations(month)
    snaps = s["time"].drop_duplicates().sort_values()
    print(f"{len(s):,} rows, {s['station_id'].nunique()} stations, {len(snaps):,} snapshots "
          f"from {snaps.iloc[0]} to {snaps.iloc[-1]}")
    print("Minutes between snapshots:", (snaps.diff().dt.total_seconds() / 60).round().value_counts().head(4).to_dict())
    print("Status:", s["status"].value_counts().to_dict())
    print(f"Docks in the network: {st['capacity'].sum():,}")

    ok = s[s["status"] == "IN_SERVICE"].merge(st[["district", "altitude", "capacity"]],
                                               left_on="station_id", right_index=True)
    ok = ok.assign(is_empty=ok["bikes"] == 0, is_full=ok["docks"] == 0, hour=ok["time"].dt.hour,
                   weekday=ok["time"].dt.day_of_week < 5)
    print("Capacity minus (bikes + free docks), i.e. docks out of use:",
          (ok["capacity"] - ok["bikes"] - ok["docks"]).describe().round(1)[["50%", "mean"]].to_dict())

    totals = ok.groupby("time")["bikes"].sum()
    weekday = totals[totals.index.day_of_week < 5]
    print("\nWeekday docked bikes by hour:", weekday.groupby(weekday.index.hour).mean().round().astype(int).to_dict())
    print(f"\nShare of station-time empty {ok['is_empty'].mean():.1%}, full {ok['is_full'].mean():.1%}")
    by_hour = ok[ok["weekday"]].groupby("hour")[["is_empty", "is_full"]].mean()
    print("Weekday empty share by hour:", by_hour["is_empty"].round(3).to_dict())
    print("\nBy district:")
    print(ok.groupby("district")[["is_empty", "is_full"]].mean().sort_values("is_empty").round(3).to_string())
    per_station = ok.groupby("station_id")[["is_empty", "is_full"]].mean().join(st["altitude"])
    print(f"\nStations empty >25% of the time: {(per_station['is_empty'] > .25).sum()} of {len(per_station)}")
    print(f"Correlation altitude vs share of time empty: {per_station['altitude'].corr(per_station['is_empty']):.2f}")

    s = s.sort_values(["station_id", "time"])
    step = s.groupby("station_id")["time"].diff().dt.total_seconds() / 60
    change = s.groupby("station_id")["bikes"].diff()[step.between(4, 6)]
    jumps = change[change.abs() >= TRUCK_JUMP]
    days = (snaps.iloc[-1] - snaps.iloc[0]).days
    print(f"\n5-minute changes, 1st and 99th percentile: {change.quantile(.01):.0f} / {change.quantile(.99):.0f}")
    print(f"Truck-sized jumps (|change| >= {TRUCK_JUMP}): {len(jumps):,}, about "
          f"{jumps.abs().sum() / 2 / days:,.0f} bikes moved per day (each move counted once)")


if __name__ == "__main__":
    report(sys.argv[1] if len(sys.argv) > 1 else "2026_10_Octubre")
