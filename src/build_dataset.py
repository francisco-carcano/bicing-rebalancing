"""Turns each monthly Bicing download into a compact station x 5-minute grid.

For every month it extracts the two 7z files, reads only the needed columns, places each
snapshot in its 5-minute slot (in UTC, so the daylight-saving change cannot duplicate slots)
and saves integer arrays to data/processed/<month>.npz. The large CSVs are deleted afterwards.

Grid values: mechanical bikes, e-bikes, free docks and capacity (-1 where no snapshot), and
whether the station was in service. Station attributes go to data/processed/stations.csv.

Usage: python src/build_dataset.py 2026_01_Gener 2026_02_Febrer ...
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
STATIONS_PATH = PROCESSED_DIR / "stations.csv"
SLOT_SECONDS = 300
MISSING = -1
WINDOWS_TAR = r"C:\Windows\System32\tar.exe"  # Git Bash's tar cannot read 7z
STATUS_COLS = {"station_id": "int32", "num_bikes_available_types.mechanical": "int16",
               "num_bikes_available_types.ebike": "int16", "num_docks_available": "int16",
               "status": "category", "last_updated": "int64"}
INFO_COLS = {"station_id": "int32", "lat": "float64", "lon": "float64", "altitude": "float32",
             "cross_street": "str", "name": "str", "capacity": "int16", "last_updated": "int64"}


def extract(month: str, kind: str) -> Path:
    archive = RAW_DIR / f"{month}_BicingNou_{kind}.7z"
    csv = RAW_DIR / f"{month}_BicingNou_{kind}.csv"
    if not csv.exists():
        tar = WINDOWS_TAR if Path(WINDOWS_TAR).exists() else "tar"
        subprocess.run([tar, "-xf", archive.name], cwd=RAW_DIR, check=True)
    return csv


def slot_index(seconds: np.ndarray, start: int) -> np.ndarray:
    return (seconds - start) // SLOT_SECONDS


def month_grid(status: pd.DataFrame, info: pd.DataFrame) -> dict[str, np.ndarray]:
    """Arrays of shape (stations, slots). When two snapshots fall in one slot, the later one wins."""
    stations = np.sort(np.union1d(status["station_id"].unique(), info["station_id"].unique()))
    start = int(min(status["last_updated"].min(), info["last_updated"].min())) // SLOT_SECONDS * SLOT_SECONDS
    end = int(max(status["last_updated"].max(), info["last_updated"].max()))
    n_slots = int(slot_index(np.array([end]), start)[0]) + 1
    grid = {name: np.full((len(stations), n_slots), MISSING, dtype=np.int16)
            for name in ("mechanical", "ebike", "docks", "capacity")}
    grid["in_service"] = np.zeros((len(stations), n_slots), dtype=bool)

    s = status.sort_values("last_updated")
    row = np.searchsorted(stations, s["station_id"].to_numpy())
    col = slot_index(s["last_updated"].to_numpy(), start)
    grid["mechanical"][row, col] = s["num_bikes_available_types.mechanical"].to_numpy()
    grid["ebike"][row, col] = s["num_bikes_available_types.ebike"].to_numpy()
    grid["docks"][row, col] = s["num_docks_available"].to_numpy()
    grid["in_service"][row, col] = (s["status"] == "IN_SERVICE").to_numpy()

    i = info.sort_values("last_updated")
    grid["capacity"][np.searchsorted(stations, i["station_id"].to_numpy()),
                     slot_index(i["last_updated"].to_numpy(), start)] = i["capacity"].to_numpy()
    grid["station_id"] = stations
    grid["start_utc"] = np.array([start])
    return grid


def station_table(info: pd.DataFrame) -> pd.DataFrame:
    last = info.sort_values("last_updated").groupby("station_id").last()
    return pd.DataFrame({"name": last["name"], "lat": last["lat"], "lon": last["lon"], "altitude": last["altitude"],
                         "district": last["cross_street"].str.extract(r"^(\d+)")[0].astype("Int64")})


def read_info(path: Path, chunksize: int = 1_000_000) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The info file repeats every station's record every 5 minutes (~870 MB), so it is read in
    chunks: capacity over time is kept, text attributes only from each station's last record."""
    capacity, latest = [], []
    for chunk in pd.read_csv(path, usecols=list(INFO_COLS), dtype=INFO_COLS, chunksize=chunksize):
        capacity.append(chunk[["station_id", "capacity", "last_updated"]])
        latest.append(chunk.sort_values("last_updated").groupby("station_id").tail(1))
    return pd.concat(capacity, ignore_index=True), station_table(pd.concat(latest))


def build_month(month: str) -> pd.DataFrame:
    status_csv, info_csv = extract(month, "ESTACIONS"), extract(month, "INFORMACIO")
    status = pd.read_csv(status_csv, usecols=list(STATUS_COLS), dtype=STATUS_COLS)
    info, stations = read_info(info_csv)
    grid = month_grid(status, info)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PROCESSED_DIR / f"{month}.npz", **grid)
    status_csv.unlink()
    info_csv.unlink()
    print(f"{month}: {grid['mechanical'].shape[0]} stations x {grid['mechanical'].shape[1]} slots")
    return stations


def update_stations(new: pd.DataFrame) -> None:
    """Keeps the most recent attributes of every station seen in any month."""
    if STATIONS_PATH.exists():
        old = pd.read_csv(STATIONS_PATH, index_col="station_id")
        new = pd.concat([old[~old.index.isin(new.index)], new])
    new.sort_index().rename_axis("station_id").to_csv(STATIONS_PATH)


if __name__ == "__main__":
    for month in sys.argv[1:]:  # oldest first, so later months overwrite station attributes
        update_stations(build_month(month))
