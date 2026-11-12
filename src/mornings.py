"""Loads the compact monthly grids and keeps only weekday mornings, with 5-minute flows.

All months are aligned on one station list. Only slots between `first_hour` and `last_hour`
(local time) are kept, which is all the analysis needs and keeps memory small on a laptop.

Flows: the change in bikes between consecutive snapshots. Changes of TRUCK_JUMP or more bikes
are treated as rebalancing trucks, not riders, and set to NaN. A step's pickups are censored
when the station had no bikes at its start, and its returns when it had no free docks.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
TZ = "Europe/Madrid"
SLOT_MINUTES = 5
TRUCK_JUMP = 8
TRAIN_MONTHS = ["2026_01_Gener", "2026_02_Febrer", "2026_03_Marc", "2026_04_Abril", "2026_05_Maig",
                "2026_06_Juny", "2026_07_Juliol", "2026_09_Setembre"]
TEST_MONTHS = ["2026_10_Octubre"]
# Weekday public holidays in Barcelona, Jan-Oct 2026 (Generalitat calendar plus the city's two
# local days, 25 May and 24 Sep). Cross-checked: the data flags every one as a low-demand morning.
PUBLIC_HOLIDAYS = pd.to_datetime(["2026-01-01", "2026-01-06", "2026-04-03", "2026-04-06", "2026-05-01",
                                  "2026-05-25", "2026-06-24", "2026-09-11", "2026-09-24", "2026-10-12"]).date
FEED_GAP_SHARE = 0.10  # mornings with under 10% of the usual pickups: the data feed stalled


@dataclass
class Mornings:
    station_id: np.ndarray       # (S,)
    time: pd.DatetimeIndex       # (T,) local time of each slot
    mechanical: np.ndarray       # (S, T) float, NaN where missing or out of service
    ebike: np.ndarray
    docks: np.ndarray
    capacity: np.ndarray

    @property
    def bikes(self) -> np.ndarray:
        return self.mechanical + self.ebike

    def select(self, mask: np.ndarray) -> "Mornings":
        return Mornings(self.station_id, self.time[mask], self.mechanical[:, mask], self.ebike[:, mask],
                        self.docks[:, mask], self.capacity[:, mask])


def load_month(month: str, first_hour: int, last_hour: int, weekdays_only: bool) -> dict[str, pd.DataFrame]:
    g = np.load(PROCESSED_DIR / f"{month}.npz")
    n_slots = g["mechanical"].shape[1]
    utc = pd.to_datetime(g["start_utc"][0] + 60 * SLOT_MINUTES * np.arange(n_slots), unit="s", utc=True)
    local = utc.tz_convert(TZ)
    keep = (local.hour >= first_hour) & (local.hour < last_hour)
    if weekdays_only:
        keep &= local.day_of_week < 5
    out = {}
    valid = g["in_service"][:, keep]
    for name in ("mechanical", "ebike", "docks", "capacity"):
        values = g[name][:, keep].astype(np.float32)
        values[(values < 0) | ~valid] = np.nan
        out[name] = pd.DataFrame(values, index=g["station_id"], columns=local[keep])
    return out


def load(months: list[str], first_hour: int = 6, last_hour: int = 11, weekdays_only: bool = True) -> Mornings:
    parts = [load_month(m, first_hour, last_hour, weekdays_only) for m in months]
    stations = np.unique(np.concatenate([p["mechanical"].index.to_numpy() for p in parts]))
    arrays = {name: pd.concat([p[name].reindex(stations) for p in parts], axis=1)
              for name in ("mechanical", "ebike", "docks", "capacity")}
    time = arrays["mechanical"].columns
    return Mornings(stations, pd.DatetimeIndex(time), *(arrays[n].to_numpy() for n in
                                                        ("mechanical", "ebike", "docks", "capacity")))


def consecutive(time: pd.DatetimeIndex) -> np.ndarray:
    """True for slot t when slot t-1 is exactly one step earlier (same morning, no gap)."""
    gap = (time[1:] - time[:-1]).total_seconds().to_numpy() / 60
    return np.concatenate([[False], gap == SLOT_MINUTES])


def flows(m: Mornings) -> dict[str, np.ndarray]:
    """Per step ending at slot t: pickups ('out') and returns ('in') net of each other, by bike type,
    plus censoring flags taken from the state at the start of the step."""
    ok = consecutive(m.time)
    total = np.full(m.bikes.shape, np.nan, dtype=np.float32)
    total[:, 1:] = np.diff(m.bikes, axis=1)
    total[:, ~ok] = np.nan
    truck = np.abs(total) >= TRUCK_JUMP
    result = {}
    for name, stock in (("all", m.bikes), ("mechanical", m.mechanical), ("ebike", m.ebike)):
        change = np.full(stock.shape, np.nan, dtype=np.float32)
        change[:, 1:] = np.diff(stock, axis=1)
        change[:, ~ok] = np.nan
        change[truck] = np.nan
        result[f"out_{name}"] = np.clip(-change, 0, None)
        result[f"in_{name}"] = np.clip(change, 0, None)
    previous = lambda a: np.concatenate([np.full((a.shape[0], 1), np.nan, np.float32), a[:, :-1]], axis=1)  # noqa: E731
    result["start_empty"] = previous(m.bikes) == 0
    result["start_full"] = previous(m.docks) == 0
    result["truck"] = truck
    return result


def daily_pickups(m: Mornings, f: dict[str, np.ndarray], first_hour: int = 7, last_hour: int = 10) -> pd.Series:
    """System-wide rider pickups per morning in the peak window, for spotting holidays."""
    window = (m.time.hour >= first_hour) & (m.time.hour < last_hour)
    per_slot = np.nansum(f["out_all"][:, window], axis=0)
    return pd.Series(per_slot, index=m.time[window]).groupby(m.time[window].date).sum()


def excluded_days(pickups: pd.Series) -> tuple[list, list]:
    """Public holidays, and weekdays where the feed stalled (almost no recorded pickups)."""
    holidays = sorted(d for d in pickups.index if d in set(PUBLIC_HOLIDAYS))
    stalled = sorted(pickups.index[pickups < FEED_GAP_SHARE * pickups.median()])
    return holidays, stalled


def load_clean(months: list[str], first_hour: int = 6, last_hour: int = 11) -> tuple[Mornings, dict]:
    """Weekday mornings without public holidays or stalled-feed days, and their flows."""
    m = load(months, first_hour, last_hour)
    holidays, stalled = excluded_days(daily_pickups(m, flows(m)))
    drop = set(holidays) | set(stalled)
    m = m.select(~np.isin(np.asarray(m.time.date), list(drop)))
    return m, {"holidays": holidays, "stalled": stalled, "days": len(np.unique(m.time.date))}


def holiday_like(pickups: pd.Series, weekend_level: float) -> list:
    """Weekdays whose morning pickups sit closer to a typical weekend than to a typical weekday."""
    threshold = (pickups.median() + weekend_level) / 2
    return sorted(pickups.index[pickups < threshold])
