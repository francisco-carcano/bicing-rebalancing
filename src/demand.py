"""Demand scenarios for the morning peak: one per real workday, by station, bike type and 5-minute step.

For each day, station and step from 7:00 to 10:00 it holds the riders wanting to take a
mechanical bike or an e-bike, and to return one. They are the observed net flows, except where
the observation is censored or missing:
  - pickups of a type when the station had none of that type at the start of the step,
  - returns when the station had no free dock,
  - steps hidden by a rebalancing truck or by a gap in the data.
Those steps are filled with the average of the same station and clock step on the days where
it was observed (the correction approved for censored demand).

Mechanical pickups are filled only when the station had no bikes at all (see censored_steps):
with e-bikes left, mechanical riders switched and already appear as e-bike pickups.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import mornings as mo

PEAK_START_HOUR, PEAK_END_HOUR = 7, 10
FLOWS = ("out_mechanical", "out_ebike", "in_mechanical", "in_ebike")


@dataclass
class Scenarios:
    station_id: np.ndarray
    days: list
    hour: np.ndarray              # (steps,) hour of each step
    flows: dict[str, np.ndarray]  # name -> (stations, days, steps)
    filled_share: dict[str, float]


def _previous(a: np.ndarray) -> np.ndarray:
    return np.concatenate([np.full((a.shape[0], 1), np.nan, np.float32), a[:, :-1]], axis=1)


def censored_steps(m: mo.Mornings, f: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Where each flow could not be observed: no stock of that type, no free dock, or no data.

    Mechanical pickups count as censored only when the station had no bikes at all: with e-bikes
    left, riders wanting a mechanical bike took an e-bike (decision 1-b), so they are already in
    the observed e-bike pickups and filling them in would count them twice."""
    no_dock = _previous(m.docks) == 0
    return {"out_mechanical": (_previous(m.bikes) == 0) | np.isnan(f["out_mechanical"]),
            "out_ebike": (_previous(m.ebike) == 0) | np.isnan(f["out_ebike"]),
            "in_mechanical": no_dock | np.isnan(f["in_mechanical"]),
            "in_ebike": no_dock | np.isnan(f["in_ebike"])}


def build(m: mo.Mornings, start_hour: int = PEAK_START_HOUR, end_hour: int = PEAK_END_HOUR) -> Scenarios:
    """Scenarios for the steps starting between start_hour and end_hour (default: the 7-10h peak)."""
    f = mo.flows(m)
    censored = censored_steps(m, f)
    # a step is labelled by its start: the step ending at 7:05 starts at 7:00
    begin = m.time - pd.Timedelta(minutes=mo.SLOT_MINUTES)
    in_peak = (begin.hour >= start_hour) & (begin.hour < end_hour)
    dates = np.asarray(m.time.date)[in_peak]
    clock = (begin.hour * 60 + begin.minute)[in_peak]
    days, steps = sorted(set(dates)), np.sort(np.unique(clock))
    day_pos = {d: k for k, d in enumerate(days)}
    di = np.array([day_pos[d] for d in dates])
    si = np.searchsorted(steps, clock)
    flows, filled = {}, {}
    for name in FLOWS:
        observed = np.where(censored[name], np.nan, f[name])[:, in_peak]
        grid = np.full((len(m.station_id), len(days), len(steps)), np.nan, dtype=np.float32)
        grid[:, di, si] = observed
        typical = np.nanmean(grid, axis=1, keepdims=True)                   # same station and step
        fallback = np.nanmean(grid, axis=(1, 2), keepdims=True)             # station never observed at that step
        typical = np.where(np.isnan(typical), fallback, typical)
        missing = np.isnan(grid)
        filled[name] = float(missing.mean())
        flows[name] = np.nan_to_num(np.where(missing, typical, grid))
    return Scenarios(m.station_id, days, (steps // 60).astype(int), flows, filled)
