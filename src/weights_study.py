"""How much worse is an empty station than a full one? Costs measured from rider behaviour.

Cost per minute of a station being empty or full, in metres walked by riders:
    cost_empty(i,h) = rate_out(i,h) * [p_lost * C_lost + (1 - p_lost) * d_empty(i,h)]
    cost_full(i,h)  = rate_in(i,h)  *  d_full(i,h)
 - rate_out / rate_in: riders trying to take / leave a bike, measured in uncensored steps.
 - d_empty / d_full: distance to the nearest station that had bikes / free docks at that moment.
 - p_lost: share of riders facing an empty station who give up. Estimated with an event study:
   when a station turns empty, how many extra pickups appear at its neighbours? Full stations are
   the validation case: riders holding a bike must dock somewhere, so displacement should be ~100%.
 - C_lost: value of a lost trip in metres, revealed by how displacement falls with distance.

Usage: python src/weights_study.py   (writes results/weights_study.md and results/station_weights.csv)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import mornings as mo

RESULTS_DIR = mo.ROOT / "results"
PEAK_HOURS = (7, 8, 9)
EVENT_STEPS = 3  # 15 minutes before and after the station turns empty or full
RINGS_M = (0, 250, 500, 750, 1000)
EARTH_RADIUS_M = 6_371_000


def distance_matrix(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Great-circle distances in metres between all pairs of stations."""
    la, lo = np.radians(lat), np.radians(lon)
    xyz = np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]
    return EARTH_RADIUS_M * np.arccos(np.clip(xyz @ xyz.T, -1, 1))


def hourly_rates(values: np.ndarray, censored: np.ndarray, time: pd.DatetimeIndex) -> pd.DataFrame:
    """Mean riders per 5-minute step by station and hour, using uncensored steps only."""
    clean = np.where(censored, np.nan, values)
    return pd.DataFrame({h: np.nanmean(clean[:, time.hour == h], axis=1) for h in PEAK_HOURS})


def nearest_available(dist: np.ndarray, flagged: np.ndarray, available: np.ndarray) -> np.ndarray:
    """For each flagged (station, slot), the distance to the closest other station available then."""
    out = np.full(flagged.shape, np.nan, dtype=np.float32)
    for t in np.flatnonzero(flagged.any(axis=0)):
        avail = np.flatnonzero(available[:, t])
        if len(avail) == 0:
            continue
        rows = np.flatnonzero(flagged[:, t])
        d = dist[np.ix_(rows, avail)]
        d[d == 0] = np.inf  # a station is not its own alternative
        out[rows, t] = d.min(axis=1)
    return out


def clock_profile(values: np.ndarray, time: pd.DatetimeIndex) -> np.ndarray:
    """Each station's average value at each clock time (5-minute resolution), broadcast to all slots."""
    clock = time.hour * 60 + time.minute
    frame = pd.DataFrame(values.T, index=clock)
    return frame.groupby(level=0).transform("mean").to_numpy().T


@dataclass
class Events:
    station: np.ndarray   # row of the station that turned empty (or full)
    slot: np.ndarray      # first slot in that state
    lost: np.ndarray      # expected riders turned away at that station in the next EVENT_STEPS steps
    excess: np.ndarray    # (events, rings) extra flow at neighbours, post minus pre, vs their usual level
    nearest: np.ndarray   # distance to the closest available alternative when it happened
    day: np.ndarray


def transitions(state: np.ndarray, time: pd.DatetimeIndex, k: int = EVENT_STEPS) -> tuple[np.ndarray, np.ndarray]:
    """(station, slot) where `state` switches on inside the peak, with k clean steps either side."""
    ok = mo.consecutive(time)
    run_ok = np.ones(len(time), dtype=bool)
    for lag in range(-k + 1, k + 1):
        run_ok &= np.roll(ok, -lag)
    run_ok[:k] = run_ok[-k:] = False
    in_peak = np.isin(time.hour, PEAK_HOURS)
    switch = np.zeros(state.shape, dtype=bool)
    switch[:, 1:] = state[:, 1:] & ~state[:, :-1]
    return np.nonzero(switch & run_ok & in_peak)


def event_study(stations: np.ndarray, slots: np.ndarray, own_flow: np.ndarray, censored: np.ndarray,
                rate: pd.DataFrame, neighbour_flow: np.ndarray, baseline: np.ndarray, dist: np.ndarray,
                nearest: np.ndarray, time: pd.DatetimeIndex, k: int = EVENT_STEPS) -> Events:
    """For each event: riders turned away at the station, and the neighbours' extra flow by ring.
    Neighbour excess = (post - usual) - (pre - usual): a difference-in-differences around the event."""
    deviation = np.nan_to_num(neighbour_flow - baseline)
    hour_col = {h: c for c, h in enumerate(PEAK_HOURS)}
    rate_values = rate.to_numpy()
    rings = list(zip(RINGS_M[:-1], RINGS_M[1:]))
    lost, excess = np.zeros(len(stations)), np.zeros((len(stations), len(rings)))
    for e, (i, s) in enumerate(zip(stations, slots)):
        post, pre = np.arange(s + 1, s + k + 1), np.arange(s - k + 1, s + 1)
        hours = [hour_col.get(h) for h in time.hour[post]]
        lost[e] = sum(rate_values[i, c] for t, c in zip(post, hours) if c is not None and censored[i, t]
                      and not np.isnan(rate_values[i, c]))
        change = deviation[:, post].sum(axis=1) - deviation[:, pre].sum(axis=1)
        for r, (lo, hi) in enumerate(rings):
            ring = (dist[i] > lo) & (dist[i] <= hi) if lo else (dist[i] > 0) & (dist[i] <= hi)
            excess[e, r] = change[ring].sum()
    return Events(stations, slots, lost, excess, nearest[stations, slots], np.asarray(time.date)[slots])


def displacement(ev: Events, mask: np.ndarray | None = None) -> np.ndarray:
    """Cumulative share of turned-away riders that reappear at neighbours, by distance ring."""
    mask = np.ones(len(ev.lost), dtype=bool) if mask is None else mask
    return np.cumsum(ev.excess[mask].sum(axis=0)) / ev.lost[mask].sum()


def bootstrap_displacement(ev: Events, draws: int = 500, seed: int = 0) -> np.ndarray:
    """90% interval of total displacement (all rings), resampling whole days."""
    rng = np.random.default_rng(seed)
    days = np.unique(ev.day)
    by_day = pd.DataFrame({"day": ev.day, "lost": ev.lost, "excess": ev.excess.sum(axis=1)}).groupby("day").sum()
    shares = []
    for _ in range(draws):
        pick = by_day.loc[rng.choice(days, len(days))]
        shares.append(pick["excess"].sum() / pick["lost"].sum())
    return np.quantile(shares, [0.05, 0.95])


def run(months: list[str] = mo.TRAIN_MONTHS) -> dict:
    m, days = mo.load_clean(months)
    f = mo.flows(m)
    stations = pd.read_csv(mo.PROCESSED_DIR / "stations.csv", index_col="station_id").reindex(m.station_id)
    dist = distance_matrix(stations["lat"].to_numpy(), stations["lon"].to_numpy())
    empty, full = m.bikes == 0, m.docks == 0
    rate_out = hourly_rates(f["out_all"], f["start_empty"], m.time)
    rate_in = hourly_rates(f["in_all"], f["start_full"], m.time)
    in_peak = np.isin(m.time.hour, PEAK_HOURS)
    d_empty = nearest_available(dist, empty & in_peak, m.bikes > 0)
    d_full = nearest_available(dist, full & in_peak, m.docks > 0)
    studies = {}
    for name, state, own, neighbour, censored, rate, nearest in (
            ("empty", empty, f["out_all"], f["out_all"], f["start_empty"], rate_out, d_empty),
            ("full", full, f["in_all"], f["in_all"], f["start_full"], rate_in, d_full)):
        st, sl = transitions(state, m.time)
        studies[name] = event_study(st, sl, own, censored, rate, neighbour,
                                    clock_profile(neighbour, m.time), dist, nearest, m.time)
    return {"mornings": m, "days": days, "stations": stations, "rate_out": rate_out, "rate_in": rate_in,
            "d_empty": d_empty, "d_full": d_full, "events": studies, "empty": empty, "full": full}
