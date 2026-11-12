"""How much worse is an empty station than a full one? Costs measured from rider behaviour.

Cost per minute of a station being empty or full, in metres walked by riders:
    cost_empty(i,h) = rate_out(i,h) * [p_lost * C_lost + (1 - p_lost) * d_empty(i,h)]
    cost_full(i,h)  = rate_in(i,h)  *  d_full(i,h)
 - rate_out / rate_in: riders trying to take / leave a bike, measured in uncensored steps.
 - d_empty / d_full: distance to the nearest station that had bikes / free docks at that moment.
 - p_lost(d) = 1 - exp(-beta * d): share of riders facing an empty station who give up rather
   than walk d metres. beta = 0.00194 per metre comes from Kabra, Belavina & Girotra (2020),
   "Bike-Share Systems: Accessibility and Availability", Management Science 66(9), estimated on
   Paris's Velib'. C_lost = ln(2) / beta, the walk at which half of riders give up (~357 m).

Why beta is borrowed rather than measured: an event study (when a station turns empty, do its
neighbours see extra pickups?) failed its own check. For full stations, where riders holding a
bike must dock somewhere, it should find ~100% displacement and found a negative share instead,
because stations empty or fill at the end of a wave of riders, after which the whole area goes
quiet. The code is kept below as a documented negative result.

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
WALK_BETA = 0.00194  # per metre, Kabra, Belavina & Girotra (2020)
BETA_SENSITIVITY = (0.5, 1.0, 1.5)
MIN_OBSERVATIONS = 10  # station-hours seen empty/full fewer times use the network-wide average cost


def give_up_share(distance_m: np.ndarray, beta: float = WALK_BETA) -> np.ndarray:
    return 1 - np.exp(-beta * distance_m)


def lost_trip_value(beta: float = WALK_BETA) -> float:
    """Walking distance at which half of riders give up, used as the value of a lost trip (metres)."""
    return float(np.log(2) / beta)


def cost_per_rider_empty(distance_m: np.ndarray, beta: float = WALK_BETA) -> np.ndarray:
    """Expected metres-equivalent per rider who finds the station empty: walk on, or give up."""
    p = give_up_share(distance_m, beta)
    return p * lost_trip_value(beta) + (1 - p) * distance_m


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


def _by_station_hour(values: np.ndarray, flagged: np.ndarray, time: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mean of `values` over flagged slots, and the number of such slots, per station and peak hour."""
    means, counts = {}, {}
    for h in PEAK_HOURS:
        cols = time.hour == h
        v = np.where(flagged[:, cols], values[:, cols], np.nan)
        counts[h] = np.sum(~np.isnan(v), axis=1)
        with np.errstate(invalid="ignore"):
            means[h] = np.nansum(v, axis=1) / np.where(counts[h] > 0, counts[h], np.nan)
    return pd.DataFrame(means), pd.DataFrame(counts)


def _shrink(values: pd.DataFrame, counts: pd.DataFrame) -> pd.DataFrame:
    """Station-hours with few observations take the network-wide average for that hour."""
    network = (values * counts).sum() / counts.sum()
    return values.where(counts >= MIN_OBSERVATIONS).fillna(network)


def station_weights(r: dict, beta: float = WALK_BETA) -> pd.DataFrame:
    """Cost per 5-minute slot of each station being empty or full, in metres walked, by peak hour."""
    m = r["mornings"]
    in_peak = np.isin(m.time.hour, PEAK_HOURS)
    per_rider_empty, n_empty = _by_station_hour(cost_per_rider_empty(r["d_empty"], beta), r["empty"] & in_peak, m.time)
    per_rider_full, n_full = _by_station_hour(r["d_full"], r["full"] & in_peak, m.time)
    rate_out = r["rate_out"].fillna(r["rate_out"].median())
    rate_in = r["rate_in"].fillna(r["rate_in"].median())
    rider_empty, rider_full = _shrink(per_rider_empty, n_empty), _shrink(per_rider_full, n_full)
    cost_empty, cost_full = rate_out * rider_empty, rate_in * rider_full
    frames = []
    for h in PEAK_HOURS:
        frames.append(pd.DataFrame({
            "station_id": m.station_id, "hour": h,
            "riders_out_per_slot": rate_out[h].to_numpy(), "riders_in_per_slot": rate_in[h].to_numpy(),
            "cost_per_rider_empty_m": rider_empty[h].to_numpy(), "cost_per_rider_full_m": rider_full[h].to_numpy(),
            "cost_empty_m": cost_empty[h].to_numpy(), "cost_full_m": cost_full[h].to_numpy(),
            "slots_empty": n_empty[h].to_numpy(), "slots_full": n_full[h].to_numpy()}))
    return pd.concat(frames, ignore_index=True)


def harm_summary(r: dict, weights: pd.DataFrame) -> dict:
    """Total cost of what actually happened: observed empty and full slots priced with the weights."""
    m = r["mornings"]
    days = r["days"]["days"]
    summary = {}
    for state, column in (("empty", "cost_empty_m"), ("full", "cost_full_m")):
        table = weights.pivot(index="station_id", columns="hour", values=column).reindex(m.station_id)
        total = 0.0
        for h in PEAK_HOURS:
            slots = r[state][:, m.time.hour == h].sum(axis=1)
            total += float(np.nansum(table[h].to_numpy() * slots))
        summary[state] = {"km_per_day": total / days / 1000,
                          "cost_per_slot_m": total / max(r[state][:, np.isin(m.time.hour, PEAK_HOURS)].sum(), 1)}
    summary["empty_share"] = summary["empty"]["km_per_day"] / (summary["empty"]["km_per_day"] + summary["full"]["km_per_day"])
    summary["slot_ratio"] = summary["empty"]["cost_per_slot_m"] / summary["full"]["cost_per_slot_m"]
    return summary


def report(r: dict) -> str:
    d = r["days"]
    lines = ["# Weights study (generated by `src/weights_study.py`)", "",
             f"Weekday mornings, 7-10h, {d['days']} days (Jan-Jul and Sep 2026). Excluded: public holidays "
             f"{', '.join(map(str, d['holidays']))}; days with a stalled data feed {', '.join(map(str, d['stalled']))}.", "",
             "## Cost of an empty vs a full station, in metres walked by riders", "",
             "| Walking sensitivity (beta) | Value of a lost trip | Cost per empty slot | Cost per full slot | Ratio | Share of harm from empty stations |",
             "| --- | --- | --- | --- | --- | --- |"]
    for factor in BETA_SENSITIVITY:
        beta = WALK_BETA * factor
        s = harm_summary(r, station_weights(r, beta))
        lines.append(f"| {beta:.5f} /m ({factor:.0%} of published) | {lost_trip_value(beta):,.0f} m | "
                     f"{s['empty']['cost_per_slot_m']:.0f} m | {s['full']['cost_per_slot_m']:.0f} m | "
                     f"{s['slot_ratio']:.2f} | {s['empty_share']:.0%} |")
    s0 = harm_summary(r, station_weights(r, beta=1e-12))
    lines += ["", f"If nobody gave up (pure walking), an empty slot would cost {s0['empty']['cost_per_slot_m']:.0f} m "
              f"and a full slot {s0['full']['cost_per_slot_m']:.0f} m: the extra cost of empty stations comes from lost trips.",
              "", "## Spillover event study (not used: fails its validation)", "",
              "Share of turned-away riders reappearing at neighbours within 1 km. Full stations should be near +100%.", "",
              "| Event | Events | Displacement | 90% interval |", "| --- | --- | --- | --- |"]
    for name, ev in r["events"].items():
        lo, hi = bootstrap_displacement(ev)
        lines.append(f"| Station turns {name} | {len(ev.lost):,} | {displacement(ev)[-1]:+.0%} | {lo:+.0%} to {hi:+.0%} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    results = run()
    RESULTS_DIR.mkdir(exist_ok=True)
    station_weights(results).round(4).to_csv(RESULTS_DIR / "station_weights.csv", index=False)
    (RESULTS_DIR / "weights_study.md").write_text(report(results), encoding="utf-8")
    print((RESULTS_DIR / "weights_study.md").read_text(encoding="utf-8"))
