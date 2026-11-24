"""Block 3: which moves N vans make between 5:00 and 7:00, and in what order.

The exact problem (a pickup-and-delivery vehicle routing problem with a nonlinear objective) is
NP-hard and far too large to solve exactly for ~550 stations, so a heuristic is used:

  1. Candidates: the origin-destination pairs of the block 2 plan, up to the van capacity each.
  2. Value of moving n bikes of type k from i to j: the drop in the destination's expected morning
     cost plus the rise in the origin's, read from the block 1 cost tables at the stock each
     station is expected to have at 7:00. Values are recomputed after every move.
  3. Greedy: the van that is free first takes the move with the highest value per minute that
     still fits before 7:00.
  4. Local improvement: each van's trips are reordered (pairwise swaps) to cut empty driving, and
     the time saved is filled with more greedy moves.

Time model, per trip: drive to the origin, stop, load n bikes, drive to the destination, stop,
unload n bikes. Driving time = straight-line distance x street factor / speed. All time
components are multiplied by one scale factor calibrated so that the vans move as many bikes per
hour as the Bicing's trucks do at night (see calibrate_scale).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

import target_levels as tl

HORIZON_MIN = 120  # default: 5:00 to 7:00


@dataclass(frozen=True)
class VanParams:
    """Mid-range assumptions for the structure of a trip's time; `scale` is calibrated from data."""
    capacity: int = 20            # data: 99% of observed truck stops move 19 bikes or fewer
    speed_kmh: float = 20.0       # assumption, range 15-25
    street_factor: float = 1.35   # assumption, range 1.2-1.5
    stop_min: float = 3.5         # assumption, range 2-5
    per_bike_s: float = 40.0      # assumption, range 20-60
    scale: float = 1.0

    def drive_min(self, metres: np.ndarray) -> np.ndarray:
        return self.scale * metres * self.street_factor / (self.speed_kmh * 1000 / 60)

    def handle_min(self, bikes: np.ndarray) -> np.ndarray:
        return self.scale * (self.stop_min + self.per_bike_s / 60 * bikes)


class CostLookup:
    """All stations' block 1 cost tables in one flat array, for vectorised lookups."""

    def __init__(self, tables: list[tl.StationTable | None]):
        self.cap = np.array([(tb.x_m.max() if tb is not None else 0) for tb in tables], dtype=int)
        self.offset = np.concatenate([[0], np.cumsum((self.cap + 1) ** 2)[:-1]])
        flat = np.full(int(((self.cap + 1) ** 2).sum()), np.inf)
        for i, tb in enumerate(tables):
            if tb is not None:
                flat[self.offset[i] + tb.x_m * (self.cap[i] + 1) + tb.x_e] = tb.cost
        self.flat = flat
        self.valid = np.array([tb is not None for tb in tables])

    def cost(self, station: np.ndarray, m: np.ndarray, e: np.ndarray) -> np.ndarray:
        """Expected cost at (m, e); stock outside the table is clipped to the nearest feasible point."""
        cap = self.cap[station]
        m = np.clip(np.round(m), 0, cap).astype(int)
        e = np.clip(np.round(e), 0, cap - m).astype(int)
        return self.flat[self.offset[station] + m * (cap + 1) + e]


@dataclass
class Trip:
    kind: int          # 0 mechanical, 1 e-bike
    origin: int
    destination: int
    bikes: int
    value: float


@dataclass
class Van:
    position: int | None = None
    time: float = 0.0
    trips: list[Trip] = field(default_factory=list)


class Night:
    """State of one night: stock per station and type, expected net flow to 7:00, candidates."""

    def __init__(self, stock: np.ndarray, net: np.ndarray, lookup: CostLookup, plan: pd.DataFrame,
                 dist: np.ndarray, params: VanParams):
        self.stock = stock.astype(float).copy()        # (stations, 2) at loading time
        self.net = net                                 # (stations, 2) expected net flow until 7:00
        self.lookup, self.dist, self.params = lookup, dist, params
        self.kind = plan["kind"].to_numpy()
        self.origin = plan["origin"].to_numpy()
        self.destination = plan["destination"].to_numpy()
        self.remaining = plan["bikes"].to_numpy(float).copy()

    def station_cost(self, station: np.ndarray, stock: np.ndarray) -> np.ndarray:
        at_7 = stock + self.net[station]
        return self.lookup.cost(station, at_7[:, 0], at_7[:, 1])

    def best_sizes(self) -> tuple[np.ndarray, np.ndarray]:
        """For every candidate, the number of bikes (1..capacity) with the most value, and that value."""
        q = self.params.capacity
        sizes = np.arange(1, q + 1)
        avail = np.minimum(self.remaining, self.stock[self.origin, self.kind])
        values = np.full((len(self.kind), q), -np.inf)
        base = self.station_cost(self.origin, self.stock[self.origin]) + \
            self.station_cost(self.destination, self.stock[self.destination])
        for n in sizes:
            ok = avail >= n
            if not ok.any():
                break
            c = np.flatnonzero(ok)
            orig, dest = self.stock[self.origin[c]].copy(), self.stock[self.destination[c]].copy()
            orig[np.arange(len(c)), self.kind[c]] -= n
            dest[np.arange(len(c)), self.kind[c]] += n
            after = self.station_cost(self.origin[c], orig) + self.station_cost(self.destination[c], dest)
            values[c, n - 1] = base[c] - after
        best = np.argmax(values, axis=1)
        return sizes[best], values[np.arange(len(best)), best]

    def trip_minutes(self, position: int | None, cand: np.ndarray, bikes: np.ndarray) -> np.ndarray:
        p = self.params
        to_origin = 0.0 if position is None else p.drive_min(self.dist[position, self.origin[cand]])
        return to_origin + 2 * p.handle_min(bikes) + p.drive_min(self.dist[self.origin[cand], self.destination[cand]])

    def execute(self, van: Van, cand: int, bikes: int, value: float) -> None:
        van.time += float(self.trip_minutes(van.position, np.array([cand]), np.array([bikes]))[0])
        k = self.kind[cand]
        self.stock[self.origin[cand], k] -= bikes
        self.stock[self.destination[cand], k] += bikes
        self.remaining[cand] -= bikes
        van.position = int(self.destination[cand])
        van.trips.append(Trip(int(k), int(self.origin[cand]), int(self.destination[cand]), int(bikes), float(value)))


def greedy(night: Night, vans: list[Van], horizon: float = HORIZON_MIN) -> None:
    """The van free first takes the move with the most value per minute that fits in its time."""
    active = set(range(len(vans)))
    while active:
        v = min(active, key=lambda k: vans[k].time)
        van = vans[v]
        sizes, values = night.best_sizes()
        cand = np.flatnonzero(values > 0)
        if len(cand) == 0:
            return
        minutes = night.trip_minutes(van.position, cand, sizes[cand])
        fits = van.time + minutes <= horizon
        if not fits.any():
            active.discard(v)
            continue
        cand, minutes = cand[fits], minutes[fits]
        k = np.argmax(values[cand] / minutes)
        night.execute(van, int(cand[k]), int(sizes[cand[k]]), float(values[cand[k]]))


def route_minutes(trips: list[Trip], night: Night) -> float:
    p, total, position = night.params, 0.0, None
    for t in trips:
        if position is not None:
            total += float(p.drive_min(night.dist[position, t.origin]))
        total += float(2 * p.handle_min(np.array(t.bikes)) + p.drive_min(night.dist[t.origin, t.destination]))
        position = t.destination
    return total


def improve_order(van: Van, night: Night) -> None:
    """Pairwise swaps of trip order that shorten the van's total time (empty driving)."""
    improved = True
    while improved:
        improved = False
        best = route_minutes(van.trips, night)
        for a in range(len(van.trips)):
            for b in range(a + 1, len(van.trips)):
                order = van.trips.copy()
                order[a], order[b] = order[b], order[a]
                t = route_minutes(order, night)
                if t < best - 1e-9:
                    van.trips, best, improved = order, t, True
    van.time = route_minutes(van.trips, night)
    if van.trips:
        van.position = van.trips[-1].destination


def plan_night(night: Night, n_vans: int, horizon: float = HORIZON_MIN, local_search: bool = True) -> list[Van]:
    vans = [Van() for _ in range(n_vans)]
    greedy(night, vans, horizon)
    if local_search:
        for van in vans:
            improve_order(van, night)
        greedy(night, vans, horizon)   # use the time saved for more moves
    return vans


def summary(vans: list[Van], params: VanParams, horizon: float = HORIZON_MIN) -> dict:
    trips = [t for v in vans for t in v.trips]
    bikes = sum(t.bikes for t in trips)
    hours = horizon / 60
    return {"vans": len(vans), "trips": len(trips), "bikes_moved": bikes,
            "bikes_per_van_hour": bikes / len(vans) / hours if vans else 0.0,
            "value_m": sum(t.value for t in trips)}


def with_scale(params: VanParams, scale: float) -> VanParams:
    return replace(params, scale=scale)


# Bicing trucks' measured pace at night: mean of the hourly bikes moved from 0:00 to 6:00 on the
# 160 training workdays (64, 71, 77, 67, 49 and 59 bikes per hour), counting jumps of 8+ bikes.
OBSERVED_BIKES_PER_HOUR = 64.5
CALIBRATION_VANS = 3          # middle of the 2-4 vans the data suggest work at once
VAN_COUNTS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 15)
KIND = {"mechanical": 0, "ebike": 1}


def night_state(ctx: dict, day, params: VanParams, lookup: CostLookup) -> Night:
    import redistribution as rd
    clean, moves = rd.night_plan(ctx, day)
    pos = {s: n for n, s in enumerate(ctx["ids"])}
    plan = pd.DataFrame({"kind": moves["type"].map(KIND), "origin": moves["origin"].map(pos),
                         "destination": moves["destination"].map(pos), "bikes": moves["bikes"]})
    stock = np.c_[clean["mechanical"], clean["ebike"]]
    net = np.c_[ctx["net_test"]["mechanical"], ctx["net_test"]["ebike"]]
    return Night(stock, net, lookup, plan, ctx["dist"], params)


def _fresh(night: Night, params: VanParams) -> Night:
    """A copy of a night's starting state with other van parameters."""
    plan = pd.DataFrame({"kind": night.kind, "origin": night.origin, "destination": night.destination,
                         "bikes": night.remaining})
    return Night(night.stock, night.net, night.lookup, plan, night.dist, params)


def calibrate_scale(nights: list[Night], base: VanParams, horizon: float = HORIZON_MIN, iters: int = 12) -> float:
    """Scale of all time components so that CALIBRATION_VANS vans move OBSERVED_BIKES_PER_HOUR bikes."""
    lo, hi = 0.2, 5.0
    for _ in range(iters):
        mid = (lo * hi) ** 0.5
        params = with_scale(base, mid)
        moved = [summary(plan_night(_fresh(n, params), CALIBRATION_VANS, horizon), params, horizon)["bikes_moved"]
                 for n in nights]
        per_hour = np.mean(moved) / (horizon / 60)
        lo, hi = (mid, hi) if per_hour > OBSERVED_BIKES_PER_HOUR else (lo, mid)
    return (lo * hi) ** 0.5


def run(van_counts=VAN_COUNTS, load_hour: int = 5, calibration_nights: int = 5) -> dict:
    """load_hour: when the vans start; they work until 7:00 (5 = two hours, 0 = the whole night)."""
    import redistribution as rd
    ctx = rd.setup(load_hour)
    horizon = (7 - load_hour) * 60
    lookup = CostLookup(ctx["tables_test"])
    base = VanParams()
    starts = {d: night_state(ctx, d, base, lookup) for d in ctx["days"]}
    params = with_scale(base, calibrate_scale([starts[d] for d in ctx["days"][:calibration_nights]], base, horizon))
    print(f"calibrated time scale: {params.scale:.2f}", flush=True)
    rows, examples, by_station = [], {}, {}
    for n_vans in van_counts:
        after, nights = {}, []
        for d in ctx["days"]:
            night = _fresh(starts[d], params)
            vans = plan_night(night, n_vans, horizon)
            after[d] = {"mechanical": night.stock[:, 0], "ebike": night.stock[:, 1]}
            nights.append(summary(vans, params, horizon))
            if d == ctx["days"][0]:
                examples[n_vans] = vans
        result = rd.service(ctx, after)
        by_station[n_vans] = result["unserved_by_station"]
        rows.append({"vans": n_vans, "km_per_morning": result["km_per_morning"],
                     "unserved_per_morning": result["unserved_per_morning"],
                     **{f"unserved_{k}": v for k, v in result["unserved_by_reason"].items()},
                     **pd.DataFrame(nights).mean(numeric_only=True).drop("vans").to_dict()})
        print(f"{n_vans} vans: {result['km_per_morning']:.0f} km", flush=True)
    full = rd.service(ctx, {d: rd.apply_moves(*rd.night_plan(ctx, d), ctx["ids"]) for d in ctx["days"]})
    return {"curve": pd.DataFrame(rows), "real": rd.real_service(ctx), "no_moves": rd.service(ctx, ctx["load"]),
            "full_plan": full, "params": params, "examples": examples, "by_station": by_station, "ctx": ctx, "load_hour": load_hour}


def report(r: dict) -> str:
    p, real, none, full, curve = r["params"], r["real"], r["no_moves"], r["full_plan"], r["curve"]
    gain_full = none["km_per_morning"] - full["km_per_morning"]
    lines = [f"# Block 3: routes for N vans from {r['load_hour']}:00 to 7:00 (generated by `src/routing.py`)", "",
             f"October workdays: {real['days']}. Greedy value-per-minute heuristic plus trip reordering.", "",
             "## Time model", "",
             f"Van capacity {p.capacity} bikes (data). Trip structure from mid-range assumptions (speed {p.speed_kmh:.0f} km/h, "
             f"street factor {p.street_factor}, {p.stop_min} min per stop, {p.per_bike_s:.0f} s per bike), all scaled by "
             f"{p.scale:.2f} so that {CALIBRATION_VANS} vans move {OBSERVED_BIKES_PER_HOUR} bikes per hour, the Bicing trucks' "
             "measured pace at night.", "",
             "## Service from 7:00 to 10:00 by number of vans", "",
             f"Reference: no trucks after {r['load_hour']}:00 {none['km_per_morning']:,.0f} km; real Bicing {real['km_per_morning']:,.0f} km; "
             f"full block 2 plan {full['km_per_morning']:,.0f} km.", "",
             "| Vans | Bikes moved | Cost per morning | vs real Bicing | Gain achieved | Gain predicted | Share of the full plan's gain | No bike at all |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for row in curve.itertuples():
        share = (none["km_per_morning"] - row.km_per_morning) / gain_full if gain_full > 0 else float("nan")
        lines.append(f"| {row.vans} | {row.bikes_moved:,.0f} | {row.km_per_morning:,.0f} km | "
                     f"{row.km_per_morning / real['km_per_morning'] - 1:+.1%} | {none['km_per_morning'] - row.km_per_morning:,.0f} km | "
                     f"{row.value_m / 1000:,.0f} km | {share:.0%} | {row.unserved_no_bike_at_all:,.0f} |")
    return "\n".join(lines) + "\n"


def map_inputs(r: dict) -> dict:
    """What the interactive map needs: service by station in every scenario, the curve and one night's trips."""
    return {
        "ids": r["ctx"]["ids"].tolist(), "example_day": str(r["ctx"]["days"][0]), "nights": len(r["ctx"]["days"]),
        "km": {k: r[k]["km_per_morning"] for k in ("real", "no_moves", "full_plan")},
        "unserved": {k: r[k]["unserved_by_station"].tolist() for k in ("real", "no_moves")},
        "curve": r["curve"][["vans", "km_per_morning", "bikes_moved"]].to_dict("records"),
        "unserved_by_vans": {str(n): v.tolist() for n, v in r["by_station"].items()},
        "trips": {str(n): [[[tr.kind, tr.origin, tr.destination, tr.bikes] for tr in van.trips] for van in vans]
                  for n, vans in r["examples"].items()},
    }


if __name__ == "__main__":
    import sys
    hour = int(sys.argv[1]) if len(sys.argv) > 1 else 5     # 5: two hours before 7:00; 0: the whole night
    suffix = "" if hour == 5 else "_whole_night"
    results = run(load_hour=hour)
    results["curve"].round(3).to_csv(tl.RESULTS_DIR / f"vans_curve{suffix}.csv", index=False)
    (tl.RESULTS_DIR / f"routing{suffix}.md").write_text(report(results), encoding="utf-8")
    map_path = tl.mo.PROCESSED_DIR / f"routing{suffix}.json"     # input of src/export_demo_data.py
    map_path.write_text(json.dumps(map_inputs(results)), encoding="utf-8")
    print((tl.RESULTS_DIR / f"routing{suffix}.md").read_text(encoding="utf-8"))
