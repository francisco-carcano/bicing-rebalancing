"""Block 2: which bikes to move from where to where, so the stations reach their targets.

At 5:00 the trucks load. Riders keep moving bikes until 7:00, so the 5:00 target is the 7:00
target (block 1) minus each station's expected net flow from 5:00 to 7:00. Each station then has
a surplus o_i or a deficit u_j of each bike type, and a transportation problem per type,

    min  sum_ij D_ij y_ij   s.t.  sum_j y_ij = o_i,  sum_i y_ij = u_j,  y_ij >= 0,

finds the moves that cover the deficits with the fewest bike-metres. Its constraint matrix is
totally unimodular, so with integer surpluses and deficits the LP optimum is already integer.
If rounding leaves surplus and deficit totals slightly apart, a zero-cost dummy station absorbs
the difference (bikes that stay put, or a deficit left open), which keeps the structure intact.

Usage: python src/redistribution.py   (writes results/redistribution.md)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

import demand as dm
import mornings as mo
import target_levels as tl
import weights_study as ws

LOAD_HOUR = 5
TYPES = ("mechanical", "ebike")


def transport(supply: np.ndarray, demand: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """Optimal shipment matrix (len(supply), len(demand)). Unequal totals go to a dummy at zero cost."""
    supply, demand = np.asarray(supply, float), np.asarray(demand, float)
    gap = supply.sum() - demand.sum()
    cost = np.asarray(dist, float)
    if gap > 0:      # more surplus than deficit: the dummy destination keeps the extra bikes in place
        demand, cost = np.append(demand, gap), np.c_[cost, np.zeros(len(supply))]
    elif gap < 0:    # more deficit than surplus: the dummy origin leaves part of the deficit open
        supply, cost = np.append(supply, -gap), np.r_[cost, np.zeros((1, cost.shape[1]))]
    n_s, n_d = cost.shape
    rows = np.r_[np.repeat(np.arange(n_s), n_d), n_s + np.tile(np.arange(n_d), n_s)]
    cols = np.r_[np.arange(n_s * n_d), np.arange(n_s * n_d)]
    a_eq = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n_s + n_d, n_s * n_d)).tocsr()
    res = linprog(cost.ravel(), A_eq=a_eq, b_eq=np.r_[supply, demand], bounds=(0, None), method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    return res.x.reshape(n_s, n_d)[: len(supply) - (gap < 0), : len(demand) - (gap > 0)]


def plan_moves(stock: dict[str, np.ndarray], target: dict[str, np.ndarray], dist: np.ndarray,
               station_id: np.ndarray) -> pd.DataFrame:
    """List of moves (type, origin, destination, bikes, metres) that takes `stock` towards `target`."""
    moves = []
    for k in TYPES:
        diff = stock[k] - target[k]
        origins, destinations = np.flatnonzero(diff > 0), np.flatnonzero(diff < 0)
        if len(origins) == 0 or len(destinations) == 0:
            continue
        y = transport(diff[origins], -diff[destinations], dist[np.ix_(origins, destinations)])
        for a, b in zip(*np.nonzero(y > 1e-9)):
            i, j = origins[a], destinations[b]
            moves.append({"type": k, "origin": station_id[i], "destination": station_id[j], "bikes": y[a, b], "metres": dist[i, j]})
    return pd.DataFrame(moves, columns=["type", "origin", "destination", "bikes", "metres"])


def apply_moves(stock: dict[str, np.ndarray], moves: pd.DataFrame, station_id: np.ndarray) -> dict[str, np.ndarray]:
    after = {k: v.copy() for k, v in stock.items()}
    pos = {s: n for n, s in enumerate(station_id)}
    for mv in moves.itertuples():
        after[mv.type][pos[mv.origin]] -= mv.bikes
        after[mv.type][pos[mv.destination]] += mv.bikes
    return after


def expected_net(m: mo.Mornings, start_hour: int, end_hour: int) -> dict[str, np.ndarray]:
    """Mean net change per station and type caused by riders between two hours.

    Uses the flows that happened (trucks removed), not the filled-in demand of demand.build():
    a pickup that never took place does not change the stock."""
    f = mo.flows(m)
    begin = m.time - pd.Timedelta(minutes=mo.SLOT_MINUTES)
    window = (begin.hour >= start_hour) & (begin.hour < end_hour)
    clock = np.asarray(begin.hour * 60 + begin.minute)[window]
    out = {}
    for k in TYPES:
        net = pd.DataFrame((f[f"in_{k}"] - f[f"out_{k}"])[:, window].T, index=clock)
        out[k] = net.groupby(level=0).mean().sum().to_numpy()   # mean of each clock step, then added up
    return out


def complete_days(days: list, stock: np.ndarray, min_share: float = 0.5) -> list:
    """Days whose snapshot exists: at least `min_share` of the stations report a stock."""
    return [d for n, d in enumerate(days) if np.mean(~np.isnan(stock[:, n])) >= min_share]


def load_targets(tables, capacity: np.ndarray, fleet_at_load: dict[str, float],
                 net: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Targets at loading time: the 7:00 optimum for the bikes expected to be docked at 7:00,
    minus the expected net flow until 7:00, rounded and kept within each station's docks."""
    at_7 = {k: fleet_at_load[k] + net[k].sum() for k in TYPES}
    x = tl.optimise(tables, int(round(at_7["mechanical"])), int(round(at_7["ebike"])))["x"]
    cap = np.nan_to_num(capacity)
    m = np.clip(np.round(x[:, 0] - net["mechanical"]), 0, cap)
    e = np.clip(np.round(x[:, 1] - net["ebike"]), 0, cap - m)
    return {"mechanical": m, "ebike": e}


def forward(stock: dict[str, np.ndarray], capacity: np.ndarray, sc: dm.Scenarios, day: int) -> dict[str, np.ndarray]:
    """Stock after riders' flows of one scenario day (no costs needed)."""
    out = {k: np.full(len(capacity), np.nan) for k in TYPES}
    zero = np.zeros(len(sc.hour))
    for i in range(len(capacity)):
        if np.isnan(capacity[i]) or np.isnan(stock["mechanical"][i]) or np.isnan(stock["ebike"][i]):
            continue
        cap = max(capacity[i], stock["mechanical"][i] + stock["ebike"][i])
        final = {}
        tl.simulate(np.array([stock["mechanical"][i]]), np.array([stock["ebike"][i]]), cap,
                    {n: f[i, [day]] for n, f in sc.flows.items()}, zero, zero, final=final)
        out["mechanical"][i], out["ebike"][i] = final["mechanical"][0, 0], final["ebike"][0, 0]
    return out


def _align(values: np.ndarray, from_ids: np.ndarray, to_ids: np.ndarray) -> np.ndarray:
    return pd.Series(values, index=from_ids).reindex(to_ids).to_numpy(float)


def setup(load_hour: int = LOAD_HOUR) -> dict:
    """Everything the October nights need: training tables and flows, test scenarios and stock.
    load_hour: when the vans start (5 = the two hours before 7:00; 0 = the whole night)."""
    weights = pd.read_csv(tl.RESULTS_DIR / "station_weights.csv")
    stations = pd.read_csv(mo.PROCESSED_DIR / "stations.csv", index_col="station_id")

    train, _ = mo.load_clean(mo.TRAIN_MONTHS, first_hour=load_hour)
    sc_peak = dm.build(train)
    capacity = tl.usable_capacity(train)
    c_empty, c_full = tl.rider_costs(sc_peak.station_id, sc_peak.hour, weights)
    tables = tl.cost_tables(sc_peak, capacity, c_empty, c_full)
    net = expected_net(train, load_hour, 7)

    test, _ = mo.load_clean(mo.TEST_MONTHS, first_hour=load_hour)
    ids = test.station_id
    sc_early, sc_late = dm.build(test, load_hour, 7), dm.build(test, 7, 10)
    load_days, load_m, load_e = tl.stock_at(test, load_hour, 0)
    peak_days, peak_m, peak_e = tl.stock_at(test, 7, 0)
    usable = set(complete_days(load_days, load_m)) & set(complete_days(peak_days, peak_m))
    days = [d for d in sc_late.days if d in sc_early.days and d in usable]
    late_pos = [sc_late.days.index(d) for d in days]
    sc_late = dm.Scenarios(ids, days, sc_late.hour, {n: f[:, late_pos] for n, f in sc_late.flows.items()}, {})
    train_pos = {s: n for n, s in enumerate(sc_peak.station_id)}
    return {
        "load_hour": load_hour, "ids": ids, "days": days, "train_ids": sc_peak.station_id, "tables": tables, "capacity": capacity, "net": net,
        "tables_test": [tables[train_pos[s]] if s in train_pos else None for s in ids],
        "net_test": {k: np.nan_to_num(_align(v, sc_peak.station_id, ids)) for k, v in net.items()},
        "sc_early": sc_early, "early_pos": [sc_early.days.index(d) for d in days], "sc_late": sc_late,
        "test_capacity": tl.usable_capacity(test),
        "rider_costs": tl.rider_costs(ids, sc_late.hour, weights),
        "dist": ws.distance_matrix(stations.loc[ids, "lat"].to_numpy(), stations.loc[ids, "lon"].to_numpy()),
        "load": {d: {"mechanical": load_m[:, load_days.index(d)], "ebike": load_e[:, load_days.index(d)]} for d in days},
        "peak": {d: {"mechanical": peak_m[:, peak_days.index(d)], "ebike": peak_e[:, peak_days.index(d)]} for d in days},
    }


def night_plan(ctx: dict, day) -> tuple[dict, pd.DataFrame]:
    """Stock at loading time (NaN as 0) and the block 2 moves for one night."""
    stock = ctx["load"][day]
    fleet = {k: float(np.nansum(stock[k])) for k in TYPES}
    target_train = load_targets(ctx["tables"], ctx["capacity"], fleet, ctx["net"])
    target = {k: np.nan_to_num(_align(v, ctx["train_ids"], ctx["ids"])) for k, v in target_train.items()}
    closed = np.isnan(stock["mechanical"]) | np.isnan(stock["ebike"])   # out of service: nothing to move there
    clean = {k: np.nan_to_num(stock[k]) for k in TYPES}
    for k in TYPES:
        target[k][closed] = clean[k][closed] = 0
    return clean, plan_moves(clean, target, ctx["dist"], ctx["ids"])


def in_use(ctx: dict, day) -> np.ndarray:
    """Stations open both when the vans start and at 7:00, so every scenario scores the same ones."""
    return ~np.isnan(sum(ctx[moment][day][k] for moment in ("load", "peak") for k in TYPES))


def service(ctx: dict, starts_at_load: dict) -> dict:
    """Simulate each night from its stock at loading time to 7:00, then score 7:00-10:00.
    starts_at_load: day -> {type: stock}; days missing from it are skipped."""
    starts = {k: np.full((len(ctx["ids"]), len(ctx["days"])), np.nan) for k in TYPES}
    for n, d in enumerate(ctx["days"]):
        if d in starts_at_load:
            start = {k: np.where(in_use(ctx, d), starts_at_load[d][k], np.nan) for k in TYPES}
            at_7 = forward(start, ctx["test_capacity"], ctx["sc_early"], ctx["early_pos"][n])
            for k in TYPES:
                starts[k][:, n] = at_7[k]
    return tl.evaluate(ctx["sc_late"], ctx["test_capacity"], *ctx["rider_costs"], starts["mechanical"], starts["ebike"])


def real_service(ctx: dict) -> dict:
    starts = {k: np.stack([np.where(in_use(ctx, d), ctx["peak"][d][k], np.nan) for d in ctx["days"]], axis=1)
              for k in TYPES}
    return tl.evaluate(ctx["sc_late"], ctx["test_capacity"], *ctx["rider_costs"], starts["mechanical"], starts["ebike"])


def run() -> dict:
    ctx = setup()
    nights, no_moves, full_plan = [], {}, {}
    for d in ctx["days"]:
        clean, moves = night_plan(ctx, d)
        no_moves[d], full_plan[d] = ctx["load"][d], apply_moves(clean, moves, ctx["ids"])
        nights.append({"day": d, "bikes_moved": moves["bikes"].sum(),
                       "mechanical_moved": moves.loc[moves["type"] == "mechanical", "bikes"].sum(),
                       "ebike_moved": moves.loc[moves["type"] == "ebike", "bikes"].sum(),
                       "bike_km": (moves["bikes"] * moves["metres"]).sum() / 1000,
                       "origin_stations": moves["origin"].nunique(), "destination_stations": moves["destination"].nunique(),
                       "integer": bool(np.allclose(moves["bikes"], np.round(moves["bikes"])))})
    return {"nights": pd.DataFrame(nights),
            "service": {"real": real_service(ctx), "no_moves": service(ctx, no_moves), "plan": service(ctx, full_plan)}}


def report(r: dict) -> str:
    nights, s = r["nights"], r["service"]
    mean = nights.mean(numeric_only=True)
    lines = ["# Block 2: moves from 5:00 to reach the targets (generated by `src/redistribution.py`)", "",
             f"October workdays with data at 5:00 and 7:00: {len(nights)}. Distances are straight lines between stations.", "",
             "## Moves needed per night (average)", "",
             f"- Bikes to move: {mean['bikes_moved']:,.0f} ({mean['mechanical_moved']:,.0f} mechanical, {mean['ebike_moved']:,.0f} e-bikes).",
             f"- Bike-km: {mean['bike_km']:,.0f} km, {mean['bike_km'] / mean['bikes_moved'] * 1000:,.0f} m per bike on average.",
             f"- Stations giving bikes: {mean['origin_stations']:.0f}; receiving: {mean['destination_stations']:.0f}.",
             f"- LP solutions that came out integer without asking: {nights['integer'].mean():.0%} of nights.", "",
             "## Service from 7:00 to 10:00", "",
             "Riders' flows from 5:00 to 7:00 are simulated with each October day's demand.", "",
             "| Stations at 7:00 | Cost per morning | Riders without service | No bike at all | Wanted e-bike, only mechanical | No free dock |",
             "| --- | --- | --- | --- | --- | --- |"]
    labels = {"real": "Real (Bicing, incl. its own trucks)", "no_moves": "No moves after 5:00", "plan": "Our plan, fully executed"}
    for key, label in labels.items():
        v = s[key]
        rs = v["unserved_by_reason"]
        lines.append(f"| {label} | {v['km_per_morning']:,.0f} km | {v['unserved_per_morning']:,.0f} | {rs['no_bike_at_all']:,.0f} | "
                     f"{rs['wanted_ebike_only_mechanical']:,.0f} | {rs['no_free_dock']:,.0f} |")
    lines += ["", f"Change of our plan vs real: {s['plan']['km_per_morning'] / s['real']['km_per_morning'] - 1:+.0%} cost."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    results = run()
    results["nights"].round(2).to_csv(tl.RESULTS_DIR / "redistribution_nights.csv", index=False)
    (tl.RESULTS_DIR / "redistribution.md").write_text(report(results), encoding="utf-8")
    print((tl.RESULTS_DIR / "redistribution.md").read_text(encoding="utf-8"))
