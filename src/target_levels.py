"""Block 1: how many mechanical bikes and e-bikes each station should hold at 7:00.

For each station i and every starting pair (x_m, x_e) that fits in its usable capacity Q_i, the
expected morning cost is simulated over the real workdays (sample average approximation):

    F_i(x_m, x_e) = mean over days of  sum over steps [ c_empty(i,h) * riders without a bike
                                                       + c_full(i,h) * riders without a dock ]

A rider wanting a mechanical bike takes an e-bike if there is no mechanical one; not the other
way round (decision 1-b). The city-wide problem

    min sum_i F_i(x_i)   s.t.   sum_i x_m,i = B_m,   sum_i x_e,i = B_e,   x_m,i + x_e,i <= Q_i

is solved with Lagrange multipliers: for prices (mu_m, mu_e) each station picks its best pair on
its own; the prices are bisected until the totals match, and a greedy repair fixes the last few
bikes. The dual value gives a lower bound, so the remaining gap to the true optimum is known.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import demand as dm
import mornings as mo

RESULTS_DIR = mo.ROOT / "results"
REASONS = ("no_bike_at_all", "wanted_ebike_only_mechanical", "no_free_dock")


@dataclass
class StationTable:
    """Expected cost of one station for every feasible starting pair."""
    x_m: np.ndarray
    x_e: np.ndarray
    cost: np.ndarray        # metres per morning
    unserved: np.ndarray    # riders without a bike or a dock per morning


def feasible_pairs(capacity: int) -> tuple[np.ndarray, np.ndarray]:
    x_m, x_e = np.meshgrid(np.arange(capacity + 1), np.arange(capacity + 1), indexing="ij")
    keep = x_m + x_e <= capacity
    return x_m[keep], x_e[keep]


def simulate(x_m: np.ndarray, x_e: np.ndarray, capacity: float, flows: dict[str, np.ndarray],
             c_empty: np.ndarray, c_full: np.ndarray, switch: str = "mech_to_ebike",
             reasons: dict | None = None, final: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Cost and unserved riders for each starting pair (rows) on each day (columns).

    flows: name -> (days, steps); c_empty / c_full: (steps,) cost per affected rider.
    capacity: a number, or one per starting pair.
    switch: 'none', 'mech_to_ebike' (default) or 'both' ways.
    reasons: if a dict is given, it is filled with unserved riders split by REASONS.
    final: if a dict is given, it receives the stock left at the end ('mechanical', 'ebike').
    """
    s_m = np.repeat(x_m[:, None].astype(np.float64), flows["out_mechanical"].shape[0], axis=1)
    s_e = np.repeat(x_e[:, None].astype(np.float64), flows["out_mechanical"].shape[0], axis=1)
    capacity = np.broadcast_to(np.asarray(capacity, dtype=np.float64), x_m.shape)[:, None]
    cost, unserved = np.zeros_like(s_m), np.zeros_like(s_m)
    for t in range(flows["out_mechanical"].shape[1]):
        want_m, want_e = flows["out_mechanical"][:, t], flows["out_ebike"][:, t]
        take_m, take_e = np.minimum(s_m, want_m), np.minimum(s_e, want_e)
        s_m, s_e = s_m - take_m, s_e - take_e
        left_m, left_e = want_m - take_m, want_e - take_e
        if switch in ("mech_to_ebike", "both"):
            swap = np.minimum(s_e, left_m)
            s_e, left_m = s_e - swap, left_m - swap
        if switch == "both":
            swap = np.minimum(s_m, left_e)
            s_m, left_e = s_m - swap, left_e - swap
        back_m, back_e = flows["in_mechanical"][:, t], flows["in_ebike"][:, t]
        back = back_m + back_e
        docked = np.minimum(capacity - s_m - s_e, back)
        share_m = np.divide(back_m, back, out=np.zeros_like(back), where=back > 0)
        s_m, s_e = s_m + docked * share_m, s_e + docked * (1 - share_m)
        no_bike, no_dock = left_m + left_e, back - docked
        cost += c_empty[t] * no_bike + c_full[t] * no_dock
        unserved += no_bike + no_dock
        if reasons is not None:
            only_mechanical = np.where(s_m > 0, left_e, 0.0)   # wanted an e-bike, only mechanical ones left
            for name, value in zip(REASONS, (no_bike - only_mechanical, only_mechanical, no_dock)):
                reasons[name] = reasons.get(name, 0) + value
    if final is not None:
        final["mechanical"], final["ebike"] = s_m, s_e
    return cost, unserved


def usable_capacity(m: mo.Mornings) -> np.ndarray:
    """Median of bikes + free docks at 6:45: docks that actually work."""
    at = (m.time.hour == 6) & (m.time.minute == 45)
    return np.floor(np.nanmedian(m.bikes[:, at] + m.docks[:, at], axis=1))


def fleet_at(m: mo.Mornings, hour: int = 6, minute: int = 45) -> tuple[float, float]:
    at = (m.time.hour == hour) & (m.time.minute == minute)
    return (float(np.median(np.nansum(m.mechanical[:, at], axis=0))),
            float(np.median(np.nansum(m.ebike[:, at], axis=0))))


def rider_costs(station_id: np.ndarray, step_hours: np.ndarray, weights: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(stations, steps) cost per rider without a bike and without a dock, from the weights study."""
    w = weights.set_index(["station_id", "hour"])
    def table(column):
        wide = w[column].unstack("hour").reindex(station_id)
        wide = wide.fillna(wide.median())
        return wide[step_hours].to_numpy()
    return table("cost_per_rider_empty_m"), table("cost_per_rider_full_m")


def cost_tables(sc: dm.Scenarios, capacity: np.ndarray, c_empty: np.ndarray, c_full: np.ndarray,
                switch: str = "mech_to_ebike") -> list[StationTable | None]:
    tables = []
    for i in range(len(sc.station_id)):
        if np.isnan(capacity[i]) or capacity[i] < 1:
            tables.append(None)
            continue
        x_m, x_e = feasible_pairs(int(capacity[i]))
        flows = {k: v[i] for k, v in sc.flows.items()}
        cost, unserved = simulate(x_m, x_e, capacity[i], flows, c_empty[i], c_full[i], switch)
        tables.append(StationTable(x_m, x_e, cost.mean(axis=1), unserved.mean(axis=1)))
    return tables


def best_response(tables: list[StationTable | None], mu_m: float, mu_e: float) -> np.ndarray:
    """Each station's best pair when bikes have prices mu_m, mu_e. Returns (stations, 2)."""
    out = np.zeros((len(tables), 2), dtype=int)
    for i, tb in enumerate(tables):
        if tb is not None:
            k = np.argmin(tb.cost + mu_m * tb.x_m + mu_e * tb.x_e)
            out[i] = tb.x_m[k], tb.x_e[k]
    return out


def dual_value(tables: list[StationTable | None], mu_m: float, mu_e: float, b_m: float, b_e: float) -> float:
    """Lagrangian dual: a lower bound on the optimal total cost."""
    total = sum((tb.cost + mu_m * tb.x_m + mu_e * tb.x_e).min() for tb in tables if tb is not None)
    return float(total - mu_m * b_m - mu_e * b_e)


def _bisect_price(tables, other_price, b_target, which, lo=-2000.0, hi=2000.0, iters=40) -> float:
    """Price for one bike type that makes the stations ask for b_target bikes of that type."""
    for _ in range(iters):
        mid = (lo + hi) / 2
        mu = (mid, other_price) if which == 0 else (other_price, mid)
        asked = best_response(tables, *mu)[:, which].sum()
        lo, hi = (mid, hi) if asked > b_target else (lo, mid)
    return (lo + hi) / 2


def lagrange_prices(tables, b_m: float, b_e: float, rounds: int = 8) -> tuple[float, float]:
    mu_m = mu_e = 0.0
    for _ in range(rounds):
        mu_m = _bisect_price(tables, mu_e, b_m, which=0)
        mu_e = _bisect_price(tables, mu_m, b_e, which=1)
    return mu_m, mu_e


def _cost_of(tb: StationTable, x_m: int, x_e: int) -> float:
    hit = np.flatnonzero((tb.x_m == x_m) & (tb.x_e == x_e))
    return float(tb.cost[hit[0]]) if len(hit) else np.inf


def repair(tables, x: np.ndarray, b_m: int, b_e: int) -> np.ndarray:
    """Adds or removes single bikes where it costs least until both totals are met exactly."""
    x = x.copy()
    for which, target in ((0, b_m), (1, b_e)):
        while x[:, which].sum() != target:
            step = 1 if x[:, which].sum() < target else -1
            best, best_delta = None, np.inf
            for i, tb in enumerate(tables):
                if tb is None:
                    continue
                new = x[i].copy()
                new[which] += step
                if new[which] < 0:
                    continue
                delta = _cost_of(tb, *new) - _cost_of(tb, *x[i])
                if delta < best_delta:
                    best, best_delta = i, delta
            if best is None:
                raise ValueError("No feasible way to place the fleet in the available docks")
            x[best, which] += step
    return x


def total_cost(tables, x: np.ndarray) -> float:
    return float(sum(_cost_of(tb, *x[i]) for i, tb in enumerate(tables) if tb is not None))


def optimise(tables, b_m: int, b_e: int) -> dict:
    mu_m, mu_e = lagrange_prices(tables, b_m, b_e)
    x = repair(tables, best_response(tables, mu_m, mu_e), b_m, b_e)
    primal, dual = total_cost(tables, x), dual_value(tables, mu_m, mu_e, b_m, b_e)
    return {"x": x, "mu_m": mu_m, "mu_e": mu_e, "cost": primal, "lower_bound": dual,
            "gap": (primal - dual) / primal if primal else 0.0}


def axis_convexity(tables) -> float:
    """Share of stations whose cost is convex along each bike type's axis (second differences >= 0)."""
    ok, n = 0, 0
    for tb in tables:
        if tb is None:
            continue
        n += 1
        frame = pd.DataFrame({"m": tb.x_m, "e": tb.x_e, "c": tb.cost}).pivot(index="m", columns="e", values="c")
        d2_m = np.diff(frame.to_numpy(), 2, axis=0)
        d2_e = np.diff(frame.to_numpy(), 2, axis=1)
        tol = 1e-6 * max(1.0, float(np.nanmax(np.abs(frame.to_numpy()))))
        ok += bool(np.all(np.nan_to_num(d2_m, nan=0) >= -tol) and np.all(np.nan_to_num(d2_e, nan=0) >= -tol))
    return ok / n


FLEET_FACTORS = (0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4)


def stock_at(m: mo.Mornings, hour: int = 7, minute: int = 0) -> tuple[list, np.ndarray, np.ndarray]:
    """Real mechanical and e-bike stock at a given time on each day: (days, (stations, days) x2)."""
    at = (m.time.hour == hour) & (m.time.minute == minute)
    return list(np.asarray(m.time.date)[at]), m.mechanical[:, at], m.ebike[:, at]


def evaluate(sc: dm.Scenarios, capacity: np.ndarray, c_empty: np.ndarray, c_full: np.ndarray,
             start_m: np.ndarray, start_e: np.ndarray) -> dict:
    """Cost and unserved riders per morning when each station starts each day from the given stock.
    start_m / start_e: (stations, days) aligned with sc.days; NaN starts are skipped. If the real
    stock exceeds the usable capacity (a dock fixed overnight), that day uses the real stock as cap."""
    cost = unserved = 0.0
    by_reason = dict.fromkeys(REASONS, 0.0)
    by_station = np.zeros(len(sc.station_id))
    counted = np.zeros(len(sc.days), dtype=bool)
    for i in range(len(sc.station_id)):
        days = np.flatnonzero(~np.isnan(start_m[i]) & ~np.isnan(start_e[i]))
        if np.isnan(capacity[i]) or len(days) == 0:
            continue
        x_m, x_e = start_m[i, days], start_e[i, days]
        flows = {k: v[i, days] for k, v in sc.flows.items()}
        reasons = {}
        c, u = simulate(x_m, x_e, np.maximum(capacity[i], x_m + x_e), flows, c_empty[i], c_full[i], reasons=reasons)
        cost += np.trace(c)          # row k = start of day k, column k = demand of day k
        unserved += np.trace(u)
        by_station[i] = np.trace(u)
        for name in REASONS:
            by_reason[name] += np.trace(reasons[name])
        counted[days] = True
    n = counted.sum()
    return {"km_per_morning": cost / n / 1000, "unserved_per_morning": unserved / n, "days": int(n),
            "unserved_by_station": by_station / n,
            "unserved_by_reason": {k: v / n for k, v in by_reason.items()},
            "demand_per_morning": {k: float(v[:, counted].sum() / n) for k, v in sc.flows.items()}}


def fleet_curve(tables, b_m: float, b_e: float) -> pd.DataFrame:
    rows = []
    for factor in FLEET_FACTORS:
        res = optimise(tables, int(round(b_m * factor)), int(round(b_e * factor)))
        rows.append({"fleet_factor": factor, "mechanical": int(round(b_m * factor)), "ebike": int(round(b_e * factor)),
                     "cost_km_per_morning": res["cost"] / 1000, "mu_mechanical_m": res["mu_m"],
                     "mu_ebike_m": res["mu_e"], "gap": res["gap"]})
    return pd.DataFrame(rows)


def run() -> dict:
    weights = pd.read_csv(RESULTS_DIR / "station_weights.csv")
    train, _ = mo.load_clean(mo.TRAIN_MONTHS)
    sc = dm.build(train)
    capacity = usable_capacity(train)
    c_empty, c_full = rider_costs(sc.station_id, sc.hour, weights)
    tables = cost_tables(sc, capacity, c_empty, c_full)
    b_m, b_e = fleet_at(train)
    plan = optimise(tables, int(round(b_m)), int(round(b_e)))

    test, _ = mo.load_clean(mo.TEST_MONTHS)
    sc_test = dm.build(test)
    test_capacity = usable_capacity(test)
    tc_empty, tc_full = rider_costs(sc_test.station_id, sc_test.hour, weights)
    days, at_m, at_e = stock_at(test)
    real_m = np.full((len(sc_test.station_id), len(sc_test.days)), np.nan)
    real_e = real_m.copy()
    for k, d in enumerate(sc_test.days):   # a day without a 7:00 snapshot (e.g. 6 Oct) stays NaN
        if d in days:
            real_m[:, k], real_e[:, k] = at_m[:, days.index(d)], at_e[:, days.index(d)]
    keep = ~np.all(np.isnan(real_m), axis=0)
    sc_test = dm.Scenarios(sc_test.station_id, [d for d, k in zip(sc_test.days, keep) if k], sc_test.hour,
                           {n: f[:, keep] for n, f in sc_test.flows.items()}, sc_test.filled_share)
    real_m, real_e = real_m[:, keep], real_e[:, keep]
    tb_m, tb_e = fleet_at(test)
    test_plan = optimise(tables, int(round(tb_m)), int(round(tb_e)))   # same bikes the Bicing had in October
    target = pd.DataFrame(test_plan["x"], index=sc.station_id, columns=["m", "e"]).reindex(sc_test.station_id)
    target_m = np.minimum(target["m"].to_numpy(float), test_capacity)
    target_e = np.minimum(target["e"].to_numpy(float), test_capacity - target_m)
    in_use = np.where(np.isnan(real_m) | np.isnan(real_e), np.nan, 1.0)   # same stations in both cases
    validation = {
        "real_7am_stock": evaluate(sc_test, test_capacity, tc_empty, tc_full, real_m, real_e),
        "model_targets": evaluate(sc_test, test_capacity, tc_empty, tc_full,
                                  target_m[:, None] * in_use, target_e[:, None] * in_use),
    }
    return {"sc": sc, "capacity": capacity, "tables": tables, "fleet": (b_m, b_e), "plan": plan,
            "convex_share": axis_convexity(tables), "curve": fleet_curve(tables, b_m, b_e),
            "test_fleet": (tb_m, tb_e), "validation": validation,
            "test_real_mean": (np.nanmean(np.nansum(real_m, 0)), np.nanmean(np.nansum(real_e, 0)))}


def report(r: dict) -> str:
    p, v = r["plan"], r["validation"]
    real, model = v["real_7am_stock"], v["model_targets"]
    lines = ["# Block 1: target stock per station at 7:00 (generated by `src/target_levels.py`)", "",
             f"Training: {len(r['sc'].days)} workday mornings. Fleet to place: {r['fleet'][0]:.0f} mechanical bikes "
             f"and {r['fleet'][1]:.0f} e-bikes (median docked at 6:45). Usable docks: {np.nansum(r['capacity']):.0f}.", "",
             "## Optimal placement", "",
             f"- Expected cost of a morning: {p['cost'] / 1000:,.1f} km walked-equivalent (training days).",
             f"- Lagrange lower bound: {p['lower_bound'] / 1000:,.1f} km, gap {p['gap']:.2%}.",
             f"- Shadow price of one more bike: mechanical {p['mu_m']:.0f} m, e-bike {p['mu_e']:.0f} m per morning.",
             f"- Stations whose cost is convex along both bike axes: {r['convex_share']:.0%}.", "",
             "## Out-of-sample check: October workdays", "",
             f"Same fleet as the Bicing had in October ({r['test_fleet'][0]:.0f} mechanical, {r['test_fleet'][1]:.0f} e-bikes "
             "at 6:45), October demand, no trucks after 7:00 in either case.", "",
             "| Start at 7:00 | Cost per morning | Riders without a bike or dock | Mornings |", "| --- | --- | --- | --- |",
             f"| Real stock (what the Bicing did) | {real['km_per_morning']:,.1f} km | {real['unserved_per_morning']:,.0f} | {real['days']} |",
             f"| Model targets | {model['km_per_morning']:,.1f} km | {model['unserved_per_morning']:,.0f} | {model['days']} |",
             f"| Change | {model['km_per_morning'] / real['km_per_morning'] - 1:+.0%} | "
             f"{model['unserved_per_morning'] / real['unserved_per_morning'] - 1:+.0%} | |", "",
             "### Riders without service, by reason (per morning)", "",
             "| Reason | Real stock | Model targets |", "| --- | --- | --- |"]
    labels = {"no_bike_at_all": "Station had no bike at all",
              "wanted_ebike_only_mechanical": "Wanted an e-bike, only mechanical bikes left",
              "no_free_dock": "No free dock to return the bike"}
    for key, label in labels.items():
        lines.append(f"| {label} | {real['unserved_by_reason'][key]:,.0f} | {model['unserved_by_reason'][key]:,.0f} |")
    demand = real["demand_per_morning"]
    lines += ["", f"October demand per morning, 7-10h: {demand['out_ebike']:,.0f} e-bike and "
              f"{demand['out_mechanical']:,.0f} mechanical pickups, {demand['in_ebike'] + demand['in_mechanical']:,.0f} returns.", "",
              "## Fleet size curve", "",
             "| Fleet vs today | Mechanical | E-bikes | Cost per morning | Value of one more mechanical | Value of one more e-bike |",
             "| --- | --- | --- | --- | --- | --- |"]
    for row in r["curve"].itertuples():
        lines.append(f"| {row.fleet_factor:.0%} | {row.mechanical:,} | {row.ebike:,} | {row.cost_km_per_morning:,.1f} km | "
                     f"{row.mu_mechanical_m:.0f} m | {row.mu_ebike_m:.0f} m |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    results = run()
    RESULTS_DIR.mkdir(exist_ok=True)
    pd.DataFrame(results["plan"]["x"], index=pd.Index(results["sc"].station_id, name="station_id"),
                 columns=["target_mechanical", "target_ebike"]).assign(usable_docks=results["capacity"]).to_csv(
        RESULTS_DIR / "targets_7am.csv")
    results["curve"].round(4).to_csv(RESULTS_DIR / "fleet_curve.csv", index=False)
    (RESULTS_DIR / "target_levels.md").write_text(report(results), encoding="utf-8")
    print((RESULTS_DIR / "target_levels.md").read_text(encoding="utf-8"))
