import numpy as np
import pandas as pd
import pytest

import routing as rt
import target_levels as tl


def one_type_table(costs):
    """A station whose cost depends only on its mechanical bikes; capacity len(costs) - 1."""
    x_m, x_e = tl.feasible_pairs(len(costs) - 1)
    return tl.StationTable(x_m, x_e, np.array([costs[m] for m in x_m], float), np.zeros(len(x_m)))


def toy_night(params, remaining=4):
    # Station 0 has 4 spare bikes it does not need; station 1 saves 50 m per bike it receives, up to 4.
    lookup = rt.CostLookup([one_type_table([0] * 5), one_type_table([200, 150, 100, 50, 0])])
    plan = pd.DataFrame({"kind": [0], "origin": [0], "destination": [1], "bikes": [remaining]})
    dist = np.array([[0.0, 1000.0], [1000.0, 0.0]])
    return rt.Night(np.array([[4.0, 0], [0.0, 0]]), np.zeros((2, 2)), lookup, plan, dist, params)


def test_cost_lookup_clips_to_the_table():
    lookup = rt.CostLookup([one_type_table([9, 8, 7])])
    assert lookup.cost(np.array([0, 0]), np.array([1, 10]), np.array([0, 0])).tolist() == [8, 7]


def test_greedy_moves_the_valuable_bikes_when_time_allows():
    night = toy_night(rt.VanParams())
    vans = rt.plan_night(night, 1)
    assert sum(t.bikes for t in vans[0].trips) == 4
    assert sum(t.value for t in vans[0].trips) == pytest.approx(200)
    assert night.stock[:, 0].tolist() == [0, 4]


def test_greedy_stops_when_no_trip_fits_before_seven():
    night = toy_night(rt.VanParams(scale=100.0))      # every trip takes hours
    assert rt.plan_night(night, 1)[0].trips == []


def test_trip_time_adds_driving_and_handling():
    p = rt.VanParams(speed_kmh=30, street_factor=1.0, stop_min=2, per_bike_s=30)
    minutes = toy_night(p).trip_minutes(None, np.array([0]), np.array([4]))[0]
    assert minutes == pytest.approx(2 * (2 + 2) + 1000 / 500)   # two stops with 4 bikes, 1 km at 30 km/h


def test_reordering_trips_shortens_empty_driving():
    night = toy_night(rt.VanParams())
    night.dist = np.array([[0.0, 100, 5000], [100, 0, 5000], [5000, 5000, 0]])
    near, far = rt.Trip(0, 0, 1, 1, 1.0), rt.Trip(0, 2, 2, 1, 1.0)
    van = rt.Van(trips=[near, far, near])
    before = rt.route_minutes(van.trips, night)
    rt.improve_order(van, night)
    assert rt.route_minutes(van.trips, night) < before
