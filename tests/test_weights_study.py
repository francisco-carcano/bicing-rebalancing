import numpy as np
import pandas as pd
import pytest

import weights_study as ws


def test_distance_matrix_matches_a_known_distance():
    # One degree of latitude is about 111.2 km
    d = ws.distance_matrix(np.array([41.0, 42.0]), np.array([2.0, 2.0]))
    assert d[0, 1] == pytest.approx(111_195, rel=1e-3)
    assert d[0, 0] == pytest.approx(0, abs=1e-3)


def test_nearest_available_skips_the_station_itself_and_unavailable_ones():
    dist = np.array([[0, 100, 300], [100, 0, 250], [300, 250, 0]], dtype=float)
    flagged = np.array([[True], [False], [False]])
    available = np.array([[True], [False], [True]])
    assert ws.nearest_available(dist, flagged, available)[0, 0] == 300


def test_hourly_rates_ignore_censored_steps():
    time = pd.DatetimeIndex(pd.to_datetime(["2026-03-02 07:00", "2026-03-02 07:05", "2026-03-02 08:00"]))
    values = np.array([[2.0, 0.0, 4.0]])
    censored = np.array([[False, True, False]])
    rates = ws.hourly_rates(values, censored, time)
    assert rates.loc[0, 7] == 2.0 and rates.loc[0, 8] == 4.0


def test_transitions_need_clean_steps_on_both_sides():
    time = pd.DatetimeIndex(pd.date_range("2026-03-02 07:00", periods=10, freq="5min"))
    state = np.zeros((2, 10), dtype=bool)
    state[0, 5:] = True    # switches on at slot 5, with 3 clean steps either side
    state[1, 1:] = True    # switches on at slot 1: too close to the start
    stations, slots = ws.transitions(state, time, k=3)
    assert stations.tolist() == [0] and slots.tolist() == [5]


def test_give_up_model_follows_the_published_walking_sensitivity():
    assert ws.give_up_share(np.array([0.0]))[0] == 0
    assert ws.lost_trip_value() == pytest.approx(357.3, abs=0.5)
    assert ws.give_up_share(np.array([ws.lost_trip_value()]))[0] == pytest.approx(0.5)


def test_cost_per_rider_empty_mixes_walking_and_lost_trips():
    d = np.array([0.0, 300.0])
    cost = ws.cost_per_rider_empty(d)
    p = 1 - np.exp(-ws.WALK_BETA * 300)
    assert cost[0] == 0
    assert cost[1] == pytest.approx(p * ws.lost_trip_value() + (1 - p) * 300)


def test_shrink_replaces_thin_station_hours_with_the_network_average():
    values = pd.DataFrame({7: [100.0, 10.0]})
    counts = pd.DataFrame({7: [30, 2]})
    shrunk = ws._shrink(values, counts)
    assert shrunk.loc[0, 7] == 100.0
    assert shrunk.loc[1, 7] == pytest.approx((100 * 30 + 10 * 2) / 32)
