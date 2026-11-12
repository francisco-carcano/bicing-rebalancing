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
