import numpy as np
import pytest

import redistribution as rd


def test_transport_finds_the_cheapest_balanced_plan_with_integer_flows():
    # Two origins (3 and 2 spare bikes), two destinations (needing 4 and 1).
    dist = np.array([[1.0, 10.0], [2.0, 1.0]])
    y = rd.transport(np.array([3, 2]), np.array([4, 1]), dist)
    assert y.sum(axis=1).tolist() == [3, 2] and y.sum(axis=0).tolist() == [4, 1]
    assert (y * dist).sum() == pytest.approx(3 * 1 + 1 * 2 + 1 * 1)
    assert np.allclose(y, np.round(y))          # total unimodularity: the LP optimum is integer


def test_transport_leaves_extra_surplus_in_place():
    y = rd.transport(np.array([5]), np.array([2]), np.array([[300.0]]))
    assert y.tolist() == [[2.0]]


def test_transport_leaves_part_of_a_larger_deficit_open():
    y = rd.transport(np.array([2]), np.array([3, 4]), np.array([[100.0, 50.0]]))
    assert y.sum() == 2 and y[0, 1] == 2        # the closer destination gets the bikes


def test_plan_and_apply_moves_reach_the_target():
    ids = np.array([10, 20, 30])
    dist = np.array([[0, 100, 900], [100, 0, 800], [900, 800, 0]], float)
    stock = {"mechanical": np.array([5.0, 0, 1]), "ebike": np.array([0.0, 2, 0])}
    target = {"mechanical": np.array([2.0, 2, 2]), "ebike": np.array([1.0, 1, 0])}
    moves = rd.plan_moves(stock, target, dist, ids)
    after = rd.apply_moves(stock, moves, ids)
    assert np.allclose(after["mechanical"], target["mechanical"]) and np.allclose(after["ebike"], target["ebike"])
    assert set(moves["type"]) == {"mechanical", "ebike"}


def test_expected_net_uses_flows_that_happened_not_filled_demand():
    import pandas as pd
    import mornings as mo
    time = pd.DatetimeIndex(pd.date_range("2026-03-02 05:00", periods=4, freq="5min", tz=mo.TZ))
    ebikes = np.array([[2.0, 0.0, 0.0, 1.0]], np.float32)      # 2 taken, then empty, then 1 returned
    m = mo.Mornings(np.array([1]), time, np.zeros_like(ebikes), ebikes, 10 - ebikes, np.full_like(ebikes, 10))
    assert rd.expected_net(m, 5, 7)["ebike"][0] == -1          # the empty steps add no pickups


def test_complete_days_drops_a_night_without_a_snapshot():
    stock = np.array([[3.0, np.nan], [1.0, np.nan]])
    assert rd.complete_days(["a", "b"], stock) == ["a"]
