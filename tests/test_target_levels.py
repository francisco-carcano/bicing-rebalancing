import numpy as np
import pytest

import target_levels as tl


def hand_example_flows():
    """The worked example in the project notes: capacity 10, two days, three steps, one bike type."""
    zeros = np.zeros((2, 3))
    return {"out_mechanical": np.array([[3, 4, 0], [1, 0, 0]], float), "out_ebike": zeros,
            "in_mechanical": np.array([[0, 0, 2], [0, 5, 6]], float), "in_ebike": zeros}


def test_simulation_reproduces_the_hand_example():
    x_m = np.array([4, 5, 6, 7, 8])
    cost, _ = tl.simulate(x_m, np.zeros(5), 10, hand_example_flows(),
                          c_empty=np.full(3, 200.0), c_full=np.full(3, 100.0), switch="none")
    assert cost.mean(axis=1).tolist() == [500, 450, 400, 350, 400]


def test_mechanical_riders_take_an_ebike_but_not_the_reverse():
    flows = {"out_mechanical": np.array([[2.0]]), "out_ebike": np.array([[0.0]]),
             "in_mechanical": np.array([[0.0]]), "in_ebike": np.array([[0.0]])}
    _, unserved = tl.simulate(np.array([0]), np.array([1]), 10, flows, np.ones(1), np.ones(1))
    assert unserved[0, 0] == 1          # one takes the e-bike, one is left without
    flows["out_mechanical"], flows["out_ebike"] = np.array([[0.0]]), np.array([[1.0]])
    _, unserved = tl.simulate(np.array([1]), np.array([0]), 10, flows, np.ones(1), np.ones(1))
    assert unserved[0, 0] == 1          # an e-bike rider does not take a mechanical bike


def test_returns_share_the_free_docks_in_proportion():
    flows = {"out_mechanical": np.zeros((1, 1)), "out_ebike": np.zeros((1, 1)),
             "in_mechanical": np.array([[3.0]]), "in_ebike": np.array([[1.0]])}
    _, unserved = tl.simulate(np.array([8]), np.array([0]), 10, flows, np.ones(1), np.ones(1))
    assert unserved[0, 0] == 2          # 4 riders, 2 free docks


def test_feasible_pairs_respect_capacity():
    x_m, x_e = tl.feasible_pairs(3)
    assert len(x_m) == 10 and np.all(x_m + x_e <= 3)


def table(costs):
    """A one-type station: costs indexed by mechanical bikes 0..n, no e-bikes."""
    n = len(costs)
    return tl.StationTable(np.arange(n), np.zeros(n, int), np.array(costs, float), np.zeros(n))


def test_lagrange_and_repair_find_the_greedy_optimum_and_a_tight_bound():
    # Convex stations: the optimum gives each extra bike to the station that saves most.
    tables = [table([100, 40, 10, 0, 5]), table([90, 60, 35, 20, 15])]
    res = tl.optimise(tables, b_m=4, b_e=0)
    assert res["x"][:, 0].sum() == 4
    assert res["cost"] == pytest.approx(10 + 35)       # 2 bikes each: 10 + 35 beats 0 + 60 and 40 + 20
    assert res["lower_bound"] <= res["cost"] + 1e-6


def test_evaluate_pairs_each_day_with_its_own_starting_stock():
    flows = {k: v[None] for k, v in hand_example_flows().items()}     # one station, two days
    sc = tl.dm.Scenarios(np.array([1]), ["d1", "d2"], np.array([7, 7, 7]), flows, {})
    c = np.full((1, 3), 200.0), np.full((1, 3), 100.0)
    out = tl.evaluate(sc, np.array([10.0]), c[0], c[1], start_m=np.array([[4.0, 7.0]]), start_e=np.zeros((1, 2)))
    # day 1 starting at 4 costs 600 m, day 2 starting at 7 costs 700 m (hand example)
    assert out["km_per_morning"] == pytest.approx((600 + 700) / 2 / 1000)
    assert out["days"] == 2
