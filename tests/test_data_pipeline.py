import numpy as np
import pandas as pd

import build_dataset as bd
import mornings as mo

T0 = 1_790_000_100  # a multiple of 300 s


def status_rows(rows):
    return pd.DataFrame(rows, columns=["station_id", "num_bikes_available_types.mechanical",
                                       "num_bikes_available_types.ebike", "num_docks_available",
                                       "status", "last_updated"])


def test_month_grid_places_snapshots_in_slots_and_keeps_the_latest():
    status = status_rows([
        (7, 3, 1, 10, "IN_SERVICE", T0 + 2),
        (7, 4, 1, 9, "IN_SERVICE", T0 + 299),       # same slot, later snapshot wins
        (9, 0, 0, 20, "MAINTENANCE", T0 + 600),
    ])
    info = pd.DataFrame({"station_id": [7, 9], "capacity": [15, 20], "last_updated": [T0, T0 + 600]})
    g = bd.month_grid(status, info)
    assert g["station_id"].tolist() == [7, 9]
    assert g["mechanical"].shape == (2, 3)
    assert g["mechanical"][0, 0] == 4 and g["docks"][0, 0] == 9
    assert g["mechanical"][0, 1] == bd.MISSING
    assert not g["in_service"][1, 2] and g["capacity"][1, 2] == 20


def make_mornings(bikes, docks, minutes=None):
    bikes = np.array(bikes, dtype=np.float32)
    minutes = minutes if minutes is not None else [5 * k for k in range(bikes.shape[1])]
    time = pd.DatetimeIndex(pd.Timestamp("2026-03-02 07:00", tz=mo.TZ) + pd.to_timedelta(minutes, unit="min"))
    zeros = np.zeros_like(bikes)
    return mo.Mornings(np.arange(bikes.shape[0]), time, bikes, zeros, np.array(docks, np.float32), zeros + 30)


def test_flows_split_pickups_and_returns_and_drop_trucks():
    m = make_mornings([[5, 3, 4, 14, 14]], [[10, 12, 11, 1, 1]])
    f = mo.flows(m)
    assert np.isnan(f["out_all"][0, 0])                       # no previous snapshot
    assert f["out_all"][0, 1] == 2 and f["in_all"][0, 1] == 0
    assert f["in_all"][0, 2] == 1
    assert np.isnan(f["in_all"][0, 3]) and f["truck"][0, 3]   # +10 bikes in 5 minutes
    assert f["out_all"][0, 4] == 0


def test_flows_ignore_gaps_and_flag_censoring_from_the_previous_slot():
    m = make_mornings([[0, 0, 2, 1]], [[20, 20, 18, 0]], minutes=[0, 5, 10, 30])
    f = mo.flows(m)
    assert f["start_empty"][0, 1] and f["start_empty"][0, 2] and not f["start_empty"][0, 3]
    assert np.isnan(f["out_all"][0, 3])                       # 20-minute gap


def test_holiday_like_flags_weekdays_near_weekend_level():
    pickups = pd.Series([1000, 1050, 980, 400, 1020], index=pd.date_range("2026-03-02", periods=5).date)
    assert mo.holiday_like(pickups, weekend_level=350) == [pickups.index[3]]
