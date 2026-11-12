import datetime as dt

import day_calendar as dc


def test_calendar_classifies_workdays_weekends_and_holidays():
    cal = dc.build("2026-04-02", "2026-04-07").set_index("date")
    assert cal.loc[dt.date(2026, 4, 2), "day_type"] == "workday"           # Thursday
    assert cal.loc[dt.date(2026, 4, 3), "day_type"] == "public_holiday"    # Good Friday
    assert cal.loc[dt.date(2026, 4, 4), "day_type"] == "weekend"
    assert cal.loc[dt.date(2026, 4, 6), "holiday_name"] == "Easter Monday"
    assert cal.loc[dt.date(2026, 4, 2), "season"] == "spring"


def test_roles_split_train_test_august_and_drop_stalled_days():
    cal = dc.build("2026-08-03", "2026-10-02", stalled=[dt.date(2026, 9, 1)]).set_index("date")
    assert cal.loc[dt.date(2026, 8, 3), "role"] == "august"
    assert cal.loc[dt.date(2026, 8, 15), "role"] == "excluded"             # holiday on a Saturday
    assert cal.loc[dt.date(2026, 9, 1), "role"] == "excluded" and cal.loc[dt.date(2026, 9, 1), "feed_stalled"]
    assert cal.loc[dt.date(2026, 9, 2), "role"] == "train"
    assert cal.loc[dt.date(2026, 10, 1), "role"] == "test"
