"""One row per date with its type of day, so every analysis uses the same day classification.

day_type:
  workday         Monday to Friday, not a public holiday: the days the morning peak model uses
  weekend         Saturday or Sunday
  public_holiday  official holiday in Barcelona (regional calendar plus the city's two local days)
feed_stalled flags workdays where the open-data feed recorded almost no activity (data problem).
role says how each date is used: train, test, august (analysed apart, holiday month) or excluded.

Usage: python src/day_calendar.py   (writes results/day_calendar.csv for Jan-Oct 2026)
"""
from __future__ import annotations

import pandas as pd

import mornings as mo

# Weekday and weekend public holidays in Barcelona, Jan-Oct 2026, from the published 2026 work
# calendar (Generalitat of Catalonia) and the city's local days (25 May and 24 September).
PUBLIC_HOLIDAYS = {
    "2026-01-01": "New Year's Day", "2026-01-06": "Epiphany", "2026-04-03": "Good Friday",
    "2026-04-06": "Easter Monday", "2026-05-01": "Labour Day", "2026-05-25": "Whit Monday (local)",
    "2026-06-24": "Saint John's Day", "2026-08-15": "Assumption", "2026-09-11": "National Day of Catalonia",
    "2026-09-24": "La Merce (local)", "2026-10-12": "Spanish National Day",
}
SEASONS = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
           6: "summer", 7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"}
CALENDAR_PATH = mo.ROOT / "results" / "day_calendar.csv"


def build(start: str, end: str, stalled: list | None = None) -> pd.DataFrame:
    dates = pd.date_range(start, end, freq="D")
    holidays = {pd.Timestamp(d): name for d, name in PUBLIC_HOLIDAYS.items()}
    cal = pd.DataFrame({"date": dates.date, "weekday": dates.day_name(), "month": dates.month,
                        "season": dates.month.map(SEASONS)})
    cal["holiday_name"] = [holidays.get(d, "") for d in dates]
    cal["day_type"] = "workday"
    cal.loc[dates.day_of_week >= 5, "day_type"] = "weekend"
    cal.loc[cal["holiday_name"] != "", "day_type"] = "public_holiday"
    cal["feed_stalled"] = cal["date"].isin(set(stalled or []))
    cal["role"] = "excluded"
    usable = (cal["day_type"] == "workday") & ~cal["feed_stalled"]
    cal.loc[usable & (cal["month"] == 8), "role"] = "august"
    cal.loc[usable & cal["month"].isin([1, 2, 3, 4, 5, 6, 7, 9]), "role"] = "train"
    cal.loc[usable & (cal["month"] == 10), "role"] = "test"
    return cal


def stalled_workdays(months: list[str]) -> list:
    """Workdays whose morning pickups are under FEED_GAP_SHARE of the usual level."""
    stalled = []
    for month in months:
        m = mo.load([month])
        pickups = mo.daily_pickups(m, mo.flows(m))
        workdays = pickups[~pd.Index(pickups.index).isin(pd.to_datetime(list(PUBLIC_HOLIDAYS)).date)]
        stalled += list(workdays.index[workdays < mo.FEED_GAP_SHARE * workdays.median()])
    return sorted(stalled)


if __name__ == "__main__":
    all_months = mo.TRAIN_MONTHS[:7] + ["2026_08_Agost"] + mo.TRAIN_MONTHS[7:] + mo.TEST_MONTHS
    calendar = build("2026-01-01", "2026-10-31", stalled_workdays(all_months))
    calendar.to_csv(CALENDAR_PATH, index=False)
    print(calendar.groupby(["role", "day_type"]).size().to_string())
    print("\nStalled feed:", [str(d) for d in calendar.loc[calendar["feed_stalled"], "date"]])
