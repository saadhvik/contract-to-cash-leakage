from datetime import date
import holidays

_CALENDARS = {"US": holidays.US(), "GB": holidays.GB(), "DE": holidays.DE()}


def is_business_day(d: date, country_code: str) -> bool:
    if d.weekday() >= 5:  # Sat/Sun
        return False
    cal = _CALENDARS.get(country_code, _CALENDARS["US"])
    return d not in cal
