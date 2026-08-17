from datetime import date
from c2c.reference.calendars import is_business_day


def test_weekday_non_holiday_is_business_day():
    assert is_business_day(date(2023, 3, 15), "US") is True  # Wednesday


def test_weekend_is_not_business_day():
    assert is_business_day(date(2023, 3, 18), "US") is False  # Saturday


def test_us_holiday_is_not_business_day():
    assert is_business_day(date(2023, 7, 4), "US") is False  # July 4th
