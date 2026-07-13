import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.transform import add_calendar_features, add_degree_days, clean_weather


@pytest.fixture
def raw_sample():
    dates = pd.date_range("2023-01-01", periods=4, freq="D")
    rows = []
    for d in dates:
        rows.append({"ID": "TEST1", "STATION_NAME": "Test Station", "DATE": d, "ELEMENT": "TMAX", "DATA_VALUE": 5.0})
        rows.append({"ID": "TEST1", "STATION_NAME": "Test Station", "DATE": d, "ELEMENT": "TMIN", "DATA_VALUE": -2.0})
    return pd.DataFrame(rows)


def test_clean_weather_pivots_correctly(raw_sample):
    clean = clean_weather(raw_sample)
    assert {"TMAX", "TMIN", "TAVG"}.issubset(clean.columns)
    assert len(clean) == 4
    assert clean["TAVG"].iloc[0] == pytest.approx(1.5)


def test_clean_weather_drops_invalid_records():
    bad = pd.DataFrame([
        {"ID": "X", "STATION_NAME": "X", "DATE": pd.Timestamp("2023-01-01"), "ELEMENT": "TMAX", "DATA_VALUE": 5},
        {"ID": "X", "STATION_NAME": "X", "DATE": pd.Timestamp("2023-01-01"), "ELEMENT": "TMIN", "DATA_VALUE": 10},  # TMIN > TMAX
    ])
    clean = clean_weather(bad)
    assert len(clean) == 0


def test_degree_days_are_nonnegative(raw_sample):
    clean = clean_weather(raw_sample)
    dd = add_degree_days(clean, base=18.0)
    assert (dd["HDD"] >= 0).all()
    assert (dd["CDD"] >= 0).all()
    # TAVG = 1.5, base = 18 -> should be all heating, no cooling
    assert (dd["CDD"] == 0).all()
    assert (dd["HDD"] > 0).all()


def test_calendar_features_present(raw_sample):
    clean = clean_weather(raw_sample)
    out = add_calendar_features(clean)
    assert {"YEAR", "MONTH", "DOY", "DOW"}.issubset(out.columns)
