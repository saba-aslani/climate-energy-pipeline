"""
transform.py
------------
Cleans raw NOAA station observations and computes daily Heating/Cooling
Degree Days (HDD/CDD) per station - the standard features used to relate
climate to energy demand.

Run standalone:
    python -m src.transform
"""

import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def clean_weather(df: pd.DataFrame) -> pd.DataFrame:
    """Pivot ELEMENT rows into TMAX/TMIN columns and drop invalid records."""
    df = df.drop_duplicates(subset=["ID", "DATE", "ELEMENT"])

    pivoted = df.pivot_table(
        index=["ID", "STATION_NAME", "DATE"],
        columns="ELEMENT",
        values="DATA_VALUE",
        aggfunc="first",
    ).reset_index()

    # Basic sanity filtering: NOAA occasionally has sensor artifacts
    pivoted = pivoted[(pivoted["TMAX"] > -60) & (pivoted["TMAX"] < 60)]
    pivoted = pivoted[(pivoted["TMIN"] > -60) & (pivoted["TMIN"] < 60)]
    pivoted = pivoted[pivoted["TMAX"] >= pivoted["TMIN"]]

    pivoted["TAVG"] = (pivoted["TMAX"] + pivoted["TMIN"]) / 2
    return pivoted.sort_values(["ID", "DATE"]).reset_index(drop=True)


def add_degree_days(df: pd.DataFrame, base: float = settings.DEGREE_DAY_BASE_C) -> pd.DataFrame:
    """Add HDD (heating) and CDD (cooling) degree-day columns."""
    df = df.copy()
    df["HDD"] = (base - df["TAVG"]).clip(lower=0)
    df["CDD"] = (df["TAVG"] - base).clip(lower=0)
    return df


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["YEAR"] = df["DATE"].dt.year
    df["MONTH"] = df["DATE"].dt.month
    df["DOY"] = df["DATE"].dt.dayofyear
    df["DOW"] = df["DATE"].dt.dayofweek
    return df


def run_transform(raw_path: Path = None) -> pd.DataFrame:
    raw_path = raw_path or (settings.RAW_DIR / "weather_raw.parquet")
    logger.info(f"Loading raw data from {raw_path}")
    raw = pd.read_parquet(raw_path)

    clean = clean_weather(raw)
    clean = add_degree_days(clean)
    clean = add_calendar_features(clean)

    out_path = settings.PROCESSED_DIR / "weather_clean.parquet"
    clean.to_parquet(out_path, index=False)
    logger.info(f"Saved {len(clean):,} cleaned rows to {out_path}")
    return clean


if __name__ == "__main__":
    run_transform()
