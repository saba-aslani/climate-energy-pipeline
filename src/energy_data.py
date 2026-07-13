"""
energy_data.py
--------------
Fetches (or simulates) daily electricity demand data to pair with the
weather features from transform.py.

Real mode uses the EIA API v2 (free key: https://www.eia.gov/opendata/register.php),
set as the EIA_API_KEY environment variable.

Demo mode generates synthetic demand that is deliberately correlated with
temperature (via HDD/CDD) plus noise, so the modeling step has a real
signal to recover - useful for validating the pipeline before wiring up
a live API key.

Run standalone:
    python -m src.energy_data --demo
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def _fetch_eia_demand(region: str = "NYIS", start: str = "2020-01-01", end: str = None) -> pd.DataFrame:
    """Pull hourly electricity demand for a region from the EIA API, aggregated to daily."""
    api_key = os.environ.get("EIA_API_KEY")
    if not api_key:
        raise EnvironmentError("EIA_API_KEY not set. Export it or use --demo mode.")

    end = end or pd.Timestamp.today().strftime("%Y-%m-%d")
    params = {
        "api_key": api_key,
        "frequency": "hourly",
        "data[0]": "value",
        "facets[respondent][]": region,
        "facets[type][]": "D",  # D = Demand
        "start": f"{start}T00",
        "end": f"{end}T00",
        "sort[0][column]": "period",
        "sort[0][direction]": "asc",
        "length": 5000,
        "offset": 0,
    }
    url = f"{settings.EIA_API_BASE}/{settings.EIA_SERIES_PATH}"

    all_records = []
    while True:
        resp = requests.get(url, params=params, timeout=30)
        resp.raise_for_status()
        batch = resp.json()["response"]["data"]
        if not batch:
            break
        all_records.extend(batch)
        if len(batch) < params["length"]:
            break
        params["offset"] += params["length"]

    df = pd.DataFrame(all_records)
    df["DATE"] = pd.to_datetime(df["period"]).dt.floor("D")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    daily = df.groupby("DATE", as_index=False)["value"].sum()
    daily = daily.rename(columns={"value": "DEMAND_MWH"})
    return daily


def _generate_demo_demand(weather_df: pd.DataFrame, station_id: str) -> pd.DataFrame:
    """Synthetic demand correlated with that station's HDD/CDD, plus noise."""
    sub = weather_df[weather_df["ID"] == station_id].copy()
    rng = np.random.default_rng(abs(hash(station_id)) % (2**32))

    base_load = 15000
    demand = (
        base_load
        + 450 * sub["HDD"]  # heating drives demand up
        + 600 * sub["CDD"]  # cooling (A/C) drives demand up even more
        + rng.normal(0, 500, size=len(sub))
    )
    sub["DEMAND_MWH"] = demand.clip(lower=0)
    return sub[["DATE", "DEMAND_MWH"]]


def run_energy_ingest(demo: bool = settings.DEMO_MODE_DEFAULT, station_id: str = None) -> pd.DataFrame:
    weather_path = settings.PROCESSED_DIR / "weather_clean.parquet"
    weather = pd.read_parquet(weather_path)
    station_id = station_id or "USW00094728"

    if demo:
        logger.info(f"[DEMO] Generating synthetic demand correlated with station {station_id}")
        demand = _generate_demo_demand(weather, station_id)
    else:
        demand = _fetch_eia_demand()

    merged = weather[weather["ID"] == station_id].merge(demand, on="DATE", how="inner")
    out_path = settings.PROCESSED_DIR / "weather_energy_merged.parquet"
    merged.to_parquet(out_path, index=False)
    logger.info(f"Saved {len(merged):,} merged rows to {out_path}")
    return merged


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action=argparse.BooleanOptionalAction, default=settings.DEMO_MODE_DEFAULT)
    parser.add_argument("--station", default=None)
    args = parser.parse_args()
    run_energy_ingest(demo=args.demo, station_id=args.station)
