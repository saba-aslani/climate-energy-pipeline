"""
ingestion.py
------------
Pulls raw daily weather observations for selected stations from the
NOAA GHCN-Daily dataset on the AWS Open Data Registry.

The bucket (noaa-ghcn-pds) is public, so no AWS credentials are required -
we use an unsigned S3 client.

Run standalone:
    python -m src.ingestion --demo          # synthetic data, no network
    python -m src.ingestion                 # real S3 pull
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def _fetch_station_from_s3(station_id: str) -> pd.DataFrame:
    """Download and parse one station's full CSV history from S3 (unsigned)."""
    import boto3
    from botocore import UNSIGNED
    from botocore.client import Config

    s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED))
    key = f"{settings.NOAA_STATION_PREFIX}/{station_id}.csv"

    logger.info(f"Downloading s3://{settings.NOAA_BUCKET}/{key}")
    obj = s3.get_object(Bucket=settings.NOAA_BUCKET, Key=key)

    cols = ["ID", "DATE", "ELEMENT", "DATA_VALUE", "M_FLAG", "Q_FLAG", "S_FLAG", "OBS_TIME"]
    df = pd.read_csv(obj["Body"], names=cols, header=None, low_memory=False)
    df = df[df["ELEMENT"].isin(settings.ELEMENTS)]
    df["DATE"] = pd.to_datetime(df["DATE"], format="%Y%m%d", errors="coerce")
    df["DATA_VALUE"] = pd.to_numeric(df["DATA_VALUE"], errors="coerce")/10.0  # tenths of degC -> degC
    df = df.dropna(subset=["DATE", "DATA_VALUE"])
    return df[["ID", "DATE", "ELEMENT", "DATA_VALUE"]]


def _generate_demo_station(station_id: str, station_name: str, years: int = 5) -> pd.DataFrame:
    """Synthetic but seasonally realistic TMAX/TMIN series, for offline testing."""
    rng = np.random.default_rng(abs(hash(station_id)) % (2**32))
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=365 * years, freq="D")

    day_of_year = dates.dayofyear.values
    seasonal = -10 * np.cos(2 * np.pi * (day_of_year - 20) / 365)  # rough seasonal curve

    tmax = 12 + seasonal + rng.normal(0, 3, size=len(dates))
    tmin = tmax - (5 + rng.normal(0, 1.5, size=len(dates)))

    df_max = pd.DataFrame({"ID": station_id, "DATE": dates, "ELEMENT": "TMAX", "DATA_VALUE": tmax})
    df_min = pd.DataFrame({"ID": station_id, "DATE": dates, "ELEMENT": "TMIN", "DATA_VALUE": tmin})
    return pd.concat([df_max, df_min], ignore_index=True)


def ingest_all(demo: bool = settings.DEMO_MODE_DEFAULT) -> pd.DataFrame:
    """Fetch (or simulate) data for every station in settings.STATIONS."""
    frames = []
    for station_id, name in settings.STATIONS.items():
        try:
            if demo:
                logger.info(f"[DEMO] Generating synthetic data for {name} ({station_id})")
                df = _generate_demo_station(station_id, name)
            else:
                df = _fetch_station_from_s3(station_id)
            df["STATION_NAME"] = name
            frames.append(df)
        except Exception as e:
            logger.warning(f"Failed to ingest {station_id} ({name}): {e}")

    if not frames:
        raise RuntimeError("No station data could be ingested.")

    combined = pd.concat(frames, ignore_index=True)
    out_path = settings.RAW_DIR / "weather_raw.parquet"
    combined.to_parquet(out_path, index=False)
    logger.info(f"Saved {len(combined):,} rows to {out_path}")
    return combined


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action=argparse.BooleanOptionalAction, default=settings.DEMO_MODE_DEFAULT)
    args = parser.parse_args()
    ingest_all(demo=args.demo)
