"""
Central configuration for the climate-energy pipeline.
Change values here rather than hardcoding paths/params inside modules.
"""

from pathlib import Path

# --- Paths -------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# --- NOAA GHCN-Daily (AWS Open Data) ------------------------------------
# Public bucket, no credentials needed (unsigned requests).
NOAA_BUCKET = "noaa-ghcn-pds"
NOAA_STATION_PREFIX = "csv/by_station"  # s3://noaa-ghcn-pds/csv/by_station/{station_id}.csv

# Pick weather stations relevant to the analysis.
# Defaults: a couple of Canadian stations + one US station for comparison.
# Full station list / metadata: https://noaa-ghcn-pds.s3.amazonaws.com/ghcnd-stations.txt
STATIONS = {
    "CA006158731": "Toronto, ON",
    "CA001108395": "Vancouver, BC",
    "USW00094728": "New York, NY (reference)",
}

# Elements we care about (GHCN element codes)
# TMAX/TMIN in tenths of degrees C
ELEMENTS = ["TMAX", "TMIN"]

# --- Energy data ---------------------------------------------------------
# EIA API v2 (https://www.eia.gov/opendata/) - requires a free API key.
# Set via environment variable EIA_API_KEY, or fall back to demo/synthetic mode.
EIA_API_BASE = "https://api.eia.gov/v2"
EIA_SERIES_PATH = "electricity/rto/region-data/data/"

# --- Modeling --------------------------------------------------------
DEGREE_DAY_BASE_C = 18.0  # standard base temperature for HDD/CDD calculations
TRAIN_TEST_SPLIT = 0.8
RANDOM_STATE = 42

# --- Demo mode ---------------------------------------------------------
# When True, ingestion/energy modules generate realistic synthetic data
# instead of hitting NOAA/EIA, so the pipeline can be run and tested
# end-to-end without network/API-key setup.
DEMO_MODE_DEFAULT = True
