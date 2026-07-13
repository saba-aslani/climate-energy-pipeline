"""
pipeline.py
-----------
Orchestrates the full flow: ingest weather -> transform -> merge energy
data -> train model. Run this single script to reproduce everything.

Usage:
    python -m src.pipeline --demo       # synthetic data end-to-end, no setup needed
    python -m src.pipeline              # real NOAA S3 + EIA API (needs EIA_API_KEY)
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import settings
from src import energy_data, ingestion, model, transform

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def run(demo: bool = settings.DEMO_MODE_DEFAULT):
    logger.info(f"=== Starting pipeline (demo={demo}) ===")

    logger.info("[1/4] Ingesting weather data...")
    ingestion.ingest_all(demo=demo)

    logger.info("[2/4] Cleaning + computing degree days...")
    transform.run_transform()

    logger.info("[3/4] Merging energy demand data...")
    energy_data.run_energy_ingest(demo=demo)

    logger.info("[4/4] Training models...")
    merged = model.load_merged()
    model.train_models(merged)

    logger.info("=== Pipeline complete ===")
    logger.info(f"Processed data: {settings.PROCESSED_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action=argparse.BooleanOptionalAction, default=settings.DEMO_MODE_DEFAULT)
    args = parser.parse_args()
    run(demo=args.demo)
