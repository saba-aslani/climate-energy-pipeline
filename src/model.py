"""
model.py
--------
Trains a model to predict daily electricity demand from weather-derived
features (HDD, CDD, calendar effects). Deliberately starts simple
(linear regression baseline + gradient boosting comparison) rather than
jumping straight to a black box - the point of this project is to show
the relationship clearly, not chase leaderboard accuracy.

Run standalone:
    python -m src.model
"""

import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

FEATURES = ["HDD", "CDD", "TAVG", "MONTH", "DOW"]
TARGET = "DEMAND_MWH"


def load_merged() -> pd.DataFrame:
    path = settings.PROCESSED_DIR / "weather_energy_merged.parquet"
    return pd.read_parquet(path)


def train_models(df: pd.DataFrame) -> dict:
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, train_size=settings.TRAIN_TEST_SPLIT, random_state=settings.RANDOM_STATE, shuffle=True
    )

    results = {}
    models = {
        "linear_regression": LinearRegression(),
        "gradient_boosting": GradientBoostingRegressor(random_state=settings.RANDOM_STATE),
    }

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        mae = mean_absolute_error(y_test, preds)
        r2 = r2_score(y_test, preds)
        logger.info(f"{name}: MAE={mae:.1f} MWh | R2={r2:.3f}")
        results[name] = {"model": model, "mae": mae, "r2": r2}

    best_name = min(results, key=lambda k: results[k]["mae"])
    logger.info(f"Best model: {best_name}")

    model_path = settings.PROCESSED_DIR / "best_model.joblib"
    joblib.dump(results[best_name]["model"], model_path)
    logger.info(f"Saved best model to {model_path}")

    return results


if __name__ == "__main__":
    data = load_merged()
    train_models(data)
