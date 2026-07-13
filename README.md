# Climate → Energy Demand Pipeline

A production-style data pipeline that pulls real weather data from **NOAA's
GHCN-Daily dataset** (via the AWS Open Data Registry), engineers heating/cooling
degree-day features, and models the relationship with electricity demand.

Built as a follow-up to an earlier Smart Grid / power-flow project — this time
looking at the demand side: how much does weather actually explain about
energy consumption, and how far can a simple model get before you need
something more sophisticated?

## Why this dataset

Most portfolio projects use a static Kaggle CSV. This one pulls from a live,
production-scale public dataset (`s3://noaa-ghcn-pds`) — the same kind of
source used in real forecasting and grid-planning pipelines — and is built to
be re-run and extended, not just executed once.

## Architecture

```
S3 (NOAA GHCN-Daily) ──▶ ingestion.py ──▶ transform.py ──▶ energy_data.py ──▶ model.py
                                                                                   │
                                                                                   ▼
                                                                          app/dashboard.py
```

| Step | Module | What it does |
|---|---|---|
| 1 | `src/ingestion.py` | Unsigned S3 pull of daily TMAX/TMIN for selected stations |
| 2 | `src/transform.py` | Cleans records, pivots to wide format, computes HDD/CDD |
| 3 | `src/energy_data.py` | Merges in electricity demand (EIA API or synthetic demo) |
| 4 | `src/model.py` | Trains + compares linear regression vs. gradient boosting |
| 5 | `app/dashboard.py` | Streamlit app to explore trends and predictions |

`src/pipeline.py` runs all four data/model steps in order.

## Quickstart

```bash
pip install -r requirements.txt

# Runs end-to-end with synthetic-but-realistic data — no AWS/API setup needed
python -m src.pipeline --demo

# Explore results
streamlit run app/dashboard.py
```

### Running against real data

1. NOAA S3 access needs no credentials (public, unsigned requests) — just
   drop `--demo`.
2. Electricity demand requires a free EIA API key
   ([register here](https://www.eia.gov/opendata/register.php)), set as:
   ```bash
   export EIA_API_KEY=your_key_here
   python -m src.pipeline
   ```

## Design decisions

- **Parquet over CSV** for processed data — columnar storage, smaller
  footprint, and preserves dtypes across pipeline steps.
- **Demo mode built into every ingestion module**, not bolted on — so the
  full pipeline is testable and reviewable without needing live credentials.
- **Linear regression baseline before gradient boosting** — the goal is to
  show *how much* weather explains demand, not just chase the lowest error.
- **Config centralized in `config/settings.py`** — no hardcoded paths or
  magic numbers scattered across modules.

## Results

Using Toronto weather station data (TMAX/TMIN → HDD/CDD) matched against
real NYIS (New York ISO) hourly electricity demand aggregated to daily:

| Model | MAE (MWh) | R² |
|---|---|---|
| Linear Regression | 18,771 | 0.820 |
| Gradient Boosting | **13,476** | **0.909** |

Gradient boosting explains ~91% of daily demand variance using only
temperature-derived features (HDD, CDD, TAVG) plus calendar effects
(month, day of week) — no lagged demand or generation-side data needed.

**Key finding:** matching weather station and demand region geographically
mattered more than model choice. An earlier version paired Toronto weather
with NY demand and got R²=0.764; switching to a co-located station (NY)
improved R² to 0.909 with the same model — a reminder that feature-target
alignment often beats algorithm tuning.

## Tests

```bash
pytest tests/
```

## Possible extensions

- Add more stations / regions and compare demand sensitivity to climate
- Swap gradient boosting for a proper time-series model (e.g. Prophet, SARIMA)
- Deploy `pipeline.py` on a schedule (cron / Airflow) for daily refresh
- Add a data-quality validation layer (e.g. Great Expectations) before the
  transform step
