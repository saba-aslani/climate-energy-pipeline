"""
dashboard.py
------------
Streamlit app to explore the relationship between weather (HDD/CDD) and
electricity demand, and to inspect model predictions.

Run:
    streamlit run app/dashboard.py
"""

import sys
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import settings

st.set_page_config(page_title="Climate → Energy Demand", layout="wide")
st.title("Climate → Energy Demand Pipeline")
st.caption("NOAA GHCN-Daily weather data (AWS Open Data) paired with electricity demand.")


@st.cache_data
def load_data():
    path = settings.PROCESSED_DIR / "weather_energy_merged.parquet"
    if not path.exists():
        return None
    return pd.read_parquet(path)


df = load_data()

if df is None:
    st.warning(
        "No processed data found. Run the pipeline first:\n\n"
        "`python -m src.pipeline --demo`"
    )
    st.stop()

col1, col2, col3 = st.columns(3)
col1.metric("Date range", f"{df['DATE'].min().date()} → {df['DATE'].max().date()}")
col2.metric("Avg daily demand", f"{df['DEMAND_MWH'].mean():,.0f} MWh")
col3.metric("Station", df["STATION_NAME"].iloc[0])

st.subheader("Temperature vs. Demand over time")
fig1 = px.line(df, x="DATE", y=["TAVG", "DEMAND_MWH"], facet_row="variable")
fig1.update_yaxes(matches=None)
st.plotly_chart(fig1, use_container_width=True)

st.subheader("Degree Days vs. Demand")
c1, c2 = st.columns(2)
with c1:
    fig2 = px.scatter(df, x="HDD", y="DEMAND_MWH", trendline="ols", title="Heating Degree Days")
    st.plotly_chart(fig2, use_container_width=True)
with c2:
    fig3 = px.scatter(df, x="CDD", y="DEMAND_MWH", trendline="ols", title="Cooling Degree Days")
    st.plotly_chart(fig3, use_container_width=True)

st.subheader("Model predictions vs. actual")
model_path = settings.PROCESSED_DIR / "best_model.joblib"
if model_path.exists():
    trained_model = joblib.load(model_path)
    features = ["HDD", "CDD", "TAVG", "MONTH", "DOW"]
    df["PREDICTED"] = trained_model.predict(df[features])
    fig4 = px.line(df, x="DATE", y=["DEMAND_MWH", "PREDICTED"])
    st.plotly_chart(fig4, use_container_width=True)
else:
    st.info("No trained model found yet. Run `python -m src.model` to train one.")

with st.expander("Raw data sample"):
    st.dataframe(df.head(50))
