import streamlit as st
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"

analysis = pd.read_csv(OUT_DIR / "analysis_ready.csv")
risk = pd.read_csv(OUT_DIR / "risk_scores.csv")
forecast = pd.read_csv(OUT_DIR / "weekly_forecast.csv")

st.set_page_config(page_title="NorthBay FORESIGHT", layout="wide")
st.title("NorthBay Living Demand & Inventory Intelligence")

category = st.selectbox("Category", sorted(analysis["category"].dropna().unique()))
filtered = analysis[analysis["category"] == category]

sku_options = sorted(filtered["sku_id"].unique())
sku = st.selectbox("SKU", sku_options)

risk_row = risk[risk["sku_id"] == sku]
if risk_row.empty:
    st.warning("No risk data found for the selected SKU")
    st.stop()

st.subheader(f"{sku} — {risk_row.iloc[0]['risk_flag']} risk")
st.metric("8-week forecast units", round(float(risk_row.iloc[0]['forecast_8w']), 1))
st.metric("Action", risk_row.iloc[0]['action'])
st.metric("Value at stake", f"${float(risk_row.iloc[0]['value_at_stake']):,.0f}")

sku_forecast = forecast[forecast["sku_id"] == sku]
if not sku_forecast.empty:
    st.line_chart(sku_forecast.set_index("week_start")["forecast"])

st.write("### Priority actions")
priority = risk.sort_values(["value_at_stake", "projected_end_stock"], ascending=[False, True])
for _, row in priority.head(10).iterrows():
    st.write(f"- {row['sku_id']}: {row['risk_flag']} / {row['action']} / ${row['value_at_stake']:,.0f}")
