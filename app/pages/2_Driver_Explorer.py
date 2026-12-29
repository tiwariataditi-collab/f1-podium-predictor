from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import plotly.express as px
import streamlit as st

from app.loaders import load_history
from app.theme import apply_theme
from app.ui import footer, page_header

st.set_page_config(page_title="Driver Explorer", page_icon="👤", layout="wide")
apply_theme()
page_header()
st.title("Driver Explorer")

store = load_history()
options = store.history["driver_name"].dropna().unique()
driver = st.selectbox("Driver", sorted(options))
frame = store.history[store.history["driver_name"] == driver].sort_values("date")
st.write(f"Starts: {len(frame)} · Wins: {(frame['positionOrder'] == 1).sum()} · "
         f"Podiums: {(frame['positionOrder'] <= 3).sum()}")
season = frame.groupby("year").agg(
    starts=("raceId", "size"),
    podiums=("is_podium", "sum"),
    podium_rate=("is_podium", "mean"),
).reset_index()
fig = px.line(season, x="year", y="podium_rate", markers=True, template="plotly_dark")
st.plotly_chart(fig, use_container_width=True)
st.dataframe(season, use_container_width=True)
footer()
