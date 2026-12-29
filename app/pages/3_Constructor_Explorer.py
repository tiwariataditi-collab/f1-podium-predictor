from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import plotly.express as px
import streamlit as st

from app.loaders import load_history
from app.theme import apply_theme
from app.ui import footer, page_header

st.set_page_config(page_title="Constructor Explorer", page_icon="🏭", layout="wide")
apply_theme()
page_header()
st.title("Constructor Explorer")

store = load_history()
teams = sorted(store.history["constructor_name"].dropna().unique())
team = st.selectbox("Team", teams)
frame = store.history[store.history["constructor_name"] == team]
timeline = frame.groupby("year").agg(points=("points", "sum"), podiums=("is_podium", "sum")).reset_index()
fig = px.bar(timeline, x="year", y="points", template="plotly_dark")
st.plotly_chart(fig, use_container_width=True)
st.dataframe(timeline, use_container_width=True)
footer()
