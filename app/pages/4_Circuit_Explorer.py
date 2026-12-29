from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import plotly.express as px
import streamlit as st

from app.loaders import load_history
from app.theme import apply_theme
from app.ui import footer, page_header

st.set_page_config(page_title="Circuit Explorer", page_icon="🗺️", layout="wide")
apply_theme()
page_header()
st.title("Circuit Explorer")

store = load_history()
circuit = st.selectbox("Circuit", sorted(store.history["circuit_name"].dropna().unique()))
frame = store.history[store.history["circuit_name"] == circuit]
grid_summary = frame.groupby("grid")["is_podium"].mean().reset_index()
fig = px.line(grid_summary, x="grid", y="is_podium", markers=True, template="plotly_dark")
st.plotly_chart(fig, use_container_width=True)

circuits = store.circuits.dropna(subset=["lat", "lng"])
if not circuits.empty:
    map_fig = px.scatter_geo(
        circuits, lat="lat", lon="lng", hover_name="name",
        template="plotly_dark", title="Circuit locations",
    )
    st.plotly_chart(map_fig, use_container_width=True)
footer()
