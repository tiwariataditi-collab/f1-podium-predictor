from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st

from app.theme import apply_theme
from app.ui import footer, page_header

st.set_page_config(page_title="About and Methodology", page_icon="ℹ️", layout="wide")
apply_theme()
page_header()
st.title("About and Methodology")

st.subheader("Problem")
st.write("The target is whether a driver finishes in the top three. The model uses pre-race-only inputs.")

st.subheader("Leakage safeguards")
st.write("Form and standing features use strictly earlier races. Constructor form is aggregated per race before history is accumulated.")
st.write("Validation is expanding-window by season. The 2022–2024 hold-out is evaluated once after model selection.")

st.subheader("Limitations")
st.write("Data ends in 2024. Weather, tyres, penalties, safety cars, and live race strategy are not included.")
st.write("Race-level accuracy is noisy with a small hold-out sample and should not be treated as betting guidance.")

st.subheader("Refresh data")
st.code(
    "python -m src.f1_podium_prediction.pipelines.train --config configs/config.yml\n"
    "python -m src.f1_podium_prediction.pipelines.build_app_artifacts --config configs/config.yml",
    language="powershell",
)
footer()
