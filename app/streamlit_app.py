from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from app.loaders import load_metrics
from app.theme import apply_theme
from app.ui import footer, page_header


st.set_page_config(page_title="F1 Podium Predictor", page_icon="🏁", layout="wide")
apply_theme()
page_header()

st.title("F1 Podium Predictor")
st.write("Predict the probability that a Formula 1 driver finishes on the podium using pre-race information.")

metrics = load_metrics()
race = metrics.get("race_level", {})
baselines = metrics.get("baselines", {}).get("grid", {})
cols = st.columns(4)
with cols[0]:
    st.metric("ROC-AUC", f"{metrics.get('roc_auc', 0):.3f}",
              help="Ranking quality: chance a random podium driver ranks above a non-podium driver.")
with cols[1]:
    st.metric("Average Precision", f"{metrics.get('average_precision', 0):.3f}",
              help="Precision-recall ranking metric; more useful than plain accuracy for rare podium labels.")
with cols[2]:
    st.metric("Winner accuracy", f"{race.get('winner_acc_pct', 0):.1f}%",
              help=f"Grid baseline: {baselines.get('winner_acc_pct', 0):.1f}%")
with cols[3]:
    st.metric("Top-3 hits", f"{race.get('top3_hits_of_3', 0):.2f} / 3",
              help=f"Grid baseline: {baselines.get('top3_hits_of_3', 0):.2f} / 3")

st.subheader("How it works")
step_cols = st.columns(3)
step_cols[0].info("1. Choose a historical or hypothetical race")
step_cols[1].info("2. Use grid, qualifying, form, and team history")
step_cols[2].info("3. Rank drivers within the race")

st.subheader("Explore")
st.page_link("pages/1_Race_Predictor.py", label="Race Predictor", icon="🏁")
st.page_link("pages/2_Driver_Explorer.py", label="Driver Explorer", icon="👤")
st.page_link("pages/5_Model_Lab.py", label="Model Lab", icon="📊")
st.caption(
    f"Grid baseline winner accuracy: {baselines.get('winner_acc_pct', 0):.1f}%"
)
st.info(
    "The hold-out is small and F1 is noisy. The model gives probabilities for exploration, "
    "not guaranteed outcomes or betting advice."
)
footer()
